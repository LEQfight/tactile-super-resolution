"""双尺度查询模型的三折验证、全量训练与预测。"""

import argparse
import copy
import io
import json
import math
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from pytorch_msssim import ssim

from .data import group_folds, partitions, read_cache
from .kernel import full_kernel_prediction
from .metrics import quantize, scores
from .model import TactileQuerySR


ARCHITECTURES = ("query100m", "query25m")
KERNEL = {"z_weight": 1.0, "width": 1.4, "ridge": 0.003}


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")



def atomic_checkpoint(path, payload):
    stage = path.with_suffix(".tmp")
    torch.save(payload, stage)
    stage.replace(path)


@torch.no_grad()
def infer(model, x, base, ids, args):
    model.eval()
    predictions = []
    for batch in torch.as_tensor(ids, device=args.device).split(args.microbatch or args.batch):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
            predictions.append(model(x[batch], base[batch]))
    return torch.cat(predictions)


def fit(x, base, target, train, val, architecture, epochs, seed, save_at, args):
    torch.manual_seed(seed)
    width, heads = (640, 10) if architecture == "query100m" else (320, 5)
    model = TactileQuerySR(width=width, heads=heads, activation_checkpoint=args.activation_checkpoint)
    model.to(args.device, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.004,
                                  fused=args.device.type == "cuda")
    schedule_epochs = args.epochs if val is None else epochs
    warmup = min(args.warmup, schedule_epochs - 1)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, schedule_epochs - warmup, eta_min=0.00004)
    schedule = cosine
    if warmup:
        linear = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
        schedule = torch.optim.lr_scheduler.SequentialLR(optimizer, [linear, cosine], milestones=[warmup])
    train = torch.as_tensor(train, device=args.device)
    history = []
    best = -math.inf
    best_path = save_at / "best.pt"
    train_checkpoint = save_at / "resume.pt"
    save_at.mkdir(parents=True, exist_ok=True)
    model_params = list(model.parameters())
    ema_params = list(ema.parameters())
    val_target = target[val] if val is not None else None
    start_epoch = 1
    if train_checkpoint.exists():
        latest = torch.load(train_checkpoint, map_location=args.device, weights_only=True)
        model.load_state_dict(latest["model"])
        ema.load_state_dict(latest["ema"])
        optimizer.load_state_dict(latest["optimizer"])
        schedule.load_state_dict(latest["schedule"])
        torch.set_rng_state(latest["cpu_rng"].cpu())
        if args.device.type == "cuda":
            torch.cuda.set_rng_state(latest["cuda_rng"].cpu())
        history, best = latest["history"], latest["best"]
        start_epoch = latest["epoch"] + 1

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        start = time.monotonic()
        running = torch.zeros((), device=args.device)
        ids = train[torch.randperm(len(train), device=args.device)]
        use_structure = epoch > round(args.structure_at * schedule_epochs)
        for batch in ids.split(args.batch):
            optimizer.zero_grad(set_to_none=True)
            for micro in batch.split(args.microbatch or args.batch):
                raw = x[micro]
                if args.jitter:
                    raw = (raw + torch.randn_like(raw) * args.jitter / 255).clamp(0, 1)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                    prediction = model(raw, base[micro])
                goal = target[micro]
                loss = 48 * F.mse_loss(prediction, goal)
                if args.coarse_loss:
                    loss = loss + args.coarse_loss * F.mse_loss(F.avg_pool2d(prediction, 2),
                                                                F.avg_pool2d(goal, 2))
                if use_structure:
                    loss = loss + args.structure * (1 - ssim(prediction.clamp(0, 1), goal, data_range=1))
                (loss * (len(micro) / len(batch))).backward()
                running += loss.detach() * len(micro)
            nn.utils.clip_grad_norm_(model_params, 1.5)
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, model_params, 0.035)
        schedule.step()
        row = {"epoch": epoch, "loss": float(running / len(train)),
               "samples_per_second": len(train) / (time.monotonic() - start), "ssim_loss": use_structure}
        if not math.isfinite(row["loss"]):
            raise RuntimeError(f"Non-finite loss at {save_at.name} epoch {epoch}")
        if val is not None:
            row.update(scores(infer(ema, x, base, val, args), val_target))
            rank = row["psnr"] + 6 * row["ssim"]
            if rank > best:
                best = rank
                atomic_checkpoint(best_path, {"architecture": architecture, "model": ema.state_dict(),
                                              "epoch": epoch, "metrics": row})
        history.append(row)
        if epoch == 1 or epoch % args.checkpoint_every == 0 or epoch == epochs:
            print(f"{save_at.name} {row}", flush=True)
            save_json(save_at / "history.json", history)
            atomic_checkpoint(train_checkpoint, {
                "epoch": epoch, "best": best, "history": history, "model": model.state_dict(),
                "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(), "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if args.device.type == "cuda" else None,
            })
    if val is None:
        atomic_checkpoint(best_path, {"architecture": architecture, "model": ema.state_dict(),
                                      "epoch": epochs})
        return ema, epochs
    checkpoint = torch.load(best_path, map_location=args.device, weights_only=True)
    ema.load_state_dict(checkpoint["model"])
    return ema, checkpoint["epoch"]


def kernel_on_cpu(x, base, target, train, val):
    return full_kernel_prediction(x.cpu(), base.cpu(), target.cpu(), train, val, KERNEL)


def blended(outputs, weights):
    return sum(outputs[key] * weight for key, weight in weights.items() if weight)


def select_weights(oof, truth, folds, architectures):
    candidates = []
    for big in range(9):
        for small in range(9 - big):
            kernel = 8 - big - small
            weights = dict(zip((*architectures, "kernel"), (big / 8, small / 8, kernel / 8), strict=True))
            combined = blended(oof, weights)
            metrics = scores(combined, truth)
            fold_scores = [scores(combined[part], truth[part]) for part in folds]
            objective = float(np.mean([m["psnr"] + 6 * m["ssim"] for m in fold_scores]))
            candidates.append({"weights": weights, "oof": metrics, "folds": fold_scores, "objective": objective})
    return sorted(candidates, key=lambda candidate: candidate["objective"], reverse=True)


def validate(names, x, base, target, args):
    architectures = ARCHITECTURES
    pool, folds, held = group_folds(names)
    oof = {key: torch.zeros_like(target[pool]) for key in (*architectures, "kernel")}
    final = {key: [] for key in (*architectures, "kernel")}
    epochs = {key: [] for key in architectures}
    save_json(args.out / "split.json", {"folds": [np.array(names)[ids].tolist() for ids in folds],
                                       "holdout": np.array(names)[held].tolist()})
    for fold_id, val in enumerate(folds, start=1):
        train = np.setdiff1d(pool, val)
        valid_positions = np.searchsorted(pool, val)
        for i, architecture in enumerate(architectures):
            directory = args.out / f"fold{fold_id}_{architecture}"
            network, best_epoch = fit(x, base, target, train, val, architecture, args.epochs,
                                      1103 + fold_id * 11 + i, directory, args)
            oof[architecture][valid_positions] = infer(network, x, base, val, args)
            final[architecture].append(infer(network, x, base, held, args))
            epochs[architecture].append(best_epoch)
        kernel = kernel_on_cpu(x, base, target, train, np.concatenate([val, held])).to(args.device)
        oof["kernel"][valid_positions] = kernel[:len(val)]
        final["kernel"].append(kernel[len(val):])
        print(f"Fold {fold_id} completed on {len(val)} labeled samples", flush=True)
    truth = target[pool]
    table = select_weights(oof, truth, [np.searchsorted(pool, val) for val in folds], architectures)
    weights = table[0]["weights"]
    final = {key: torch.stack(values).mean(dim=0) for key, values in final.items()}
    final["selected"] = blended(final, weights)
    summary = {
        "weights": weights, "fold_best_epochs": epochs,
        "oof": {key: scores(value, truth) for key, value in oof.items()},
        "selected_oof": table[0]["oof"],
        "holdout": {key: scores(value, target[held]) for key, value in final.items()},
        "counts": {"oof": len(pool), "holdout": len(held)},
    }
    save_json(args.out / "blend_candidates.json", table)
    save_json(args.out / "metrics.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def refit(x, base, target, summary, args):
    names, test, test_base, _ = read_cache(args.data / "test_LR.npz")
    if [int(name) for name in names] != list(range(200)):
        raise ValueError("Expected all 200 numbered test inputs")
    outputs = {}
    all_ids = np.arange(len(x))
    test_ids = np.arange(len(test))
    test, test_base = test.to(args.device), test_base.to(args.device)
    architectures = ARCHITECTURES
    if set(summary["weights"]) != {*architectures, "kernel"}:
        raise ValueError("Model set must match the saved validation results")
    for i, architecture in enumerate(architectures):
        if not summary["weights"][architecture]:
            continue
        epochs = max(15, round(float(np.median(summary["fold_best_epochs"][architecture]))))
        predictions = []
        for j in range(args.seeds):
            seed = 7111 + 13 * i + j
            directory = args.out / f"full_{architecture}_{seed}"
            if args.command == "predict":
                state = torch.load(directory / "best.pt", map_location=args.device, weights_only=True)
                width, heads = (640, 10) if architecture == "query100m" else (320, 5)
                model = TactileQuerySR(width=width, heads=heads).to(args.device, memory_format=torch.channels_last)
                model.load_state_dict(state["model"], strict=True)
            else:
                model, _ = fit(x, base, target, all_ids, None, architecture, epochs, seed, directory, args)
            predictions.append(infer(model, test, test_base, test_ids, args))
        outputs[architecture] = torch.stack(predictions).mean(dim=0)
    if summary["weights"]["kernel"]:
        outputs["kernel"] = kernel_on_cpu(torch.cat([x, test]), torch.cat([base, test_base]), target,
                                           all_ids, test_ids + len(x)).to(args.device)
    prediction = blended(outputs, summary["weights"])
    if not torch.isfinite(prediction).all():
        raise RuntimeError("Invalid prediction values")
    archive = args.out / "submission.zip"
    staging = archive.with_suffix(".tmp")
    with ZipFile(staging, "w", ZIP_DEFLATED) as zip_file:
        for number, image in enumerate(quantize(prediction).cpu().numpy()[:, 0]):
            png = io.BytesIO()
            Image.fromarray(image).save(png, format="PNG")
            zip_file.writestr(f"predicted/{number:03d}.png", png.getvalue())
    staging.replace(archive)
    print(f"Saved {archive}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "validate", "refit", "predict", "all"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--microbatch", type=int)
    parser.add_argument("--activation-checkpoint", action="store_true")
    parser.add_argument("--lr", type=float, default=0.00025)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--coarse-loss", type=float, default=8.0)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--jitter", type=float, default=0.35)
    parser.add_argument("--structure", type=float, default=0.16)
    parser.add_argument("--structure-at", type=float, default=0.72)
    args = parser.parse_args()
    if args.batch < 1 or (args.microbatch is not None and not 1 <= args.microbatch <= args.batch):
        parser.error("--microbatch must be positive and no larger than --batch")
    if args.epochs < 1 or args.warmup < 0 or args.lr <= 0 or args.coarse_loss < 0:
        parser.error("Training schedule and loss weights must be nonnegative with positive LR and epochs")
    args.out.mkdir(parents=True, exist_ok=True)
    args.device = torch.device(args.device)
    args.amp = args.device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.set_num_threads(args.threads)
    if args.device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    config = {k: str(v) if isinstance(v, (Path, torch.device)) else v for k, v in vars(args).items()}
    if args.command in ("smoke", "validate", "all"):
        config_path = args.out / "config.json"
        if config_path.exists():
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise ValueError("Use the same configuration to resume, or choose a new output directory")
        save_json(config_path, config)
    print(json.dumps(config), flush=True)
    names, x, base, target = read_cache(args.data / "train.npz")
    x, base, target = (value.to(args.device, memory_format=torch.channels_last) for value in (x, base, target))
    if args.command == "smoke":
        split = partitions(names)
        ids, val = split["train"][:3 * args.batch], split["val"][:args.batch]
        for architecture in ARCHITECTURES:
            fit(x, base, target, ids, val, architecture, 2, 990, args.out / architecture, args)
    elif args.command in ("validate", "all"):
        summary = validate(names, x, base, target, args)
        if args.command == "all":
            refit(x, base, target, summary, args)
    else:
        refit(x, base, target, json.loads((args.out / "metrics.json").read_text()), args)


if __name__ == "__main__":
    main()

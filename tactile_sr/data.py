"""数据缓存、分组划分和双三次插值。"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def pack_dataset(source, output):
    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test_LR"):
        samples = sorted(p for p in (source / split).iterdir() if p.is_dir())
        if not samples:
            raise ValueError(f"找不到样本：{source / split}")
        names, green, gray, target = [], [], [], []
        for sample in samples:
            low = sample / "LR" if split == "train" else sample
            names.append(sample.name)
            green.append([read_image(low / f"{axis}.png", 4, green=True) for axis in "xyz"])
            gray.append([read_image(low / "z.png", 4)])
            if split == "train":
                target.append([read_image(sample / "HR/z.png", 40)])
        arrays = dict(ids=np.array(names), green=np.stack(green), z=np.stack(gray))
        if split == "train":
            arrays["hr"] = np.stack(target)
        np.savez_compressed(output / f"{split}.npz", **arrays)
        print(f"{split}: {len(names)} 组")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack_dataset(args.source, args.output)



def read_image(path, size, green=False):
    with Image.open(path) as image:
        if image.size != (size, size):
            raise ValueError(f"Wrong image size: {path}")
        return np.array(image.convert("RGB").getchannel("G") if green else image.convert("L"))


def partitions(names):
    groups = np.array([int(name.split("_")[0]) for name in names])
    unique = np.random.default_rng(2026).permutation(np.unique(groups))
    reserved = round(len(unique) * 0.1)
    return {
        key: np.flatnonzero(np.isin(groups, group_ids))
        for key, group_ids in (
            ("train", unique[2 * reserved:]),
            ("val", unique[:reserved]),
            ("holdout", unique[reserved:2 * reserved]),
        )
    }


def cubic_weights(source=4, target=40):
    """Separable Keys cubic convolution, a=-0.5, with edge replication."""
    coordinates = (torch.arange(target) + 0.5) * source / target - 0.5
    taps = coordinates.floor().long()[:, None] + torch.arange(-1, 3)
    t = (coordinates[:, None] - taps).abs()
    a = -0.5
    inner = ((a + 2) * t - (a + 3)) * t.square() + 1
    outer = ((a * t - 5 * a) * t + 8 * a) * t - 4 * a
    weights = torch.where(t <= 1, inner, torch.where(t < 2, outer, 0))
    return torch.zeros(target, source).scatter_add_(1, taps.clamp(0, source - 1), weights)


def bicubic(z):
    weights = cubic_weights().to(z)
    return weights @ z @ weights.T


def read_cache(path):
    with np.load(path, allow_pickle=False) as data:
        raw = torch.from_numpy(data["green"]).float() / 255
        base = bicubic(torch.from_numpy(data["z"]).float() / 255)
        target = torch.from_numpy(data["hr"]).float() / 255 if "hr" in data else None
        names = data["ids"].tolist()
    return names, raw, base, target


def group_folds(names):
    groups = np.array([int(name.split("_")[0]) for name in names])
    held = partitions(names)["holdout"]
    pool = np.setdiff1d(np.arange(len(names)), held)
    groups_shuffled = np.random.default_rng(613).permutation(np.unique(groups[pool]))
    folds = [pool[np.isin(groups[pool], part)] for part in np.array_split(groups_shuffled, 3)]
    return pool, folds, held


if __name__ == "__main__":
    main()

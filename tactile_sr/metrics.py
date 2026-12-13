"""课程评分口径。"""

import torch
from pytorch_msssim import ssim


def quantize(pred):
    return pred.clamp(0, 1).mul(255).round().to(torch.uint8)


def scores(pred, target):
    pred = quantize(pred).float() / 255
    mse = (pred - target).square().clamp_min(1e-8).mean()
    structural = ssim(pred, target, data_range=1.0, size_average=False)
    return {"psnr": float(-10 * mse.log10()), "ssim": float(structural.mean())}

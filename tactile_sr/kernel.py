"""Matérn 核岭残差回归。"""

import torch


def distances(x, fit, query, z_weight):
    features = x.flatten(1)
    # Each axis is scaled using training data only. One candidate emphasizes z.
    scale = features[fit].std(dim=0).clamp_min(0.05)
    features = (features / scale).clone()
    features[:, 32:] *= z_weight
    fitted = features[fit]
    fit_dist = torch.cdist(fitted, fitted).square()
    query_dist = torch.cdist(features[query], fitted).square()
    median = fit_dist[::7, ::7].median().clamp_min(1e-6)
    return fit_dist / median, query_dist / median


def similarity(d, bandwidth):
    scaled = (3 * d).sqrt() / bandwidth
    return (1 + scaled) * (-scaled).exp()


def kernel_fit_predict(fit_kernel, query_kernel, target_residual, penalty):
    fit_kernel = fit_kernel.clone()
    fit_kernel.diagonal().add_(penalty)
    coefficients = torch.cholesky_solve(target_residual, torch.linalg.cholesky(fit_kernel))
    return (query_kernel @ coefficients).reshape(-1, 1, 40, 40)


def full_kernel_prediction(raw, base, target, train, query, config):
    fit_dist, query_dist = distances(raw, train, query, config["z_weight"])
    fitted = similarity(fit_dist, config["width"])
    queried = similarity(query_dist, config["width"])
    return base[query] + kernel_fit_predict(
        fitted, queried, (target[train] - base[train]).flatten(1), config["ridge"]
    )

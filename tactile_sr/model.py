"""Sensor-to-spatial-query Transformer for 4×4 to 40×40 tactile SR."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def coordinates(side):
    centers = (torch.arange(side, dtype=torch.float32) + 0.5) * (2 / side) - 1
    y, x = torch.meshgrid(centers, centers, indexing="ij")
    return torch.stack((x, y), dim=-1).reshape(-1, 2)


def encode_coordinates(points):
    frequency = math.pi * 2 ** torch.arange(4, dtype=points.dtype, device=points.device)
    angles = points[..., None] * frequency
    return torch.cat((points, angles.sin().flatten(-2), angles.cos().flatten(-2)), dim=-1)


class GeometricAttention(nn.Module):
    def __init__(self, width, heads, cross=False):
        super().__init__()
        if width % heads:
            raise ValueError("Width must be divisible by the number of heads")
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width) if not cross else None
        self.query = nn.Linear(width, width) if cross else None
        self.key_value = nn.Linear(width, 2 * width) if cross else None
        self.output = nn.Linear(width, width)
        self.distance_scale = nn.Parameter(torch.linspace(-5.0, 0.5, heads))

    def forward(self, query, distance_sq, source=None):
        batch, tokens, width = query.shape
        if self.qkv is not None:
            q, k, v = self.qkv(query).reshape(batch, tokens, 3, self.heads, self.head_dim).unbind(2)
        else:
            q = self.query(query).reshape(batch, tokens, self.heads, self.head_dim)
            k, v = self.key_value(source).reshape(
                batch, source.size(1), 2, self.heads, self.head_dim
            ).unbind(2)
        scale = F.softplus(self.distance_scale).to(q.dtype)
        bias = -scale[None, :, None, None] * distance_sq.to(q.dtype)
        mixed = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=bias,
        )
        return self.output(mixed.transpose(1, 2).reshape(batch, tokens, width))


class SwiGLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.input = nn.Linear(width, 2 * hidden)
        self.output = nn.Linear(hidden, width)

    def forward(self, x):
        gate, value = self.input(x).chunk(2, dim=-1)
        return self.output(F.silu(gate) * value)


class SensorBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm_attention = nn.RMSNorm(width)
        self.attention = GeometricAttention(width, heads)
        self.norm_mlp = nn.RMSNorm(width)
        self.mlp = SwiGLU(width, 2 * width)

    def forward(self, x, sensor_distance):
        x = x + 0.5 * self.attention(self.norm_attention(x), sensor_distance)
        return x + 0.5 * self.mlp(self.norm_mlp(x))


class QueryBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm_self = nn.RMSNorm(width)
        self.self_attention = GeometricAttention(width, heads)
        self.norm_cross = nn.RMSNorm(width)
        self.cross_attention = GeometricAttention(width, heads, cross=True)
        self.norm_mlp = nn.RMSNorm(width)
        self.mlp = SwiGLU(width, width * 11 // 5)

    def forward(self, x, sensors, patch_distance, cross_distance):
        x = x + 0.5 * self.self_attention(self.norm_self(x), patch_distance)
        x = x + 0.5 * self.cross_attention(self.norm_cross(x), cross_distance, sensors)
        return x + 0.5 * self.mlp(self.norm_mlp(x))


class TactileQuerySR(nn.Module):
    """The default 640-wide configuration has approximately 100M parameters."""

    def __init__(self, width=640, sensor_depth=7, query_depth=12, heads=10,
                 activation_checkpoint=False):
        super().__init__()
        self.activation_checkpoint = activation_checkpoint
        self.sensor_input = nn.Linear(4 + 18, width)
        self.query_input = nn.Linear(36 + 18, width)
        self.encoder = nn.ModuleList(SensorBlock(width, heads) for _ in range(sensor_depth))
        self.decoder = nn.ModuleList(QueryBlock(width, heads) for _ in range(query_depth))
        self.sensor_norm = nn.RMSNorm(width)
        self.output = nn.Sequential(nn.RMSNorm(width), nn.Linear(width, 36))
        self.refine = nn.Sequential(nn.Conv2d(2, 32, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(32, 1, 3, padding=1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

        sensor = coordinates(4)
        patches = coordinates(10)
        self.register_buffer("sensor_position", encode_coordinates(sensor), persistent=False)
        self.register_buffer("patch_position", encode_coordinates(patches), persistent=False)
        self.register_buffer("sensor_distance", (sensor[:, None] - sensor).square().sum(-1), persistent=False)
        self.register_buffer("patch_distance", (patches[:, None] - patches).square().sum(-1), persistent=False)
        self.register_buffer("cross_distance", (patches[:, None] - sensor).square().sum(-1), persistent=False)

        edge = torch.tensor([0.25, 0.75, 1.0, 1.0, 0.75, 0.25])
        window = (edge[:, None] * edge[None, :]).reshape(1, 36, 1)
        self.register_buffer("window", window, persistent=False)
        normalizer = F.fold(window.expand(1, 36, 100), (40, 40), 6, padding=1, stride=4)
        self.register_buffer("overlap", normalizer, persistent=False)

    def apply_block(self, block, *inputs):
        if self.training and self.activation_checkpoint:
            return checkpoint(block, *inputs, use_reentrant=False)
        return block(*inputs)

    def forward(self, raw, base):
        if raw.ndim != 4 or raw.shape[1:] != (3, 4, 4) or base.shape != (raw.size(0), 1, 40, 40):
            raise ValueError("Expected XYZ input (B, 3, 4, 4) and z baseline (B, 1, 40, 40)")
        sensor_gray = F.adaptive_avg_pool2d(base, 4)
        sensor_features = torch.cat((2 * raw - 1, 3 * (sensor_gray - 0.35)), dim=1)
        sensor_features = sensor_features.flatten(2).transpose(1, 2)
        pos_sensor = self.sensor_position.expand(raw.size(0), -1, -1).to(sensor_features)
        sensors = self.sensor_input(torch.cat((sensor_features, pos_sensor), dim=-1))
        for block in self.encoder:
            sensors = self.apply_block(block, sensors, self.sensor_distance)
        sensors = self.sensor_norm(sensors)

        base_patches = F.unfold(F.pad(base, (1, 1, 1, 1), mode="replicate"), 6, stride=4)
        base_patches = base_patches.transpose(1, 2)
        pos_patch = self.patch_position.expand(raw.size(0), -1, -1).to(base_patches)
        queries = self.query_input(torch.cat((3 * (base_patches - 0.35), pos_patch), dim=-1))
        for block in self.decoder:
            queries = self.apply_block(block, queries, sensors, self.patch_distance, self.cross_distance)

        residual_patches = self.output(queries).float().transpose(1, 2)
        residual = F.fold(residual_patches * self.window, (40, 40), 6, padding=1, stride=4) / self.overlap
        refinement = self.refine(torch.cat((residual, 3 * (base - 0.35)), dim=1))
        return base + 0.25 * (residual + refinement.float())

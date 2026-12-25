"""深度を推定するモデル（多層パーセプトロン）。1 フレーム・1 手で独立に推論する。

4 つの版を、同じ大きさ・同じ学習のしかたで作る（VARIANTS）：
  wrist           入力 42 次元（2 次元ランドマーク）      → 手首の深度
  points21        入力 42 次元                            → 21 点の深度
  wrist+world     入力 42 + 63 次元（worldLandmarks）     → 手首の深度
  points21+world  入力 42 + 63 次元                       → 21 点の深度

損失は深度の二乗誤差［mm²］。正解が無い点は損失に入れない。21 点の版の正解は「その画素に見えている、その手の皮膚」なので、
手自身に隠れた点も、読めていれば入る（選ぶのは eval/compare.py の train_mask）。
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

VARIANTS = {"wrist": (False, 1), "points21": (False, 21), "wrist+world": (True, 1), "points21+world": (True, 21)}
HIDDEN = (256, 256, 128)
EPOCHS, BATCH, LR, WEIGHT_DECAY = 60, 512, 2e-3, 1e-4
DEPTH_SCALE_MM = 100.0


def features(d: dict[str, np.ndarray], use_world: bool) -> np.ndarray:
    return np.concatenate([d["input"], d["world"]], 1) if use_world else d["input"]


class DepthNet(nn.Module):
    """入力と出力の標準化も中に持つ（ONNX に書き出したとき、ブラウザ側に前処理の数値を置かずに済む）。"""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        layers, w = [], n_in
        for h in HIDDEN:
            layers += [nn.Linear(w, h), nn.SiLU()]
            w = h
        self.net = nn.Sequential(*layers, nn.Linear(w, n_out))
        self.register_buffer("x_mean", torch.zeros(n_in)); self.register_buffer("x_std", torch.ones(n_in))
        self.register_buffer("y_mean", torch.zeros(n_out))

    def forward(self, x):
        return self.net((x - self.x_mean) / self.x_std) * DEPTH_SCALE_MM + self.y_mean


def fit(X: np.ndarray, Y: np.ndarray, M: np.ndarray, seed: int = 0, epochs: int = EPOCHS) -> DepthNet:
    """X (N, 入力)、Y (N, 出力)［mm］、M (N, 出力) 正解があるか。評価側のデータは受け取らない（途中で止める規則も無い）。"""
    torch.manual_seed(seed)
    keep = M.any(1)
    x, y, m = (torch.tensor(a[keep], dtype=torch.float32) for a in (X, np.where(M, Y, 0.0), M))
    if len(x) < 2:
        raise ValueError("学習に使える手が足りない")
    net = DepthNet(x.shape[1], y.shape[1])
    net.x_mean.copy_(x.mean(0)); net.x_std.copy_(x.std(0).clamp_min(1e-6))
    # 正解が 1 つも無い出力（いつも読めない点）は、全体の平均から始める
    n = m.sum(0); net.y_mean.copy_(torch.where(n > 0, (y * m).sum(0) / n.clamp_min(1), (y * m).sum() / m.sum()))
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps = epochs * int(np.ceil(len(x) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps)
    for _ in range(epochs):
        for q in torch.randperm(len(x)).split(BATCH):
            loss = (((net(x[q]) - y[q]) / DEPTH_SCALE_MM) ** 2 * m[q]).sum() / m[q].sum().clamp_min(1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()


def predict(nets: list[DepthNet], X: np.ndarray) -> np.ndarray:
    """乱数の種を変えた複数のモデルの平均。"""
    x = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        return np.mean([n(x).numpy() for n in nets], 0).astype(float)

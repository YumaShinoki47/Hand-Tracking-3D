"""モデル入力（spec/handframe.md 第 5 節）。simulator/core/modelInput.js と対。"""
from __future__ import annotations

UNDISTORT_ITERATIONS = 20


def normalized_landmarks(hf: dict) -> list[tuple[float, float]]:
    """21 点の正規化座標 (xn, yn)。歪みを除き、左右の反転はしない（第 5.1 節）。"""
    k = hf['intrinsics']
    fx, fy, cx, cy = k['fx'], k['fy'], k['cx'], k['cy']
    k1, k2, p1, p2, k3 = k['dist']
    w, h = hf['width'], hf['height']
    out = []
    for p in hf['landmarks']:
        u = p['x'] * w - 0.5
        v = p['y'] * h - 0.5
        x0 = (u - cx) / fx
        y0 = (v - cy) / fy
        x, y = x0, y0
        for _ in range(UNDISTORT_ITERATIONS):
            r2 = x * x + y * y
            radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            x = (x0 - dx) / radial
            y = (y0 - dy) / radial
        out.append((x, y))
    return out


def model_input(hf: dict) -> list[float]:
    """42 次元 [xn_0, yn_0, ..., xn_20, yn_20]。左手は xn の符号を反転する（第 5.2 節）。"""
    sign = -1.0 if hf['handedness'] == 'Left' else 1.0
    vec = []
    for xn, yn in normalized_landmarks(hf):
        vec.append(sign * xn)
        vec.append(yn)
    return vec

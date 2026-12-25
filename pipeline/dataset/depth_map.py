"""D405 の深度を、内蔵カメラから見た深度画像に写す（pipeline/CLAUDE.md「データセット構築」の 2 と 3）。

D405 の深度画像 → 点群（A2 の深度の内部パラメータ）→ D405 のカラーの座標系（A2 の depth_to_color）
→ 内蔵カメラの座標系（A5 の逆変換）→ 内蔵カメラの画像（A1、歪みを含む）。

画素の座標は OpenCV の規約（画素の中心が整数）。landmarks の正規化座標からは u = x·width − 0.5（spec 第 5.1 節）。
深度が無い画素は 0（NaN を使わない）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
Z_RANGE_MM = (100.0, 1500.0)    # これ以外の深度の点は使わない
MEDIAN_SIZE = 5
MIN_VALID = 13                  # 5 × 5 のうち、この数以上の画素に深度があるときだけ読む（過半数）
MAX_PLANE_RMS_MM = 3.0      # 窓に当てはめた平面からのずれ。手の上では 99 % が 1.1 mm 以下


def distort_project(X, Y, Z, K, dist):
    """カメラ座標の点 → 歪みを含む画像の画素 (u, v)。"""
    k1, k2, p1, p2, k3 = dist
    x = X / Z; y = Y / Z
    r2 = x * x + y * y
    rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]


class DepthProjector:
    """X_webcam = R · X_depth + t［mm］。較正は calib/ から読む。

    extrinsics に別の webcam_to_d405.json（check_extrinsics.py が出す仮の値など）を渡すと、A5 だけを差し替える。
    """

    def __init__(self, calib_dir: Path = ROOT / "calib", extrinsics: Path | None = None):
        load = lambda n: json.loads((calib_dir / n).read_text(encoding="utf-8"))
        web, d405, ext = load("webcam_intrinsics.json"), load("d405_intrinsics_848x480.json"), load("webcam_to_d405.json")
        if extrinsics is not None:
            ext = json.loads(Path(extrinsics).read_text(encoding="utf-8"))
        self.K = np.array(web["K"], float); self.dist = np.array(web["dist"], float)
        self.W, self.H = web["image_width"], web["image_height"]
        self.d405 = d405
        dk = d405["depth"]
        self.dW, self.dH = dk["width"], dk["height"]
        self.fx, self.fy, self.px, self.py = dk["fx"], dk["fy"], dk["ppx"], dk["ppy"]
        Rc, tc = np.array(d405["depth_to_color"]["R"], float), np.array(d405["depth_to_color"]["t_mm"], float)
        self.R5, self.T5 = np.array(ext["R"], float), np.array(ext["T_mm"], float)   # X_color = R5 · X_web + T5
        self.R = self.R5.T @ Rc
        self.t = self.R5.T @ (tc - self.T5)
        u, v = np.meshgrid(np.arange(self.dW), np.arange(self.dH))
        ray = np.stack([(u - self.px) / self.fx, (v - self.py) / self.fy, np.ones_like(u, float)], -1)
        self.dir = (ray @ self.R.T).astype(np.float32)      # 深度 1 mm あたりの、内蔵カメラの座標系での動き

    def check_session(self, session_meta: dict) -> None:
        """収録したときの D405 の内部パラメータ・深度スケールが calib/ と同じか。違えば投げる。"""
        for key, name in (("depth", "depth_intrinsics"), ("color", "color_intrinsics")):
            for p in ("width", "height", "fx", "fy", "ppx", "ppy"):
                if abs(self.d405[key][p] - session_meta[name][p]) > 1e-3:
                    raise ValueError(f"D405 の {key}.{p} が calib/ と違う：{session_meta[name][p]} / {self.d405[key][p]}")
        if session_meta["device"]["serial"] != self.d405["serial"]:
            raise ValueError("D405 のシリアル番号が calib/ と違う（A5 をやり直す必要がある）")

    def _source_window(self, box):
        """内蔵カメラの画像の box（u0, v0, u1, v1）に写りうる D405 の深度画像の範囲。"""
        u0, v0, u1, v1 = box
        c = np.array([[u, v] for u in (u0, (u0 + u1) / 2, u1) for v in (v0, (v0 + v1) / 2, v1)], float)
        xy = np.stack([(c[:, 0] - self.K[0, 2]) / self.K[0, 0], (c[:, 1] - self.K[1, 2]) / self.K[1, 1], np.ones(len(c))], -1)
        us, vs = [], []
        for z in (Z_RANGE_MM[0] * 1.5, 300.0, Z_RANGE_MM[1]):
            q = (xy * z - self.t) @ self.R
            us.append(q[:, 0] / q[:, 2] * self.fx + self.px); vs.append(q[:, 1] / q[:, 2] * self.fy + self.py)
        us, vs = np.concatenate(us), np.concatenate(vs)
        m = 14          # 歪みを無視した分（画像の端で約 5 画素）の余裕
        return (max(0, int(us.min()) - m), max(0, int(vs.min()) - m),
                min(self.dW, int(us.max()) + m + 1), min(self.dH, int(vs.max()) + m + 1))

    def render(self, depth_mm: np.ndarray, box=None, color: np.ndarray | None = None):
        """内蔵カメラから見た深度画像［mm］（H, W）float32。深度の無い画素は 0。

        1 つの点は、落ちた場所を囲む 2 × 2 画素に置く。D405 の 1 画素は内蔵カメラの約 1.2 画素にあたるので、
        1 画素だけに置くと手の面に隙間が空き、奥の背景がそこから透ける。同じ画素では手前の点を採る（z バッファ）。
        box を渡すと、その範囲に写る点だけを計算する（範囲の外は 0 のまま）。
        color（D405 の画像、深度と同じ画素の並びとみなす。確認用）を渡すと、(深度, 色) を返す。
        """
        a, b, c, d = self._source_window(box) if box is not None else (0, 0, self.dW, self.dH)
        z = depth_mm[b:d, a:c]
        m = (z > Z_RANGE_MM[0]) & (z < Z_RANGE_MM[1])
        p = self.dir[b:d, a:c][m] * z[m][:, None] + self.t.astype(np.float32)
        out = np.zeros(self.H * self.W, np.float32)
        img = np.zeros((self.H * self.W, 3), np.uint8) if color is not None else None
        if len(p):
            u, v = distort_project(p[:, 0], p[:, 1], p[:, 2], self.K, self.dist)
            order = np.argsort(-p[:, 2], kind="stable")          # 奥から置き、手前で上書きする
            u0 = np.floor(u[order]).astype(np.int64); v0 = np.floor(v[order]).astype(np.int64); zz = p[order, 2]
            # 4 画素分をまとめて奥から並べ直す（画素ごとに順に置くと、奥の点が手前の点を上書きする）
            uu = np.stack([u0, u0 + 1, u0, u0 + 1], 1).ravel(); vv = np.stack([v0, v0, v0 + 1, v0 + 1], 1).ravel()
            z4 = np.repeat(zz, 4)
            ok = (uu >= 0) & (uu < self.W) & (vv >= 0) & (vv < self.H)
            idx = vv[ok] * self.W + uu[ok]
            out[idx] = z4[ok]
            if img is not None:
                img[idx] = np.repeat(color[b:d, a:c][m][order], 4, axis=0)[ok]
        out = out.reshape(self.H, self.W)
        return out if img is None else (out, img.reshape(self.H, self.W, 3))


def plane_rms(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    A = np.stack([x, y, np.ones(len(z))], 1).astype(float)
    return float(np.sqrt(np.mean((z - A @ np.linalg.lstsq(A, z, rcond=None)[0]) ** 2)))


def read_landmarks(zmap: np.ndarray, uv: np.ndarray, size: int = MEDIAN_SIZE, min_valid: int = MIN_VALID):
    """各ランドマークの画素の深度。深度のある画素だけで size × size の中央値をとる。

    戻り値：(深度［mm］(21,)、valid (21,)、深度のあった画素の数 (21,))。画像の外、または深度のある画素が min_valid 未満なら
    valid は False、深度は 0。補間して埋めない。

    窓に平面を当てはめ、残差の RMS が MAX_PLANE_RMS_MM を超える点も無効にする（指の縁。2 つの面が混じっている）。
    **窓の中の深度の幅では決めない。** 幅は傾いた面でも大きくなり、グーの見えている手首の 12.6 % を外してしまった
    （すべて平面で説明できた。2026-12-25 の試験収録、しきい値 15 mm）。
    """
    H, W = zmap.shape
    r = size // 2
    z = np.zeros(len(uv)); ok = np.zeros(len(uv), bool); cnt = np.zeros(len(uv), np.int64)
    for i, (u, v) in enumerate(uv):
        ui, vi = int(np.floor(u + 0.5)), int(np.floor(v + 0.5))
        if not (0 <= ui < W and 0 <= vi < H):
            continue
        w = zmap[max(0, vi - r):vi + r + 1, max(0, ui - r):ui + r + 1]
        yy, xx = np.nonzero(w > 0)
        w = w[yy, xx].astype(float)
        cnt[i] = len(w)
        if len(w) >= min_valid and plane_rms(xx, yy, w) <= MAX_PLANE_RMS_MM:
            z[i] = np.median(w); ok[i] = True
    return z, ok, cnt


def landmark_pixels(hf: dict) -> np.ndarray:
    """landmarks（0〜1）→ 画素の座標（21, 2）。OpenCV の規約。"""
    return np.array([[p["x"] * hf["width"] - 0.5, p["y"] * hf["height"] - 0.5] for p in hf["landmarks"]])

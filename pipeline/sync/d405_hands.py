"""D405 のカラーに MediaPipe Hand Landmarker をかけ、手のひら中心の系列を作る（A6 の D405 側）。

A6（pipeline/CLAUDE.md）は、ブラウザの HandFrame と D405 のカラーから、それぞれ手のひら中心の
正規化 y 座標の系列を作り、相互相関で定常オフセットを求める。このファイルはその D405 側を担う。

- 時間軸は P_frames.csv の depth_ts_ms（カメラのタイムスタンプ）。カラーの並びから時刻を作らない
- データには session_io 経由でのみ触れる
- 手のひら中心は、手首と 4 本の指の付け根（MCP）の 5 点の平均（landmark 0, 5, 9, 13, 17）。
  env-4 の getPalmCenter と同じ。※ spec/ にはまだ定義が無い（段階 1 で入れる）
- **追う手は左右判定のラベルで決める**（既定 "Right"）。ブラウザ側も同じ規則で選ぶこと。
  2026-12-22、左右判定の信頼度が高いほうを採る規則では、両手が映る区間で採る手が 689 回入れ替わり、
  系列が 60 px 以上跳んだ（相互相関を壊す）。同じラベルの手が 2 本あれば（取り違え）、直前の位置に近いほう
- Python 側の MediaPipe はブラウザ側と版が一致していなくてよい。軌跡の形を相関させるだけで、
  値を比べないため

確認用の使い方（段階 0 の 2：D405 のカラーで手が取れるか）：

    python d405_hands.py ../../data/raw/test/accept_20261222_151119
    python d405_hands.py <接頭辞> --from-blob 14000 --to-blob 15000

接頭辞の横に P_sync_check/ を作り、系列（CSV）・グラフ・重ね描きの画像・集計（JSON）を出す。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "record"))
import session_io as sio  # noqa: E402

PALM_IDX = (0, 5, 9, 13, 17)        # 手首、人差し指・中指・薬指・小指の MCP
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")   # ブラウザ側と同じモデル
MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "models" / "hand_landmarker.task"
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
               (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
               (18, 19), (19, 20), (0, 17)]


def ensure_model(path: Path = MODEL_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"モデルを取得しています: {MODEL_URL}", flush=True)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def make_landmarker(model: Path, num_hands: int = 2):
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO, num_hands=num_hands,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5)
    return vision.HandLandmarker.create_from_options(opts)


@dataclass
class PalmSeries:
    """blob ごとの結果。検出なしのフレームは detected=False（座標は 0。NaN は使わない）。"""
    blob: np.ndarray            # int
    depth_ts_ms: np.ndarray     # 時間軸
    detected: np.ndarray        # bool
    n_hands: np.ndarray         # int
    palm_x: np.ndarray          # 正規化（0〜1）
    palm_y: np.ndarray
    handedness: list[str]
    score: np.ndarray           # 左右判定の信頼度
    landmarks: np.ndarray       # (N, 21, 2) 正規化。採用した手のもの


def _choose(res, hand: str | None, prev: np.ndarray | None) -> int | None:
    """追う手の番号。hand のラベルの手だけを候補にし、複数あれば直前の手のひら中心に近いほう。"""
    cand = [j for j, h in enumerate(res.handedness) if hand is None or h[0].category_name == hand]
    if not cand:
        return None
    if len(cand) == 1 or prev is None:
        return max(cand, key=lambda j: res.handedness[j][0].score)
    def dist(j):
        pts = np.array([[p.x, p.y] for p in res.hand_landmarks[j]])
        return float(np.hypot(*(pts[list(PALM_IDX)].mean(axis=0) - prev)))
    return min(cand, key=dist)


def palm_series(s: sio.Session, blobs, landmarker=None, progress_every: int = 1000,
                hand: str | None = "Right") -> PalmSeries:
    """blobs の各フレームのカラーに MediaPipe をかけ、追う手（hand のラベル）の手のひら中心を返す。

    hand=None なら左右を問わず、直前の位置に近い手を追う。blobs は昇順であること
    （VIDEO モードは時刻が単調増加でなければならない）。
    """
    import mediapipe as mp
    import cv2
    lm = landmarker or make_landmarker(ensure_model())
    blobs = np.asarray(blobs, dtype=np.int64)
    n = len(blobs)
    out = PalmSeries(blobs, np.zeros(n), np.zeros(n, bool), np.zeros(n, np.int64),
                     np.zeros(n), np.zeros(n), [""] * n, np.zeros(n), np.zeros((n, 21, 2)))
    ts0 = None
    last_ts = -1
    prev = None
    t_start = time.perf_counter()
    for i, k in enumerate(blobs):
        row = s.row(int(k))
        t = float(s.frames.depth_ts_ms[row])
        out.depth_ts_ms[i] = t
        ts0 = t if ts0 is None else ts0
        ts = max(int(round(t - ts0)), last_ts + 1)     # 単調増加の整数ミリ秒
        last_ts = ts
        rgb = cv2.cvtColor(s.color_bgr(int(k)), cv2.COLOR_BGR2RGB)
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        out.n_hands[i] = len(res.hand_landmarks)
        j = _choose(res, hand, prev) if res.hand_landmarks else None
        if j is not None:
            pts = np.array([[p.x, p.y] for p in res.hand_landmarks[j]])
            out.detected[i] = True
            out.palm_x[i], out.palm_y[i] = pts[list(PALM_IDX)].mean(axis=0)
            prev = np.array([out.palm_x[i], out.palm_y[i]])
            out.handedness[i] = res.handedness[j][0].category_name
            out.score[i] = res.handedness[j][0].score
            out.landmarks[i] = pts
        if progress_every and (i + 1) % progress_every == 0:
            el = time.perf_counter() - t_start
            print(f"  {i + 1} / {n} フレーム（{(i + 1) / el:.0f} fps、検出 {out.detected[:i + 1].mean() * 100:.0f} %）",
                  flush=True)
    return out


# ------------------------------------------------------------------ 確認（段階 0 の 2）

def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _palm_depth_mm(s: sio.Session, k: int, u: float, v: float) -> float | None:
    """カラーの正規化座標 (u, v) の手のひら中心に対応する深度［mm］（周囲 5×5 の有効画素の中央値）。

    D405 の深度とカラーは同じイメージャから出る（外部パラメータの並進 0.01 mm）。内部パラメータだけ
    違うので、正規化した光線で写す。
    """
    ci, di = s.meta["color_intrinsics"], s.meta["depth_intrinsics"]
    x = (u * ci["width"] - ci["ppx"]) / ci["fx"]
    y = (v * ci["height"] - ci["ppy"]) / ci["fy"]
    px, py = int(round(x * di["fx"] + di["ppx"])), int(round(y * di["fy"] + di["ppy"]))
    mm, valid = s.depth_mm(k)
    y0, y1, x0, x1 = max(py - 2, 0), min(py + 3, mm.shape[0]), max(px - 2, 0), min(px + 3, mm.shape[1])
    m = valid[y0:y1, x0:x1]
    return float(np.median(mm[y0:y1, x0:x1][m])) if m.any() else None


def check(prefix: str, from_blob: int | None, to_blob: int | None, n_overlays: int = 8,
          hand: str | None = "Right") -> int:
    import cv2
    s = sio.open_session(prefix)
    a = 0 if from_blob is None else max(0, from_blob)
    b = s.n_blobs - 1 if to_blob is None else min(s.n_blobs - 1, to_blob)
    blobs = np.arange(a, b + 1)
    outdir = s.paths.prefix.with_name(s.paths.prefix.name + "_sync_check")
    outdir.mkdir(exist_ok=True)
    print(f"セッション: {s.paths.prefix}\n対象: blob {a}〜{b}（{len(blobs)} フレーム）", flush=True)

    t0 = time.perf_counter()
    ps = palm_series(s, blobs, hand=hand)
    el = time.perf_counter() - t0

    det = ps.detected
    runs = [r for r in _runs(det)]
    long_runs = [r for r in runs if r[1] - r[0] + 1 >= 30]       # 1 秒以上続いた検出
    in_long = np.zeros(len(det), bool)
    for r0, r1 in long_runs:
        in_long[r0:r1 + 1] = True
    # 検出が続いた区間の中での抜け（1 秒以上の検出区間どうしの間が 0.5 秒未満なら、その間は抜け）
    holes = 0
    for (p0, p1), (q0, q1) in zip(long_runs, long_runs[1:]):
        if q0 - p1 - 1 < 15:
            holes += q0 - p1 - 1
    # なめらかさ：連続検出の中での y の 2 階差分（画素）。手の動きより大きければ揺れている
    jit = []
    for r0, r1 in long_runs:
        y = ps.palm_y[r0:r1 + 1] * sio.COLOR_H
        if len(y) >= 3:
            jit.extend(np.abs(np.diff(y, 2)).tolist())
    # 系列の跳び：連続して検出したフレームの間で、手のひら中心が 60 px 以上動いた回数（手の取り違えの目安）
    both = det[1:] & det[:-1]
    step = np.hypot(np.diff(ps.palm_x) * sio.COLOR_W, np.diff(ps.palm_y) * sio.COLOR_H)
    jumps = int(np.count_nonzero(both & (step > 60)))
    # 手のひら中心の深度（作業域 30〜50 cm に入っているか）
    idx = np.where(det)[0]
    pick = idx[np.linspace(0, len(idx) - 1, min(200, len(idx))).astype(int)] if len(idx) else []
    depths = [d for d in (_palm_depth_mm(s, int(blobs[i]), ps.palm_x[i], ps.palm_y[i]) for i in pick)
              if d is not None]

    summary = {
        "prefix": str(s.paths.prefix), "blobs": [int(a), int(b)], "frames": int(len(blobs)),
        "seconds_processed": el, "fps_processed": len(blobs) / el if el else None,
        "detected_frac": float(det.mean()) if len(det) else 0.0,
        "two_hands_frac": float((ps.n_hands >= 2).mean()) if len(det) else 0.0,
        "hand": hand,
        "jumps_gt_60px": jumps,
        "runs_ge_1s": len(long_runs),
        "frames_in_runs_ge_1s": int(in_long.sum()),
        "holes_inside_runs": int(holes),
        "palm_y_second_diff_px": ({"p50": float(np.median(jit)), "p95": float(np.percentile(jit, 95))}
                                  if jit else None),
        "handedness": {h: int(sum(1 for x in ps.handedness if x == h)) for h in ("Left", "Right")},
        "palm_depth_mm": ({"p5": float(np.percentile(depths, 5)), "p50": float(np.median(depths)),
                           "p95": float(np.percentile(depths, 95)), "n": len(depths)} if depths else None),
        "palm_definition": "mean of landmarks 0, 5, 9, 13, 17 (normalized x, y)",
    }

    # 系列の CSV
    with (outdir / "palm_series.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("blob,depth_ts_ms,detected,n_hands,palm_x,palm_y,handedness,score\n")
        for i in range(len(blobs)):
            f.write(f"{ps.blob[i]},{ps.depth_ts_ms[i]:.3f},{int(det[i])},{ps.n_hands[i]},"
                    f"{ps.palm_x[i]:.5f},{ps.palm_y[i]:.5f},{ps.handedness[i]},{ps.score[i]:.4f}\n")

    # グラフ：時間（depth_ts_ms）に対する手のひら中心の y と、検出の有無
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tt = (ps.depth_ts_ms - ps.depth_ts_ms[0]) / 1000
    fig, ax = plt.subplots(2, 1, figsize=(14, 6), sharex=True, gridspec_kw={"height_ratios": [4, 1]})
    yy = np.where(det, ps.palm_y, np.nan)    # 描画のためだけに NaN を使う（データには入れない）
    ax[0].plot(tt, yy, lw=0.6)
    ax[0].invert_yaxis()
    ax[0].set_ylabel("palm y (normalized, down +)")
    ax[1].fill_between(tt, 0, det.astype(float), step="mid", lw=0)
    ax[1].set_ylabel("detected")
    ax[1].set_xlabel("depth_ts (s from first frame)")
    fig.tight_layout()
    fig.savefig(outdir / "palm_y.png", dpi=110)
    plt.close(fig)

    # 重ね描き：検出の続いた区間から等間隔に選ぶ
    sel = np.where(in_long)[0]
    sel = sel[np.linspace(0, len(sel) - 1, min(n_overlays, len(sel))).astype(int)] if len(sel) else []
    for j, i in enumerate(sel):
        img = s.color_bgr(int(blobs[i])).copy()
        pts = (ps.landmarks[i] * [sio.COLOR_W, sio.COLOR_H]).astype(int)
        for p, q in CONNECTIONS:
            cv2.line(img, tuple(pts[p]), tuple(pts[q]), (0, 255, 0), 2, cv2.LINE_AA)
        c = (int(ps.palm_x[i] * sio.COLOR_W), int(ps.palm_y[i] * sio.COLOR_H))
        cv2.circle(img, c, 7, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(img, f"blob {ps.blob[i]}  {ps.handedness[i]} {ps.score[i]:.2f}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(outdir / f"overlay_{j:02d}.png"), img)
    summary["overlays"] = len(sel)
    s.close()

    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print("\n--- D405 のカラーでの手の検出 ---")
    print(f"  処理         : {len(blobs)} フレーム、{el:.0f} 秒（{summary['fps_processed']:.0f} fps）")
    print(f"  追う手       : {hand or '左右を問わない'}")
    print(f"  検出したフレーム : {det.mean() * 100:.1f} %（画面に 2 本 {summary['two_hands_frac'] * 100:.1f} %）")
    print(f"  系列の跳び   : 1 フレームで 60 px 以上 {jumps} 回（手の取り違えの目安）")
    print(f"  1 秒以上続いた検出 : {len(long_runs)} 区間、計 {in_long.sum()} フレーム"
          f"（{in_long.sum() / 30:.0f} 秒）、区間の間の短い抜け {holes} フレーム")
    if jit:
        print(f"  y のなめらかさ : 2 階差分 中央値 {summary['palm_y_second_diff_px']['p50']:.2f} px / "
              f"p95 {summary['palm_y_second_diff_px']['p95']:.2f} px")
    if depths:
        d = summary["palm_depth_mm"]
        print(f"  手のひら中心の深度 : p5 {d['p5']:.0f} / 中央値 {d['p50']:.0f} / p95 {d['p95']:.0f} mm"
              f"（{d['n']} フレームから）")
    print(f"  出力         : {outdir}")
    return 0


def main() -> int:
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(errors="replace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description="D405 のカラーで手が取れるかを確かめる（A6 の D405 側）")
    ap.add_argument("prefix")
    ap.add_argument("--from-blob", type=int, default=None)
    ap.add_argument("--to-blob", type=int, default=None)
    ap.add_argument("--overlays", type=int, default=8)
    ap.add_argument("--hand", default="Right", choices=["Right", "Left", "any"],
                    help="追う手（左右判定のラベル）。any は左右を問わず直前の位置に近い手")
    a = ap.parse_args()
    return check(a.prefix, a.from_blob, a.to_blob, a.overlays, None if a.hand == "any" else a.hand)


if __name__ == "__main__":
    sys.exit(main())

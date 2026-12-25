"""両カメラの位置関係（A5）が、この収録でも成り立っているかを確かめる。データセットを作る前に必ず通す。

    python pipeline/dataset/check_extrinsics.py <D405 の接頭辞> <ブラウザのセッションのフォルダ>

A5 は較正したときの位置関係なので、そのあとで PC の画面の角度や D405 の固定が動けば成り立たない。動いても
記録には何も出ず、別の場所の深度を黙って読む（2026-12-25 の試験収録で、約 3.5°・33 画素のずれが見つかった）。

方法：同じ瞬間の手を両方のカメラで見る。
- D405 のカラーに MediaPipe をかけたランドマークを、D405 の深度で 3 次元に戻し、A2・A5・A1 で内蔵カメラの画像に写す
- ブラウザが記録したランドマークとの差（画素）をとる。較正が正しければ 0 のまわりに散らばる
- 指先と親指は細く、深度が背景に落ちやすいので使わない（手首・指の付け根・第 2 関節）
- 時刻の補正（A6）が要るので、先に sync/offset.py を通すこと。時刻差の小さい組だけを使う

差の中央値が MAX_OFFSET_PX を超えたら不合格（終了コード 1）。そのとき、**仮の外部パラメータ**を推定して
webcam_to_d405_provisional.json に書く（A5 の並進はそのままに、回転だけを手の対応点から直したもの）。これは道具の
確認に使うためのもので、**本番の正解には使わない**。手のランドマークは較正板より 1 桁粗い。A5 をやり直すこと。

出力：data/derived/a5check/<ブラウザのセッション名>/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "pipeline" / "record"), str(ROOT / "pipeline" / "sync")]
from dataset.depth_map import DepthProjector, distort_project, landmark_pixels  # noqa: E402

POINTS = (0, 5, 6, 9, 10, 13, 14, 17, 18)
MAX_OFFSET_PX = 3.0         # 40 cm で約 2.4 mm、角度で 0.34°
MAX_PAIR_DT_MS = 8.0        # この時刻差以内の組だけを使う（手の動きの分のずれを減らす）
N_FRAMES = 300              # 調べる映像フレームの数（収録の全体に均等に散らす）
MIN_POINTS = 200            # これより対応点が少なければ判定しない（不合格にする）


def rodrigues(r):
    import cv2
    return cv2.Rodrigues(np.asarray(r, float))[0]


def project_color_points(Y, R, t, pr):
    """D405 のカラーの座標系の点（N, 3）を、X_web = R·Y + t で内蔵カメラの画素に写す。"""
    X = Y @ R.T + t
    return np.stack(distort_project(X[:, 0], X[:, 1], X[:, 2], pr.K, pr.dist), 1)


def fit_rotation(Y, U, R0, t0, pr):
    """並進を固定して、R0 に左から掛ける小さい回転（内蔵カメラの軸、回転ベクトル）を求める。

    外れ値に強い損失で当てはめ、残差が大きい対応（別の手・背景）を除いてもう一度当てはめる。
    """
    from scipy.optimize import least_squares
    err = lambda r, y, u: u - project_color_points(y, rodrigues(r) @ R0, t0, pr)
    r = least_squares(lambda r: (err(r, Y, U) / 3.0).ravel(), np.zeros(3), loss="soft_l1").x
    for _ in range(3):
        d = np.hypot(*err(r, Y, U).T)
        q = d <= max(6.0, 4.0 * np.median(d))
        r = least_squares(lambda r: (err(r, Y[q], U[q]) / 3.0).ravel(), r, loss="soft_l1").x
    return r


def lift(lm_norm, depth, pr, Kc, dc, Rc, tc):
    """D405 のカラーのランドマーク（正規化座標、21 点）→ カラーの座標系の 3 次元の点。読めない点は None。"""
    import cv2
    px = np.asarray(lm_norm, float) * [pr.dW, pr.dH] - 0.5
    n = cv2.undistortPoints(px.reshape(-1, 1, 2), Kc, dc)[:, 0]
    out = {}
    for i in POINTS:
        z = 400.0
        for _ in range(3):      # カラーの光線の上の点を深度の画素に写す。深度が分かるほど正確になるので繰り返す
            q = Rc.T @ (np.array([n[i, 0] * z, n[i, 1] * z, z]) - tc)
            u, v = int(round(q[0] / q[2] * pr.fx + pr.px)), int(round(q[1] / q[2] * pr.fy + pr.py))
            z = 0.0
            if 3 <= u < pr.dW - 3 and 3 <= v < pr.dH - 3:
                w = depth[v - 2:v + 3, u - 2:u + 3]; w = w[w > 0]
                if len(w) >= 20 and w.max() - w.min() <= 25:      # 縁（奥行きの段差）は使わない
                    z = float(np.median(w))
            if z == 0.0:
                break
        if z > 0:
            out[i] = np.array([n[i, 0] * z, n[i, 1] * z, z])
    return out


def collect(prefix: str, web: Path, pr: DepthProjector, lag_ms: float, n_frames: int = N_FRAMES):
    """対応点：D405 のカラーの座標系の 3 次元 (N, 3)、内蔵カメラの画素 (N, 2)、時刻［秒］(N,)。"""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    import session_io as sio
    from d405_hands import ensure_model
    s = sio.open_session(prefix)
    pr.check_session(s.meta)
    m = s.frames.blob_index >= 0
    T, B = s.frames.depth_ts_ms[m], s.frames.blob_index[m]
    byt: dict[float, list[dict]] = {}
    for line in open(web / "handframes.jsonl", encoding="utf-8"):
        h = json.loads(line); byt.setdefault(h["timestampMs"], []).append(h)
    ts = np.array(sorted(byt))
    j = np.array([int(np.argmin(np.abs(T - (t + lag_ms)))) for t in ts])
    ok = np.flatnonzero(np.abs(T[j] - (ts + lag_ms)) <= MAX_PAIR_DT_MS)
    ok = ok[np.unique(np.linspace(0, len(ok) - 1, min(n_frames, len(ok))).astype(int))]
    lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model())), running_mode=vision.RunningMode.IMAGE, num_hands=2))
    c = pr.d405["color"]; Kc, dc = np.array(c["K"]), np.array(c["coeffs"])
    Rc, tc = np.array(pr.d405["depth_to_color"]["R"]), np.array(pr.d405["depth_to_color"]["t_mm"])
    Y, U, tt = [], [], []
    for i in ok:
        k = int(B[j[i]]); raw, bgr = s.pair(k)
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        a = sorted(([[p.x, p.y] for p in h] for h in res.hand_landmarks), key=lambda q: np.mean([p[0] for p in q]))
        b = sorted((landmark_pixels(h) for h in byt[ts[i]]), key=lambda q: q[:, 0].mean())
        if not a or len(a) != len(b):       # 映っている手の数が違うフレームは、対応が決まらないので使わない
            continue
        depth = raw.astype(np.float32) * np.float32(s.depth_scale_m * 1000.0)
        for q, uv in zip(a, b):             # 左右のラベルは誤りうるので、横の並びで対応づける
            for p, X in lift(q, depth, pr, Kc, dc, Rc, tc).items():
                if 5 < uv[p, 0] < pr.W - 5 and 5 < uv[p, 1] < pr.H - 5:
                    Y.append(X); U.append(uv[p]); tt.append((ts[i] - ts[0]) / 1000.0)
    s.close()
    return np.array(Y).reshape(-1, 3), np.array(U).reshape(-1, 2), np.array(tt), len(ok)


def judge(Y, U, t_s, pr) -> dict:
    """A5 のままでの差と、回転だけを直したときの値。"""
    R0, t0 = pr.R5.T, -pr.R5.T @ pr.T5
    e = U - project_color_points(Y, R0, t0, pr)
    med = np.median(e, 0)
    out = {"n_points": len(Y), "offset_px": med.round(2).tolist(), "offset_norm_px": round(float(np.hypot(*med)), 2),
           "scatter_px": np.median(np.abs(e - med), 0).round(2).tolist(), "max_offset_px": MAX_OFFSET_PX}
    out["ok"] = bool(len(Y) >= MIN_POINTS and out["offset_norm_px"] <= MAX_OFFSET_PX)
    r = fit_rotation(Y, U, R0, t0, pr)
    e2 = U - project_color_points(Y, rodrigues(r) @ R0, t0, pr)
    edges = np.quantile(t_s, np.linspace(0, 1, 5))
    parts = [fit_rotation(Y[q], U[q], R0, t0, pr) for a, b in zip(edges[:-1], edges[1:]) if (q := (t_s >= a) & (t_s <= b)).sum() >= 50]
    out["rotation_fix_deg"] = np.degrees(r).round(3).tolist()
    out["rotation_fix_quarters_deg"] = np.degrees(parts).round(2).tolist()      # 収録の間に動いていないか
    out["residual_after_fix_px"] = round(float(np.median(np.hypot(*e2.T))), 2)
    out["offset_after_fix_px"] = np.median(e2, 0).round(2).tolist()
    R_new = pr.R5 @ rodrigues(r).T                                              # X_color = R_new · X_web + T
    out["_R"], out["_T"] = R_new, -R_new @ t0
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("d405"); ap.add_argument("web", type=Path)
    ap.add_argument("--extrinsics", type=Path, help="calib/ の A5 の代わりに調べる webcam_to_d405.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "derived" / "a5check")
    a = ap.parse_args()
    meta = json.loads((a.web / "meta.json").read_text(encoding="utf-8"))
    if "a6" not in meta:
        print("meta.json に a6 が無い。先に pipeline/sync/offset.py を通すこと"); return 1
    pr = DepthProjector(extrinsics=a.extrinsics)
    Y, U, t_s, nf = collect(a.d405, a.web, pr, meta["a6"]["lagMs"])
    if len(Y) < MIN_POINTS:
        print(f"対応点が {len(Y)} 個しかない（{MIN_POINTS} 個以上要る）。判定できない"); return 1
    r = judge(Y, U, t_s, pr)
    R, T = r.pop("_R"), r.pop("_T")
    out = a.out / a.web.name; out.mkdir(parents=True, exist_ok=True)
    r["extrinsics"] = str(a.extrinsics) if a.extrinsics else "calib/webcam_to_d405.json"
    print(f"調べたフレーム {nf}、対応点 {r['n_points']}（{r['extrinsics']}）")
    print(f"  差の中央値（右, 下）：{r['offset_px']} 画素、大きさ {r['offset_norm_px']}（基準 {MAX_OFFSET_PX} 以下）、散らばり {r['scatter_px']}")
    print(f"  回転を直すと：{r['rotation_fix_deg']} 度（x, y, z）で、残差の中央値 {r['residual_after_fix_px']} 画素")
    print(f"  収録を 4 つに分けた推定（x, y, z）：{r['rotation_fix_quarters_deg']}")
    name = "check.json" if a.extrinsics is None else "check_provisional.json"
    (out / name).write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    if r["ok"]:
        print("合格：" + ("渡した外部パラメータは、この収録で成り立っている（この収録から推定した値なら、当然そうなる）" if a.extrinsics else "A5 はこの収録でも成り立っている")); return 0
    print("✗ 不合格：両カメラの位置関係が A5 のときと違う。この収録の深度は、calib/ のままでは使えない")
    if a.extrinsics is None:
        p = out / "webcam_to_d405_provisional.json"
        p.write_text(json.dumps({
            "from": "builtin_webcam", "to": "d405_color_848x480", "convention": "X_d405 = R @ X_webcam + T (mm)",
            "provisional": True, "source": f"check_extrinsics.py が {a.web.name} の手の対応点から推定。並進は A5、回転だけを直した。本番の正解には使わない",
            "R": R.tolist(), "T_mm": T.tolist(), "rotation_fix_deg": r["rotation_fix_deg"],
        }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"  仮の外部パラメータ（道具の確認用）：{p}")
    return 1


if __name__ == "__main__":
    sys.exit(main())

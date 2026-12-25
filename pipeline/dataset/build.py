"""1 セッションの収録から、学習・評価に使う配列を作る（pipeline/CLAUDE.md「データセット構築」）。

    python pipeline/sync/offset.py              <D405 の接頭辞> <ブラウザのフォルダ>     # A6
    python pipeline/dataset/check_extrinsics.py <D405 の接頭辞> <ブラウザのフォルダ>     # A5 が成り立っているか
    python pipeline/dataset/build.py            <D405 の接頭辞> <ブラウザのフォルダ>

手順：左右のラベルの補正（labels.py）→ ペアリング → 深度を内蔵カメラの画像に写して読む（depth_map.py）
→ もう一方の手や背景を読んだ点を無効にする → 速さ → 42 次元の入力 → 学習用・評価用の印。

check_extrinsics.py が合格していなければ止まる。--extrinsics で仮の外部パラメータを渡すと作れるが、結果に
provisional の印が付く（道具の確認用。学習・評価に使わない）。

出力：data/derived/dataset/<ブラウザのセッション名>/
  hands.npz         1 行 1 手（handframes.jsonl の行の順）。列は COLUMNS
  containers.jsonl  映像フレームごとの containers。heldBy を補正したラベルに直し、holderVisible を足したもの
  summary.json      件数、除外の理由ごとの割合、較正と A6 の値
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "pipeline" / "record")]
from core.geometry import PALM, hand_length_mp, mean_hand_pose, palm_center_2d  # noqa: E402
from core.model_input import model_input, normalized_landmarks                    # noqa: E402
from dataset.depth_map import DepthProjector, landmark_pixels, read_landmarks      # noqa: E402
from dataset.labels import correct_containers, correct_labels                      # noqa: E402
from dataset.visibility import FINGER_RADIUS_MM, visible_points, wrist_hidden      # noqa: E402

MAX_PAIR_DT_MS = 17.0           # D405 のフレーム間隔の半分（16.7 ms）。これを超えるのは D405 側が抜けたとき
SPEED_SPAN = 2                  # 速さは前後 SPEED_SPAN フレーム（計 5 フレーム）の幅で求める
SPEED_MAX_GAP_MS = 110.0        # その間で隣り合うフレームがこれより離れたら、速さは決めない（D405 の 3 フレーム分。時刻の
                                # 16 ms 刻みで、対応する D405 のフレームは 1 つ飛ぶ＝66.7 ms ことがある）
TRAIN_MAX_SPEED = 300.0         # mm/s
EVAL_MAX_SPEED = 100.0
OCCLUDER_MARGIN_PX = 40.0       # もう一方の手の輪郭（21 点の凸包）を、この幅だけ広げて「重なり」とみなす
OCCLUDER_NEARER_MM = 40.0       # 重なった点の深度が、自分の手よりこれ以上手前なら、もう一方の手を読んでいる
MAX_HAND_DEPTH_MM = 700.0      # 手の点の深度の中央値がこれより遠い「手」は使わない（顔を手と誤検出したもの。作業域は 300〜500 mm）
MAX_DEPTH_FROM_HAND_MM = 200.0  # 手の点の深度の中央値からこれ以上離れた点は、同じ手ではありえない（手長は最大でも約 200 mm）

COLUMNS = {
    "line": "handframes.jsonl の行番号（0 から）", "frame": "映像フレームの番号", "timestampMs": "フレームの時刻（A6 の補正前）",
    "captureMs": "撮像時刻（timestampMs + L）", "blob": "対応づけた D405 の blob_index", "pairDtMs": "D405 の時刻 − 撮像時刻",
    "phaseTask": "工程の区間なら True（手振りなら False）", "trial": "試行の番号",
    "isRight": "補正したラベルが Right", "rawIsRight": "元のラベルが Right", "labelSuspect": "ラベルを信用できない",
    "track": "追跡の番号", "input": "モデル入力 42 次元（補正したラベルで左手を反転）",
    "depthMm": "21 点の深度［mm］（内蔵カメラの Z。その画素に見えている、その手の皮膚。隠れた点では手前の指や甲。無効なら 0）",
    "valid": "その手の皮膚の深度を読めたか（もう一方の手・背景・指の縁は除く）。隠れているかは pointVisible",
    "wristMm": "手首の深度（正解。無効なら 0）", "speedMmS": "手のひら中心の速さ（決まらなければ −1）",
    "handLengthMp": "L_mp", "zPnp": "Z_pnp（求まらなければ 0）",
    "wristResidualMm": "手首の深度 − 手の形から予想される深度（決まらなければ 0）。診断用。選別には使わない",
    "wristHidden": "手首が自分の指に隠れている（visibility.py。2 次元だけで判定）。学習にも評価にも使わない",
    "pointVisible": "21 点が自分の手に隠れずに見えているか（visibility.py。2 次元だけで判定。迷えば False）",
    "shapeZ": "21 点の深度。worldLandmarks の形を姿勢に合わせた値（第 6.1 節の P_i.z。求まらなければ 0）",
    "world": "worldLandmarks の 63 次元［mm］（補正したラベルで左手の x を反転。null なら 0）",
    "labelChanged": "ラベルを直した手（worldLandmarks の形は、元の誤ったラベルの側に合っている）",
    "gesture": "シミュレータの判定（FIST / OPEN / NONE、操作に使わなかった手は空）。姿勢ごとの集計用",
    "train": "手首の学習に使える", "eval": "手首の評価に使える",
    "trainMotion": "学習の条件のうち、手首が読めて見えていることを除いたもの（21 点の学習用）", "evalMotion": "同じく評価の条件",
}


def pair_frames(t_ms: np.ndarray, d_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """t_ms の各時刻に最も近い d_ms の番号と、時刻差 d − t。d_ms は昇順。"""
    i = np.clip(np.searchsorted(d_ms, t_ms), 1, len(d_ms) - 1)
    i = np.where(t_ms - d_ms[i - 1] <= d_ms[i] - t_ms, i - 1, i)
    return i, d_ms[i] - t_ms


def invalidate_occluded(z: list[np.ndarray], ok: list[np.ndarray], uv: list[np.ndarray]) -> list[np.ndarray]:
    """もう一方の手に隠れて、その手の深度を読んでいる点を無効にする。新しい valid を返す。

    点がもう一方の手の輪郭（OCCLUDER_MARGIN_PX だけ広げる。手首から先の腕も少し含む）に入り、かつ自分の手の
    （輪郭の外にある点の）中央値より OCCLUDER_NEARER_MM 以上手前なら、隠れているとみなす。輪郭の外に 3 点も残らない
    手は、自分の深度が分からないので、輪郭の中の点をすべて無効にする。ただし、相手のほうが奥にあれば隠れない。
    """
    import cv2
    out = [o.copy() for o in ok]
    if len(z) != 2:
        return out
    for a, b in ((0, 1), (1, 0)):
        hull = cv2.convexHull(uv[b].astype(np.float32))
        over = np.array([cv2.pointPolygonTest(hull, (float(p[0]), float(p[1])), True) >= -OCCLUDER_MARGIN_PX for p in uv[a]])
        if not (over & ok[a]).any() or not ok[b].any():
            continue
        free = ok[a] & ~over
        if free.sum() >= 3:
            out[a] &= ~(over & (z[a] < np.median(z[a][free]) - OCCLUDER_NEARER_MM))
        else:
            inside_a = cv2.convexHull(uv[a].astype(np.float32))
            free_b = ok[b] & np.array([cv2.pointPolygonTest(inside_a, (float(p[0]), float(p[1])), True) < -OCCLUDER_MARGIN_PX for p in uv[b]])
            # 相手の、重なっていない点が自分より奥にあるなら、自分が手前（隠れていない）
            if not (free_b.sum() >= 3 and np.median(z[b][free_b]) > np.median(z[a][ok[a]]) + OCCLUDER_NEARER_MM):
                out[a] &= ~over
    return out


def in_other_hand(uv: list[np.ndarray], radius_px: list[float]) -> list[np.ndarray]:
    """もう一方の手の輪郭（21 点の凸包を、指の太さだけ広げたもの）に入る点。どちらの皮膚を読んだか確かでないので、
    どちらが手前でも使わない（全体の 0.06 %。2026-12-25 の試験収録）。"""
    import cv2
    out = [np.zeros(21, bool) for _ in uv]
    if len(uv) == 2:
        for a, b in ((0, 1), (1, 0)):
            hull = cv2.convexHull(uv[b].astype(np.float32))
            out[a] = np.array([cv2.pointPolygonTest(hull, (float(p[0]), float(p[1])), True) >= -radius_px[b] for p in uv[a]])
    return out


def too_far(z: np.ndarray, ok: np.ndarray) -> bool:
    """手としては遠すぎる（顔などの誤検出）。顔も皮膚なので、点ごとの規則では外れない。"""
    return bool(ok.any()) and float(np.median(z[ok])) > MAX_HAND_DEPTH_MM


def invalidate_far(z: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """手の長さより離れた深度（背景や体）を読んでいる点を無効にする。手ごと遠すぎれば、21 点とも無効にする。新しい valid を返す。

    しきい値は体の作りで決め、MediaPipe の手の形（worldLandmarks）は使わない。形から外れた点を捨てると、MediaPipe が
    苦手な姿勢の正しい正解まで捨て、評価がベースラインに有利に偏る。
    """
    if not ok.any() or too_far(z, ok):
        return np.zeros_like(ok)
    return ok & (np.abs(z - np.median(z[ok])) <= MAX_DEPTH_FROM_HAND_MM)


def palm_speed(track: np.ndarray, frame: np.ndarray, t_ms: np.ndarray, palm3d: np.ndarray, has: np.ndarray) -> np.ndarray:
    """手のひら中心の速さ［mm/s］。追跡ごとに、前後 SPEED_SPAN フレームの直線の当てはめの傾き。

    隣り合うフレームの差は使わない（timestampMs は 16 ms 刻みで、速度が最大 48 % ずれる）。t_ms には対応づけた
    D405 の depth_ts_ms（等間隔で正確）を渡す。5 フレームがそろわない、または間が空いているところは −1。
    """
    out = np.full(len(track), -1.0)
    n = 2 * SPEED_SPAN + 1
    for k in np.unique(track):
        i = np.flatnonzero((track == k) & has)
        for c in range(SPEED_SPAN, len(i) - SPEED_SPAN):
            j = i[c - SPEED_SPAN:c + SPEED_SPAN + 1]
            t = t_ms[j]
            if len(j) < n or np.diff(t).max() > SPEED_MAX_GAP_MS or t[-1] <= t[0]:
                continue
            d = (t - t.mean()) / 1000.0
            out[i[c]] = float(np.linalg.norm((d[:, None] * palm3d[j]).sum(0) / (d * d).sum()))
    return out


# ------------------------------------------------------------------ 深度を読む（並列）

_S = _P = None


def _init(prefix, extrinsics):
    global _S, _P
    import session_io as sio
    _S, _P = sio.open_session(prefix), DepthProjector(extrinsics=extrinsics)


def _read(job):
    """1 フレーム分：(行番号の列, 手の列, blob) → 手ごとの (行番号, 深度, valid, 別の面を読んで無効にした数（手ごと遠すぎれば -1）, L_mp, 形の深度)"""
    lines, hands, blob = job
    depth, _ = _S.depth_mm(blob)
    uv = [landmark_pixels(h) for h in hands]
    al = np.vstack(uv)
    zmap = _P.render(depth, (*(al.min(0) - 8), *(al.max(0) + 8)))
    got = [read_landmarks(zmap, q) for q in uv]
    z, ok = [g[0] for g in got], [g[1] for g in got]
    ok2 = invalidate_occluded(z, [invalidate_far(a, b) for a, b in zip(z, ok)], uv)
    rad = [FINGER_RADIUS_MM * _P.K[0, 0] / (np.median(a[b]) if b.any() else 400.0) for a, b in zip(z, ok2)]
    ok2 = [b & ~o for b, o in zip(ok2, in_other_hand(uv, rad))]
    out = []
    for i, h, zz, a, b in zip(lines, hands, z, ok, ok2):
        pose = mean_hand_pose(h)
        out.append((i, np.where(b, zz, 0.0), b, -1 if too_far(zz, a) else int((a & ~b).sum()), hand_length_mp(h) or 0.0,
                    pose["points"][:, 2] if pose else np.zeros(21)))
    return out


def wrist_residual(z, ok, shape_z) -> float:
    """手首の深度 − 手の形から予想される深度。形は、ほかの点の深度の比の中央値で合わせる。決まらなければ 0。"""
    q = ok.copy(); q[0] = False
    if not ok[0] or q.sum() < 8 or shape_z[0] <= 0:
        return 0.0
    return float(z[0] - np.median(z[q] / shape_z[q]) * shape_z[0])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("d405"); ap.add_argument("web", type=Path)
    ap.add_argument("--extrinsics", type=Path, help="仮の外部パラメータ。結果に provisional の印が付く")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "derived" / "dataset")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    t0 = time.perf_counter()
    import session_io as sio
    meta = json.loads((a.web / "meta.json").read_text(encoding="utf-8"))
    if "a6" not in meta:
        print("meta.json に a6 が無い。先に pipeline/sync/offset.py を通すこと"); return 1
    if meta["a6"]["d405"] != Path(a.d405).name:
        print(f"a6 は別の D405 の記録（{meta['a6']['d405']}）で推定した値。offset.py をやり直すこと"); return 1
    if a.extrinsics is None:
        chk = ROOT / "data" / "derived" / "a5check" / a.web.name / "check.json"
        if not chk.exists() or not json.loads(chk.read_text(encoding="utf-8"))["ok"]:
            print("check_extrinsics.py に合格していない（A5 がこの収録で成り立っていない、または未確認）。止める"); return 1
    lag = float(meta["a6"]["lagMs"])

    state = [json.loads(line) for line in open(a.web / "state.jsonl", encoding="utf-8")]
    frame_of = {r["timestampMs"]: i for i, r in enumerate(state)}
    H = [json.loads(line) for line in open(a.web / "handframes.jsonl", encoding="utf-8")]
    n = len(H)
    ts = np.array([h["timestampMs"] for h in H]); fr = np.array([frame_of[t] for t in ts])
    palm2 = np.array([palm_center_2d(h) for h in H])
    raw = [h["handedness"] for h in H]
    lab = correct_labels(ts, fr, palm2, raw, [h["handednessScore"] for h in H])

    s = sio.open_session(a.d405)
    DepthProjector(extrinsics=a.extrinsics).check_session(s.meta)
    m = s.frames.blob_index >= 0
    T, B = s.frames.depth_ts_ms[m], s.frames.blob_index[m]
    i, dt = pair_frames(ts + lag, T)
    blob, t_d = B[i], T[i]
    s.close()
    paired = np.abs(dt) <= MAX_PAIR_DT_MS

    jobs = []
    for f in np.unique(fr[paired]):
        k = np.flatnonzero(fr == f)
        jobs.append((k.tolist(), [H[j] for j in k], int(blob[k[0]])))
    z = np.zeros((n, 21)); ok = np.zeros((n, 21), bool); shape = np.zeros((n, 21)); lmp = np.zeros(n); occ = np.zeros(n, int)
    with Pool(a.jobs, _init, (a.d405, a.extrinsics)) as pool:
        for r in pool.imap_unordered(_read, jobs, chunksize=32):
            for j, zz, b, no, L, sh in r:
                z[j], ok[j], occ[j], lmp[j], shape[j] = zz, b, no, L, sh

    # 手のひら中心の 3 次元（有効な点の平均の深度と、2 次元の中心の光線）
    pk = list(PALM)
    has = ok[:, pk].sum(1) >= 4
    zp = np.array([np.median(z[j, pk][ok[j, pk]]) if has[j] else 0.0 for j in range(n)])
    xy = np.array([np.mean(np.array(normalized_landmarks(h))[pk], 0) for h in H])
    speed = palm_speed(lab.track, fr, t_d, np.c_[xy * zp[:, None], zp], has & paired)

    fixed = [{**h, "handedness": l} for h, l in zip(H, lab.label)]
    res = np.array([wrist_residual(z[j], ok[j], shape[j]) for j in range(n)])
    right = np.array([x == "Right" for x in lab.label])
    hand_z = np.array([np.median(z[j][ok[j]]) if ok[j].any() else 400.0 for j in range(n)])
    rad = FINGER_RADIUS_MM * DepthProjector(extrinsics=a.extrinsics).K[0, 0] / hand_z
    px = [landmark_pixels(h) for h in H]
    hidden = np.array([wrist_hidden(px[j], right[j], rad[j]) for j in range(n)])
    seen = np.array([visible_points(px[j], right[j], rad[j], H[j]["width"], H[j]["height"]) for j in range(n)])
    motion = paired & ~lab.suspect & (speed >= 0)
    base = motion & ok[:, 0] & ~hidden
    world = np.array([[c for p in h["worldLandmarks"] for c in ((p["x"] if r else -p["x"]), p["y"], p["z"])]
                      if h["worldLandmarks"] else [0.0] * 63 for h, r in zip(H, right)])
    gest = [next((x.get("gesture") or "" for x in state[f]["hands"] if x["selected"] and x["label"] == lb
                  and np.hypot(x["palm"][0] - c[0], x["palm"][1] - c[1]) < 1e-3), "") for f, lb, c in zip(fr, raw, palm2)]
    cols = {
        "line": np.arange(n), "frame": fr, "timestampMs": ts, "captureMs": ts + lag, "blob": blob, "pairDtMs": dt,
        "phaseTask": np.array([state[f]["phase"] == "task" for f in fr]), "trial": np.array([state[f]["trial"] for f in fr]),
        "isRight": right, "rawIsRight": np.array([x == "Right" for x in raw]),
        "labelSuspect": lab.suspect, "track": lab.track, "input": np.array([model_input(h) for h in fixed]),
        "depthMm": z, "valid": ok, "wristMm": z[:, 0], "speedMmS": speed, "handLengthMp": lmp, "zPnp": shape[:, 0],
        "wristResidualMm": res, "wristHidden": hidden,
        "pointVisible": seen, "shapeZ": shape, "world": world, "labelChanged": np.array([x != y for x, y in zip(raw, lab.label)]),
        "gesture": np.array(gest), "trainMotion": motion & (speed <= TRAIN_MAX_SPEED), "evalMotion": motion & (speed <= EVAL_MAX_SPEED),
        "train": base & (speed <= TRAIN_MAX_SPEED), "eval": base & (speed <= EVAL_MAX_SPEED),
    }
    assert set(cols) == set(COLUMNS)

    by_frame: dict[int, list[dict]] = {}
    for j in range(n):
        by_frame.setdefault(int(fr[j]), []).append({"raw": raw[j], "fixed": lab.label[j], "palm": palm2[j].tolist()})
    out = a.out / a.web.name; out.mkdir(parents=True, exist_ok=True)
    changed = 0
    with open(out / "containers.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for k, r in enumerate(state):
            c = correct_containers(r["containers"], by_frame.get(k, []))
            changed += any(x["lid"]["heldBy"] != y["lid"]["heldBy"] for x, y in zip(c, r["containers"]))
            f.write(json.dumps({"timestampMs": r["timestampMs"], "frame": k, "containers": c}, ensure_ascii=False) + "\n")
    np.savez_compressed(out / "hands.npz", **cols)

    checked = np.array([o is not None for o in lab.order])
    pct = lambda x: round(100.0 * float(np.mean(x)), 2)
    q = lambda v: np.quantile(v, [0, .05, .5, .95, 1]).round(1).tolist() if len(v) else []
    summary = {
        "session": a.web.name, "d405": Path(a.d405).name, "subjectId": meta["subjectId"],
        "provisional": a.extrinsics is not None, "extrinsics": str(a.extrinsics) if a.extrinsics else "calib/webcam_to_d405.json",
        "lagMs": lag, "clockOffsetMs": meta["clock"]["offsetMs"], "hands": n,
        "labels": {
            "changed_pct": pct([x != y for x, y in zip(raw, lab.label)]), "suspect_pct": pct(lab.suspect), "order_checkable": int(checked.sum()),
            "raw_vs_order_pct": pct([o != x for o, x in zip(lab.order, raw) if o]) if checked.any() else None,
            "fixed_vs_order_pct": pct([o != x for o, x in zip(lab.order, lab.label) if o]) if checked.any() else None,
            "frames_heldBy_changed": int(changed),
        },
        "pairDtMs_rms": round(float(np.sqrt(np.mean(dt[paired] ** 2))), 2), "unpaired_pct": pct(~paired),
        "valid_pct_by_landmark": [pct(ok[:, k]) for k in range(21)],
        "visible_pct_by_landmark": {g: [pct(seen[np.array(gest) == g][:, k]) for k in range(21)] for g in ("OPEN", "FIST") if g in gest},
        "points_on_other_surface": int(occ[occ > 0].sum()), "hands_with_points_on_other_surface_pct": pct(occ > 0),
        "wristMm_quantiles_0_5_50_95_100": q(z[ok[:, 0], 0]),
        "hands_too_far": int((occ < 0).sum()),
        "excluded_pct": {"wrist_invalid": pct(~ok[:, 0]), "wrist_hidden": pct(hidden), "label_suspect": pct(lab.suspect), "speed_unknown": pct(speed < 0),
                         "speed_over_train": pct(speed > TRAIN_MAX_SPEED), "speed_over_eval": pct(speed > EVAL_MAX_SPEED)},
        "train": int(cols["train"].sum()), "eval": int(cols["eval"].sum()),
        "columns": COLUMNS,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "columns"}, ensure_ascii=False, indent=1))
    if a.extrinsics:
        print("⚠ 仮の外部パラメータで作った。道具の確認用で、学習・評価には使わない")
    print(f"保存：{out}（{time.perf_counter() - t0:.0f} 秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

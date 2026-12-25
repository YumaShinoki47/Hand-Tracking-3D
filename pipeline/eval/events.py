"""侵入イベントの正解を数え、「カメラ寄りから奥へ入る場面」がいくつあるかを出す（原稿の適用範囲に書く）。

    python pipeline/eval/events.py data/derived/dataset/<セッション>...

21 点の深度は「その画素に見えている、その手の皮膚」なので、手の裏側（カメラから見えない側）が先に円柱に入っても、
見えている皮膚が入るまで気づかない。どれくらい起きるかを 2 通りで見る：
- 向きの件数：侵入の始まりで、入った点がカメラ側（軸より手前）にあり、手が主に奥へ動いていたもの
- 厚みを仮定した件数：見えている皮膚に加えて、視線に沿って THICKNESS_MM だけ奥にも皮膚があるとしたときに、新しく
  現れる侵入と、早く始まる侵入。D405 にも裏側は見えないので、仮定による見積もりであって正解ではない

出力：各セッションのフォルダの events.json と、合計の表示
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "pipeline")]
from core.contamination import RADIUS_MM, ContaminationCounter, lid_closed      # noqa: E402

THICKNESS_MM = (20.0, 40.0)     # 指 1 本の厚み、拳の厚みのおよその値
LOOK_BACK_MS = 270.0            # 手の動きを見る幅（約 8 フレーム）
MIN_MOVE_MM = 10.0              # これより小さい動きは、向きを決めない


def hand_positions(input42: np.ndarray, is_right: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """(N, 21, 3) カメラ座標［mm］。input42 は左手の x を反転してあるので戻す。"""
    xy = input42.reshape(-1, 21, 2).copy()
    xy[~is_right, :, 0] *= -1.0
    return np.dstack([xy * depth[:, :, None], depth])


def _hand(label, p, v):
    return {"handedness": label, "positions": [q.tolist() if a else None for q, a in zip(p, v)], "valid": v.tolist()}


def replay(frames: list[dict], hands_of: dict, labels, P, V, intr: dict, size, thickness: float = 0.0):
    """フレームの列を計数器に通す。戻り値：(イベント（startFrame 付き）, フレームごとの {容器: 蓋が覆っているか})。"""
    counter, events, lids = ContaminationCounter(), [], []
    open_: dict[str, dict] = {}

    def close(ended):
        for e in ended:
            events.append({**open_.pop(e["containerId"]), **e})

    for f, r in enumerate(frames):
        k = hands_of.get(f, [])
        hands = [_hand(labels[i], P[i], V[i]) for i in k]
        cs = [{**c, "lidClosed": lid_closed(c["lid"], hands, c, intr, *size)} for c in r["containers"]]
        if thickness:       # 同じ手の、奥にずらした写しを足す（計数器は同じラベルの手を両方使う）
            for i in k:
                far = P[i] * (1.0 + thickness / np.maximum(np.linalg.norm(P[i], axis=1), 1.0))[:, None]
                hands.append(_hand(labels[i], far, V[i]))
        out = counter.update(r["timestampMs"], hands, cs)
        close(out["ended"])
        for s in out["started"]:
            open_[s["containerId"]] = {"startFrame": f}
        lids.append({c: x["lidClosed"] for c, x in out["containers"].items()})
    close(counter.finish())
    return sorted(events, key=lambda e: e["startMs"]), lids


def entry(event, frames, hands_of, track, P, V, lids) -> dict:
    """侵入の始まり方。kind：lidOpened（蓋が外れて始まった）/ fromCamera（カメラ寄りから奥へ）/ other / unknown（動きが分からない）。"""
    f = event["startFrame"]
    c = next(x for x in frames[f]["containers"] if x["id"] == event["containerId"])
    if f == 0 or lids[f - 1][c["id"]]:
        return {"kind": "lidOpened"}
    best = None
    for i in hands_of.get(f, []):
        d = P[i][:, [0, 2]] - [c["Xc"], c["Zc"]]
        ins = V[i] & (np.hypot(d[:, 0], d[:, 1]) <= RADIUS_MM) & (P[i][:, 1] <= c["Yc"])
        if ins.any() and (best is None or ins.sum() > best[1].sum()):
            best = (i, ins, d)
    if best is None:
        return {"kind": "unknown"}
    i, ins, d = best
    g, prev = f - 1, None
    while g >= 0 and frames[f]["timestampMs"] - frames[g]["timestampMs"] <= LOOK_BACK_MS:
        prev = next((j for j in hands_of.get(g, []) if track[j] == track[i]), prev)
        g -= 1
    both = V[i] & V[prev] if prev is not None else np.zeros(21, bool)
    if both.sum() < 4:
        return {"kind": "unknown"}
    move = np.median(P[i][both] - P[prev][both], 0)
    rel_z = float(np.median(d[ins, 1]))
    camera = rel_z < 0 and move[2] >= MIN_MOVE_MM and move[2] > abs(move[0])
    return {"kind": "fromCamera" if camera else "other", "landmarks": np.flatnonzero(ins).tolist(),
            "moveMm": move.round(1).tolist(), "relativeZMm": round(rel_z, 1)}


def compare_thick(base: list[dict], thick: list[dict]) -> dict:
    """厚みを仮定したときに新しく現れた侵入の数と、もとの侵入より早く始まったものの差［ms］。"""
    over = lambda a, b: a["containerId"] == b["containerId"] and a["startMs"] <= b["endMs"] and b["startMs"] <= a["endMs"]
    new = [t for t in thick if not any(over(t, b) for b in base)]
    lead = [b["startMs"] - min(t["startMs"] for t in thick if over(t, b)) for b in base if any(over(t, b) for t in thick)]
    lead = [x for x in lead if x > 0]
    return {"new": len(new), "newAtMs": [t["startMs"] for t in new], "earlier": len(lead), "earlierMedianMs": round(float(np.median(lead)), 1) if lead else 0.0}


def session(folder: Path) -> dict:
    z = np.load(folder / "hands.npz")
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    frames = [json.loads(line) for line in open(folder / "containers.jsonl", encoding="utf-8")]
    w = json.loads((ROOT / "calib" / "webcam_intrinsics.json").read_text(encoding="utf-8")); K = w["K"]
    intr = {"fx": K[0][0], "fy": K[1][1], "cx": K[0][2], "cy": K[1][2], "dist": w["dist"]}
    P = hand_positions(z["input"], z["isRight"], z["depthMm"])
    V = z["valid"] & ~z["labelSuspect"][:, None]
    labels = ["Right" if r else "Left" for r in z["isRight"]]
    hands_of: dict[int, list[int]] = {}
    for i, f in enumerate(z["frame"]):
        hands_of.setdefault(int(f), []).append(i)
    a = (frames, hands_of, labels, P, V, intr, (640, 480))
    ev, lids = replay(*a)
    for e in ev:
        e.update(entry(e, frames, hands_of, z["track"], P, V, lids))
    kinds = {k: sum(e["kind"] == k for e in ev) for k in ("fromCamera", "other", "lidOpened", "unknown")}
    out = {"session": s["session"], "subjectId": s["subjectId"], "provisional": s["provisional"], "events": len(ev), "kinds": kinds,
           "endReasons": {k: sum(e["endReason"] == k for e in ev) for k in ("exit", "lid", "lost", "end")},
           "thickness": {f"{t:.0f}": compare_thick(ev, replay(*a, thickness=t)[0]) for t in THICKNESS_MM}, "list": ev}
    (folder / "events.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    R = [session(f) for f in ap.parse_args().folders]
    for r in R:
        k = r["kinds"]
        print(f"{r['session']}{'（仮の較正）' if r['provisional'] else ''}：侵入 {r['events']} 件。カメラ寄りから奥へ {k['fromCamera']}、"
              f"ほかの向き {k['other']}、蓋が外れて始まった {k['lidOpened']}、向きが分からない {k['unknown']}")
        for t, x in r["thickness"].items():
            print(f"  手の厚み {t} mm を仮定：新しく現れる侵入 {x['new']} 件、早く始まる侵入 {x['earlier']} 件（中央値 {x['earlierMedianMs']:.0f} ms）")
    if len(R) > 1:
        print(f"合計：侵入 {sum(r['events'] for r in R)} 件、うちカメラ寄りから奥へ {sum(r['kinds']['fromCamera'] for r in R)} 件")
    return 0


if __name__ == "__main__":
    sys.exit(main())

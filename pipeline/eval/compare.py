"""深度の推定のしかたを、同じ手・同じ分割で並べて学習・評価する。

    python pipeline/eval/compare.py <hands.npz のあるフォルダ>... [--subjects data/subjects.json]

比べるもの（どれも 21 点の深度を出し、点の種類・姿勢・距離帯ごとに誤差を測る）：
  B1, B2₀, B2, B2′, B3    幾何的なベースライン。手首の深度 → worldLandmarks の形で 21 点（spec 第 6.1 節）
  wrist, wrist+world      手首の深度を学習し、21 点は同じく形から
  points21, points21+world  21 点の深度を直接学習
  D405 の手首             手首に D405 の読みをそのまま使い、21 点は形から（手首が完全に正しい場合の、形による誤差）

- 正解は D405 の直接の読みだけ。**主の評価は、自分の手に隠れていない点（visibility.py）だけで測る**
- 補足として、読めた点すべて（隠れた点では、その画素に見えている手前の皮膚）でも測る。関節の位置を出す方法は、定義の
  違いだけで損をするので、主の評価には使わない
- 21 点の版は、読めた点すべてで学習する（出力の定義が「その画素に見えている、その手の皮膚」。spec 第 4 節）
- 形を使う方法には、学習側のデータで直した補正（手首の直線の補正と、点ごとの定数）を与える。補正なしも併記する
- 学習側・評価側の分け方は train/data.py の folds（被験者 1 人抜き）
- subjects.json は {"s01": {"handLengthMm": 176, "sex": "female"}, ...}。無い項目が要る方法（B2′・B3）は省く

出力：data/derived/eval/<名前>/results.json と report.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "pipeline")]
from core.geometry import POPULATION_HAND_LENGTH_MM, SEX_HAND_LENGTH_MM                                              # noqa: E402
from eval.baselines import apply_line, fit_line, point_offsets, points_from_wrist, wrist_geometric                   # noqa: E402
from train.data import Hands, folds, load                                                                            # noqa: E402

GROUPS = {"手首": (0,), "親指": (1, 2, 3, 4), "付け根": (5, 9, 13, 17), "第2関節": (6, 10, 14, 18),
          "第1関節": (7, 11, 15, 19), "指先": (8, 12, 16, 20)}
POSES = ("ALL", "OPEN", "FIST")
BANDS = ((300, 350), (350, 400), (400, 450), (450, 500))
REQUIREMENT_MM = 9.0
MIN_POINTS = 30             # これより少ない集計は出さない
VARIANT_NAMES = ("wrist", "points21", "wrist+world", "points21+world")

_H: Hands | None = None
_F: list = []


def _init(folders, allow):
    global _H, _F
    import torch
    torch.set_num_threads(1)
    _H = load(folders, allow); _F = list(folds(_H))


def train_mask(h: Hands, variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(学習に使える手, 正解 (N, 出力), 正解があるか (N, 出力))。"""
    use = h.d["trainMotion"].copy()
    if variant.endswith("+world"):          # ラベルが誤った手は、worldLandmarks の形も反対の手のもの
        use &= ~h.d["labelChanged"] & (h.d["world"] != 0).any(1)
    if variant.startswith("wrist"):
        return use, h.d["depthMm"][:, :1], h.seen[:, :1]
    return use, h.d["depthMm"], h.d["valid"]


def _job(a):
    from train.model import VARIANTS, features, fit, predict
    fold, variant, seed, epochs = a
    _, tr, te = _F[fold]
    use, y, m = train_mask(_H, variant)
    X = features(_H.d, VARIANTS[variant][0])
    q = use & tr
    return fold, variant, seed, predict([fit(X[q], y[q], m[q], seed, epochs)], X[te])


def fold_predictions(h: Hands, tr, te, learned: dict[str, np.ndarray], info: dict) -> tuple[dict, dict]:
    """1 つの分割の、方法ごとの 21 点の深度（te の手）。戻り値：(予測, 補正の係数)。"""
    d = h.d
    fitset = tr & d["trainMotion"] & h.seen[:, 0] & (d["zPnp"] > 0)      # 学習と同じ条件の手で補正を決める
    hands = tr & d["trainMotion"] & (d["zPnp"] > 0)
    truth = d["depthMm"]
    pred, coef = {}, {}

    def lengths(key):
        ids = set(h.subject[tr | te].tolist())
        return np.array([key(info[s]) for s in h.subject]) if ids <= set(info) and all(key(info[i]) for i in ids) else None

    geo = {"B2₀": wrist_geometric(d["zPnp"], d["handLengthMp"], None),
           "B2": wrist_geometric(d["zPnp"], d["handLengthMp"], POPULATION_HAND_LENGTH_MM)}
    sex = lengths(lambda x: SEX_HAND_LENGTH_MM.get(x.get("sex"))); own = lengths(lambda x: x.get("handLengthMm"))
    if sex is not None:
        geo["B2′"] = wrist_geometric(d["zPnp"], d["handLengthMp"], sex)
    if own is not None:
        geo["B3"] = wrist_geometric(d["zPnp"], d["handLengthMp"], own)

    def add(name, wrist, off_from):         # 形で 21 点に広げ、点ごとの定数を足す
        p = points_from_wrist(wrist, d["shapeZ"])
        pred[name + "（補正なし）"] = p[te]
        c = point_offsets(off_from if off_from is not None else p, truth, h.seen & hands[:, None]); c[0] = 0.0
        pred[name] = np.where(p > 0, p + c, 0.0)[te]
        return c

    base = np.where(d["zPnp"] > 0, truth[:, 0], 0.0)
    ref = points_from_wrist(np.where(h.seen[:, 0], base, 0.0), d["shapeZ"])
    c = point_offsets(ref, truth, h.seen & hands[:, None] & h.seen[:, :1]); c[0] = 0.0
    pred["D405 の手首（補正なし）"] = ref[te]; pred["D405 の手首"] = np.where(ref > 0, ref + c, 0.0)[te]
    coef["D405 の手首"] = {"offsets": c.round(1).tolist()}

    add("B1", np.full(len(truth), truth[fitset, 0].mean()), None)
    for k, w in geo.items():
        line = fit_line(w[fitset], truth[fitset, 0])
        raw = points_from_wrist(w, d["shapeZ"])
        off = add(k, np.where(w > 0, apply_line(w, line), 0.0), None)
        pred[k + "（補正なし）"] = raw[te]
        coef[k] = {"b400": round(line[0], 2), "a": round(line[1], 4), "offsets": off.round(1).tolist()}
    for k, y in learned.items():
        if y.shape[1] == 21:
            pred[k] = y
        else:
            p = points_from_wrist(y[:, 0], d["shapeZ"][te])
            pred[k] = np.where(p > 0, p + c, 0.0)
    return pred, coef


def summarize(pred: np.ndarray, truth, seen, rays, pose, subject) -> dict:
    """3 次元位置の誤差 |ΔZ|·√(xn²+yn²+1) の RMS。被験者ごとに求めてから平均する（手の数の多い人に引かれない）。"""
    e = np.abs(pred - truth) * rays
    out = {}
    for g, ks in GROUPS.items():
        ks = list(ks)
        for p in POSES:
            r = [_rms(e[q][:, ks][seen[q][:, ks]]) for s in np.unique(subject) if (q := (subject == s) & ((pose == p) | (p == "ALL"))).any()]
            r = [x for x in r if x]
            if r:
                out[f"{g}/{p}"] = {"rms": round(float(np.mean([x[0] for x in r])), 1), "median": round(float(np.mean([x[1] for x in r])), 1),
                                   "n": int(sum(x[2] for x in r)), "bySubjectRms": [round(x[0], 1) for x in r]}
    for lo, hi in BANDS:
        q = (truth[:, 0] >= lo) & (truth[:, 0] < hi) & seen[:, 0]
        if q.sum() >= MIN_POINTS:
            x = _rms(e[q, 0]); out[f"手首/{lo}-{hi}"] = {"rms": round(x[0], 1), "median": round(x[1], 1), "n": x[2]}
    return out


def _rms(v):
    return (float(np.sqrt(np.mean(v ** 2))), float(np.median(v)), len(v)) if len(v) >= MIN_POINTS else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--subjects", type=Path, default=ROOT / "data" / "subjects.json")
    ap.add_argument("--name", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--allow-provisional", action="store_true", help="仮の外部パラメータのデータも通す（道具の確認用）")
    a = ap.parse_args()
    t0 = time.perf_counter()
    h = load(a.folders, a.allow_provisional)
    F = list(folds(h)); real = len(set(h.subject.tolist())) >= 2
    info = json.loads(a.subjects.read_text(encoding="utf-8")) if a.subjects.exists() else {}

    jobs = [(f, v, s, a.epochs) for f in range(len(F)) for v in VARIANT_NAMES for s in range(a.seeds)]
    got: dict = {}
    with Pool(min(a.jobs, len(jobs)), _init, (a.folders, a.allow_provisional)) as pool:
        for f, v, _, y in pool.imap_unordered(_job, jobs):
            got[f, v] = got.get((f, v), 0) + y / a.seeds

    rows: dict[str, list] = {}; meta = {k: [] for k in ("truth", "seen", "rays", "pose", "subject")}; coefs = {}
    usable = h.d["evalMotion"] & (h.d["zPnp"] > 0)          # どの方法でも予測がある手だけで比べる
    for f, (name, tr, te) in enumerate(F):
        pred, coefs[name] = fold_predictions(h, tr, te, {v: got[f, v] for v in VARIANT_NAMES}, info)
        q = usable[te]
        for k, p in pred.items():
            rows.setdefault(k, []).append(p[q])
        for k, x in (("truth", h.d["depthMm"]), ("seen", h.seen), ("rays", h.rays), ("pose", h.d["gesture"])):
            meta[k].append(x[te][q])
        meta["subject"].append(np.full(int(q.sum()), name))
    M = {k: np.concatenate(v) for k, v in meta.items()}
    P = {k: np.concatenate(v) for k, v in rows.items() if len(v) == len(F)}
    wrist_ok = M["seen"][:, :1]                              # 「D405 の手首」は手首が見えていないと作れない
    res = {k: summarize(p, M["truth"], M["seen"] & (wrist_ok if k.startswith("D405") else True), M["rays"], M["pose"], M["subject"]) for k, p in P.items()}

    A = np.concatenate([h.d["valid"][te][usable[te]] for _, _, te in F])
    res_all = {k: summarize(p, M["truth"], A & (wrist_ok if k.startswith("D405") else True), M["rays"], M["pose"], M["subject"]) for k, p in P.items()}

    shown = [k for k in ("D405 の手首", "B1", "B2₀", "B2", "B2′", "B3", *VARIANT_NAMES) if k in res]
    d = h.d
    lines = [f"# 方法の比較：{a.name}", ""]
    if h.provisional:
        lines += ["**⚠ 仮の外部パラメータのデータ。道具の確認用で、結果を主張に使わない。**", ""]
    lines += [f"分割：{'被験者 1 人抜き' if real else '**1 人の収録を時間で区切ったもの（道具の確認用。未知の使用者での性能ではない）**'}、{len(F)} 通り。"
              f"評価の条件（10 cm/s 以下、ラベルが確か）を満たす手 {int(usable.sum())}。3 次元位置の誤差の RMS［mm］（括弧内は中央値）。見えている点だけ。", ""]
    for p in POSES:
        lines += [f"## {({'ALL': 'すべての姿勢', 'OPEN': 'パー', 'FIST': 'グー'})[p]}", "", "| 方法 | " + " | ".join(GROUPS) + " |", "|---" * (len(GROUPS) + 1) + "|"]
        for k in shown:
            c = [res[k].get(f"{g}/{p}") for g in GROUPS]
            lines.append(f"| {k} | " + " | ".join(f"{x['rms']}（{x['median']}）" if x else "—" for x in c) + " |")
        c = [res[shown[-1]].get(f"{g}/{p}") for g in GROUPS]
        lines += ["| 点の数 | " + " | ".join(str(x["n"]) if x else f"{MIN_POINTS} 未満" for x in c) + " |", ""]
    bands = [f"手首/{lo}-{hi}" for lo, hi in BANDS]
    lines += ["## 手首の深度帯ごと", "", "| 方法 | " + " | ".join(b[3:] + " mm" for b in bands) + " |", "|---" * (len(bands) + 1) + "|"]
    lines += [f"| {k} | " + " | ".join(f"{res[k][b]['rms']}" if b in res[k] else "—" for b in bands) + " |" for k in shown if not k.startswith("D405")]
    lines += ["", "## 補足：読めた点すべて（隠れた点では、手前に見えている皮膚との差）", "",
              "形から 21 点を作る方法は関節の位置を出すので、隠れた点では定義の違いだけで誤差が出る。方法の優劣には使わない。", "",
              "| 方法 | " + " | ".join(f"{g}（グー）" for g in GROUPS) + " |", "|---" * (len(GROUPS) + 1) + "|"]
    lines += [f"| {k} | " + " | ".join(f"{x['rms']}" if (x := res_all[k].get(f"{g}/FIST")) else "—" for g in GROUPS) + " |" for k in shown]
    c = [res_all[shown[-1]].get(f"{g}/FIST") for g in GROUPS]
    lines += ["| 点の数 | " + " | ".join(str(x["n"]) if x else f"{MIN_POINTS} 未満" for x in c) + " |"]
    over = [f"{g}・{p} {res['D405 の手首'][f'{g}/{p}']['rms']} mm" for g in ("指先", "付け根", "第2関節") for p in ("OPEN", "FIST")
            if res["D405 の手首"].get(f"{g}/{p}", {"rms": 0})["rms"] > REQUIREMENT_MM]
    lines += ["", "## 方式を決める基準", "",
              f"「D405 の手首」（手首が完全に正しく、残りを MediaPipe の形から求めた場合）が {REQUIREMENT_MM:.0f} mm を超えるもの："
              + ("、".join(over) if over else "なし") + "。超えていれば 21 点を直接出す方式を主にする（2026-12-25、指示元）。", ""]
    out = ROOT / "data" / "derived" / "eval" / a.name; out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    (out / "results.json").write_text(json.dumps({
        "folders": [str(x) for x in a.folders], "provisional": h.provisional, "leaveOneSubjectOut": real, "seeds": a.seeds, "epochs": a.epochs,
        "handsTotal": len(h.subject), "handsTrain": {v: int((train_mask(h, v)[0] & train_mask(h, v)[2].any(1)).sum()) for v in VARIANT_NAMES},
        "handsEval": int(usable.sum()), "noShape_pct": round(100 * float((d["zPnp"] <= 0).mean()), 2),
        "results": res, "resultsAllSkin": res_all, "coefficients": coefs}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines)); print(f"保存：{out}（{time.perf_counter() - t0:.0f} 秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

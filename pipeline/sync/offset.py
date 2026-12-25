"""A6：ブラウザの HandFrame と D405 の間の定常オフセットを、手のひら中心の動きの相互相関で求める。

    python pipeline/sync/offset.py <D405 の接頭辞> <ブラウザのセッションのフォルダ>
    python pipeline/sync/offset.py data/raw/pilot/pilot_20261225_114112 data/raw/pilot/pilot_20261225_114519_web

手続き（pipeline/CLAUDE.md「A6」）：
- ブラウザ側：handframes.jsonl の手のひら中心（spec 第 6.5 節、core.geometry.palm_center_2d）の正規化 y。
  時間軸は timestampMs（フレームの時刻、mediaTime 由来。撮像時刻から一定だけずれている）
- D405 側：カラーに MediaPipe をかけた手のひら中心の正規化 y（sync/d405_hands.py）。時間軸は depth_ts_ms
- どちらも左右判定のラベルが "Right" の手を追う。同じラベルが 2 本なら直前の位置に近いほう
- 共通の時間格子（200 Hz）で、ラグ L ごとに「ブラウザの y(t)」と「D405 の y(t + L)」の相関を求め、
  最大のところを放物線で内挿する

**符号：補正後のブラウザの時刻 = timestampMs + L。** ブラウザの時刻 t に撮った手は、D405 の時刻 t + L に
撮った手と同じ位置にある。

主な推定は冒頭の手振りの区間（meta.json の wave）で行う。あわせて、工程の区間を 15 秒ごとの窓に分けて
同じ推定をし、オフセットが収録の間ずっと一定か（定常か）を確かめる。

出力：data/derived/a6/<ブラウザのセッション名>/ に a6.json（結果）、a6.png（図）、d405_palm.npz
（D405 側の系列。MediaPipe に 2〜3 分かかるので、2 回目からはこれを使う。--recompute で作り直す）。

あわせて、ブラウザの meta.json に a6 キー（lagMs など）を書き足す。データだけを受け取った人が、timestampMs が補正前の
値であることと、補正の量を知るため（spec 第 3 節）。**handframes.jsonl と state.jsonl の timestampMs は変えない。**
相関が低い（MIN_R 未満）ときは書かない。--no-meta で書き足さない。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "pipeline" / "record"))
from core.geometry import palm_center_2d  # noqa: E402

GRID_HZ = 200.0
MAX_GAP_MS = 100.0          # これより離れた 2 つの標本の間は補間しない（検出が抜けた区間）
HIGHPASS_S = 2.0            # この幅の移動平均を引いて、ゆっくりした位置の変化を除く
MAX_LAG_MS = 400.0          # 探すラグの範囲（±）。手振りの周期（0.5〜1 秒）の半分程度
LAG_STEP_MS = 2.0
MIN_OVERLAP = 0.5           # 窓の中で両方の値がそろう割合がこれ未満のラグは使わない
MIN_R = 0.9                 # 手振りの区間の相関がこれ未満なら、推定を信用しない（meta.json に書かない）


# ------------------------------------------------------------------ 系列

@dataclass
class Series:
    t_ms: np.ndarray
    y: np.ndarray
    x: np.ndarray


def browser_series(web_dir: Path, hand: str = "Right") -> Series:
    """handframes.jsonl から、各フレームで追う手（hand のラベル）の手のひら中心。"""
    by_ts: dict[float, list[dict]] = {}
    with open(web_dir / "handframes.jsonl", encoding="utf-8") as f:
        for line in f:
            hf = json.loads(line)
            if hf["handedness"] == hand:
                by_ts.setdefault(hf["timestampMs"], []).append(hf)
    t, xs, ys = [], [], []
    prev = None
    for ts in sorted(by_ts):
        cands = [palm_center_2d(hf) for hf in by_ts[ts]]
        if prev is not None and len(cands) > 1:
            c = min(cands, key=lambda p: (p[0] - prev[0]) ** 2 + (p[1] - prev[1]) ** 2)
        else:
            c = cands[0]
        prev = c
        t.append(ts); xs.append(c[0]); ys.append(c[1])
    return Series(np.array(t), np.array(ys), np.array(xs))


def d405_series(prefix: str, t_from: float, t_to: float, cache: Path, recompute: bool, hand: str = "Right") -> Series:
    """D405 のカラーの手のひら中心（t_from〜t_to の depth_ts_ms のフレーム）。結果を cache に残す。"""
    if cache.exists() and not recompute:
        z = np.load(cache)
        if float(z["t_from"]) <= t_from and float(z["t_to"]) >= t_to:
            m = z["detected"]
            print(f"D405 側の系列：{cache} を使う（{m.sum()} / {len(m)} フレームで検出）")
            return Series(z["t_ms"][m], z["y"][m], z["x"][m])
    import session_io as sio
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from d405_hands import palm_series
    s = sio.open_session(prefix)
    rows = np.flatnonzero((s.frames.blob_index >= 0) & (s.frames.depth_ts_ms >= t_from) & (s.frames.depth_ts_ms <= t_to))
    blobs = np.sort(s.frames.blob_index[rows])
    print(f"D405 のカラーに MediaPipe をかけています：{len(blobs)} フレーム", flush=True)
    ps = palm_series(s, blobs, hand=hand)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, t_ms=ps.depth_ts_ms, y=ps.palm_y, x=ps.palm_x, detected=ps.detected, t_from=t_from, t_to=t_to)
    m = ps.detected
    return Series(ps.depth_ts_ms[m], ps.palm_y[m], ps.palm_x[m])


# ------------------------------------------------------------------ 推定

def sample(t_src: np.ndarray, v_src: np.ndarray, t: np.ndarray, max_gap_ms: float = MAX_GAP_MS):
    """t における値（線形補間）と、補間してよいか（両隣の標本が max_gap_ms 以内）。"""
    i = np.searchsorted(t_src, t)
    ok = (i > 0) & (i < len(t_src))
    i = np.clip(i, 1, len(t_src) - 1)
    ok &= (t_src[i] - t_src[i - 1]) <= max_gap_ms
    return np.interp(t, t_src, v_src), ok


def highpass(t_src: np.ndarray, v: np.ndarray, width_s: float = HIGHPASS_S) -> np.ndarray:
    """時間幅 width_s の移動平均（標本の時刻で数える）を引く。"""
    if width_s <= 0:
        return v - v.mean()
    c = np.concatenate([[0.0], np.cumsum(v)])
    lo = np.searchsorted(t_src, t_src - width_s * 500.0)
    hi = np.searchsorted(t_src, t_src + width_s * 500.0, side="right")
    return v - (c[hi] - c[lo]) / (hi - lo)


@dataclass
class LagResult:
    lag_ms: float | None        # 補正後のブラウザの時刻 = timestampMs + lag_ms
    r_peak: float | None        # 最大の相関
    r_second: float | None      # 最大から 1 周期ぶん離れたところでの、次に大きい極大（区別のつきやすさ）
    n_grid: int                 # 使った格子点の数（ラグ 0 で両方そろう点）
    lags_ms: list[float]
    r: list[float]


def estimate_lag(b: Series, d: Series, t0: float, t1: float, coord: str = "y",
                 max_lag_ms: float = MAX_LAG_MS, step_ms: float = LAG_STEP_MS,
                 highpass_s: float = HIGHPASS_S) -> LagResult:
    """区間 [t0, t1]（ブラウザの時刻）で、ブラウザの v(t) と D405 の v(t + L) の相関が最大になる L。"""
    vb = getattr(b, coord); vd = getattr(d, coord)
    vb = highpass(b.t_ms, vb, highpass_s); vd = highpass(d.t_ms, vd, highpass_s)
    grid = np.arange(t0, t1, 1000.0 / GRID_HZ)
    yb, okb = sample(b.t_ms, vb, grid)
    lags = np.arange(-max_lag_ms, max_lag_ms + step_ms / 2, step_ms)
    r = np.full(len(lags), np.nan)
    n0 = 0
    for k, L in enumerate(lags):
        yd, okd = sample(d.t_ms, vd, grid + L)
        m = okb & okd
        if abs(L) < step_ms / 2:
            n0 = int(m.sum())
        if m.sum() < MIN_OVERLAP * len(grid) or m.sum() < 20:
            continue
        a, c = yb[m], yd[m]
        a = a - a.mean(); c = c - c.mean()
        den = np.sqrt((a * a).sum() * (c * c).sum())
        r[k] = (a * c).sum() / den if den > 0 else np.nan
    if not np.isfinite(r).any():
        return LagResult(None, None, None, n0, lags.tolist(), r.tolist())
    k = int(np.nanargmax(r))
    lag = float(lags[k])
    if 0 < k < len(lags) - 1 and np.isfinite(r[k - 1]) and np.isfinite(r[k + 1]):
        y0, y1, y2 = r[k - 1], r[k], r[k + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            lag += 0.5 * (y0 - y2) / den * step_ms
    # 最大の極大の次に大きい極大（ほかの周期の山）
    peaks = [j for j in range(1, len(r) - 1) if np.isfinite(r[j]) and r[j] >= np.nan_to_num(r[j - 1], nan=-9)
             and r[j] >= np.nan_to_num(r[j + 1], nan=-9) and j != k and abs(lags[j] - lags[k]) > 60]
    second = float(max(r[j] for j in peaks)) if peaks else None
    return LagResult(lag, float(r[k]), second, n0, lags.tolist(), [None if not np.isfinite(v) else float(v) for v in r])


# ------------------------------------------------------------------ meta.json への書き足し

def write_a6_to_meta(web_dir: Path, e: LagResult, d405: str) -> bool:
    """meta.json に a6 キーを足す（あれば置き換える）。ほかのキーは変えない。

    別のファイルに書き切ってから差し替えるので、途中で落ちても元の meta.json が壊れない。
    推定を信用できない（求まらない、相関が MIN_R 未満）ときは書かず False を返す。
    """
    if e.lag_ms is None or e.r_peak is None or e.r_peak < MIN_R:
        return False
    path = web_dir / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    before = {k: v for k, v in meta.items() if k != "a6"}
    meta["a6"] = {
        "lagMs": round(e.lag_ms, 3),
        "sign": "撮像時刻（D405 の depth_ts_ms の時計）= timestampMs + lagMs。timestampMs は補正していない",
        "rPeak": round(e.r_peak, 4),
        "d405": Path(d405).name,
        "tool": "pipeline/sync/offset.py",
        "estimatedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    tmp = path.with_name("meta.json.tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    back = json.loads(tmp.read_text(encoding="utf-8"))
    if {k: v for k, v in back.items() if k != "a6"} != before:
        tmp.unlink()
        raise RuntimeError("meta.json の書き直しで a6 以外の値が変わった。元のまま残した")
    os.replace(tmp, path)
    return True


# ------------------------------------------------------------------ 実行

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("d405", help="D405 の接頭辞（…_frames.csv などの前まで）")
    ap.add_argument("web", type=Path, help="ブラウザのセッションのフォルダ（…_web）")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "derived" / "a6")
    ap.add_argument("--window-s", type=float, default=15.0, help="工程の区間を分ける窓の長さ［秒］")
    ap.add_argument("--recompute", action="store_true", help="D405 側の系列を作り直す")
    ap.add_argument("--no-meta", action="store_true", help="ブラウザの meta.json に a6 キーを書き足さない")
    a = ap.parse_args()

    meta = json.loads((a.web / "meta.json").read_text(encoding="utf-8"))
    out = a.out / a.web.name
    out.mkdir(parents=True, exist_ok=True)
    b = browser_series(a.web)
    print(f"ブラウザ側：右手 {len(b.t_ms)} フレーム（{(b.t_ms[-1] - b.t_ms[0]) / 1000:.1f} 秒）")
    d = d405_series(a.d405, b.t_ms[0] - 2000, b.t_ms[-1] + 2000, out / "d405_palm.npz", a.recompute)
    print(f"D405 側：右手 {len(d.t_ms)} フレーム")

    w0, w1 = meta["wave"]["startMs"], meta["wave"]["endMs"]
    res = {"d405": str(a.d405), "web": str(a.web), "sign": "補正後のブラウザの時刻 = timestampMs + lag_ms",
           "wave": {"startMs": w0, "endMs": w1}}
    wave_y = estimate_lag(b, d, w0, w1, "y")
    wave_x = estimate_lag(b, d, w0, w1, "x")
    mid = (w0 + w1) / 2
    halves = [estimate_lag(b, d, w0, mid, "y"), estimate_lag(b, d, mid, w1, "y")]
    raw = estimate_lag(b, d, w0, w1, "y", highpass_s=0)
    res["wave"].update({
        "y": {k: v for k, v in asdict(wave_y).items() if k not in ("lags_ms", "r")},
        "x": {k: v for k, v in asdict(wave_x).items() if k not in ("lags_ms", "r")},
        "y_halves": [{k: v for k, v in asdict(h).items() if k not in ("lags_ms", "r")} for h in halves],
        "y_no_highpass": {k: v for k, v in asdict(raw).items() if k not in ("lags_ms", "r")},
    })
    print(f"\n手振りの区間（{(w1 - w0) / 1000:.1f} 秒）")
    print(f"  y：ラグ {wave_y.lag_ms:+.1f} ms、相関 {wave_y.r_peak:.3f}（ほかの山 {wave_y.r_second}）、格子点 {wave_y.n_grid}")
    print(f"  x：ラグ {wave_x.lag_ms:+.1f} ms、相関 {wave_x.r_peak:.3f}" if wave_x.lag_ms is not None else "  x：推定できず")
    print("  前半 / 後半（y）：" + " / ".join(f"{h.lag_ms:+.1f} ms（r {h.r_peak:.3f}）" if h.lag_ms is not None else "—" for h in halves))
    print(f"  移動平均を引かない（y）：{raw.lag_ms:+.1f} ms（r {raw.r_peak:.3f}）")

    # 工程の区間を窓に分ける（定常か）
    wins = []
    t = w1
    while t + a.window_s * 1000 <= b.t_ms[-1]:
        for coord in ("y", "x"):
            e = estimate_lag(b, d, t, t + a.window_s * 1000, coord)
            wins.append({"startMs": t, "coord": coord, **{k: v for k, v in asdict(e).items() if k not in ("lags_ms", "r")}})
        t += a.window_s * 1000
    res["windows"] = wins
    print(f"\n工程の区間（{a.window_s:.0f} 秒ごと、相関 0.7 以上の窓だけ表示）")
    for w in wins:
        if w["lag_ms"] is not None and w["r_peak"] >= 0.7:
            print(f"  {(w['startMs'] - w0) / 1000:6.1f} 秒〜 {w['coord']}：ラグ {w['lag_ms']:+.1f} ms、相関 {w['r_peak']:.3f}")
    (out / "a6.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    plot(b, d, wave_y, w0, w1, wins, out / "a6.png")
    print(f"\n保存：{out / 'a6.json'}、{out / 'a6.png'}")
    if a.no_meta:
        return 0
    if not write_a6_to_meta(a.web, wave_y, a.d405):
        print(f"⚠ 手振りの区間の相関が {MIN_R} に届かないので、meta.json には書かない。この収録の時刻は揃えられない")
        return 1
    print(f"meta.json に a6.lagMs = {wave_y.lag_ms:+.1f} ms を書き足した")
    return 0


def plot(b: Series, d: Series, e: LagResult, w0: float, w1: float, wins: list, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
    fig, ax = plt.subplots(3, 1, figsize=(11, 10))
    m = (b.t_ms >= w0 - 1000) & (b.t_ms <= w1 + 1000)
    md = (d.t_ms >= w0 - 1000) & (d.t_ms <= w1 + 1000)
    z = lambda v: (v - v.mean()) / (v.std() or 1)
    lag = e.lag_ms or 0.0
    ax[0].plot((b.t_ms[m] - w0) / 1000, z(b.y[m]), ".-", ms=3, lw=0.8, label="ブラウザ（timestampMs のまま）")
    ax[0].plot((b.t_ms[m] + lag - w0) / 1000, z(b.y[m]), ".-", ms=3, lw=0.8, label=f"ブラウザ（{lag:+.1f} ms 補正）")
    ax[0].plot((d.t_ms[md] - w0) / 1000, z(d.y[md]), ".-", ms=3, lw=0.8, label="D405（depth_ts_ms）")
    ax[0].axvspan(0, (w1 - w0) / 1000, color="0.92")
    ax[0].set_xlabel("手振りの開始からの秒"); ax[0].set_ylabel("手のひら中心の y（標準化）"); ax[0].legend(fontsize=8)
    ax[0].set_title("手振りの区間")
    lags = np.array(e.lags_ms); r = np.array([np.nan if v is None else v for v in e.r])
    ax[1].plot(lags, r); ax[1].axvline(lag, color="r", lw=0.8)
    ax[1].set_xlabel("ラグ L［ms］（ブラウザの t ↔ D405 の t + L）"); ax[1].set_ylabel("相関"); ax[1].set_title(f"相互相関（最大 {e.r_peak:.3f} @ {lag:+.1f} ms）")
    for coord, mk in (("y", "o"), ("x", "s")):
        ws = [w for w in wins if w["coord"] == coord and w["lag_ms"] is not None]
        ax[2].scatter([(w["startMs"] - w0) / 1000 for w in ws], [w["lag_ms"] for w in ws],
                      c=[w["r_peak"] for w in ws], cmap="viridis", vmin=0, vmax=1, marker=mk, label=coord)
    ax[2].axhline(lag, color="r", lw=0.8, label="手振りの推定")
    ax[2].set_xlabel("手振りの開始からの秒（窓の始まり）"); ax[2].set_ylabel("ラグ［ms］"); ax[2].legend(fontsize=8)
    ax[2].set_title("工程の区間の窓ごとの推定（色は相関）")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())

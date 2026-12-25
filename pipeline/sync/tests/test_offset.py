"""sync/offset.py の推定が、既知のずれを取り戻すことを確かめる（合成データ、numpy だけ）。

リポジトリの根で：python pipeline/sync/tests/test_offset.py

本物に寄せた合成：手振り（1.2 Hz 前後で揺らぐ上下運動 + ゆっくりした位置の変化）を、
- D405：30 fps、時刻は正確（depth_ts_ms）、ときどき検出が抜ける
- ブラウザ：30 fps で撮り、時刻は「撮像時刻 + 真のずれ − L」に 16 ms 刻みの量子化と揺れ、ほかのカメラなので
  y の縮尺と原点が違い、雑音も違う
で標本化し、L を取り戻せるかを見る。
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offset import LagResult, Series, estimate_lag, write_a6_to_meta  # noqa: E402

failed = 0


def check(name, ok, detail=""):
    global failed
    failed += 0 if ok else 1
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}  {detail}")


def motion(t_s, rng):
    f = 1.2 + 0.15 * np.sin(2 * np.pi * 0.07 * t_s + rng.uniform(0, 6))      # 周期がゆらぐ
    phase = 2 * np.pi * np.cumsum(f) * (t_s[1] - t_s[0])
    amp = 0.12 * (1 + 0.3 * np.sin(2 * np.pi * 0.11 * t_s))
    return 0.45 + amp * np.sin(phase) + 0.05 * np.sin(2 * np.pi * 0.05 * t_s)


def make(true_lag_ms, seed, dur_s=12.0, drop=0.05):
    rng = np.random.default_rng(seed)
    fine = np.arange(0, dur_s + 2, 0.001)
    y = motion(fine, rng)
    t0 = 1.7e12
    # D405：撮像時刻そのまま
    td = np.arange(0.5, dur_s + 1.5, 1 / 30.0)
    yd = 0.8 * np.interp(td, fine, y) + 0.1 + rng.normal(0, 0.003, len(td))
    keep = rng.random(len(td)) > drop
    d = Series(t0 + td[keep] * 1000, yd[keep], yd[keep])
    # ブラウザ：撮像時刻 tc。記録される時刻は tc − L（補正後 = 記録 + L = tc）。16 ms 刻みに量子化
    tc = np.arange(0.5, dur_s + 1.5, 1 / 30.0) + rng.uniform(0, 0.03)
    yb = np.interp(tc, fine, y) + rng.normal(0, 0.004, len(tc))
    rec = tc * 1000 - true_lag_ms
    rec = np.floor(rec / 16.0) * 16.0 + 8.0 + rng.normal(0, 0.3, len(rec))
    b = Series(t0 + rec, yb, yb)
    return b, d, t0


print("既知のずれを取り戻す")
errs = []
for true_lag in (-73.4, -41.0, 0.0, 22.7, 118.3):
    for seed in range(3):
        b, d, t0 = make(true_lag, seed)
        e = estimate_lag(b, d, t0 + 1500, t0 + 11500, "y")
        errs.append(e.lag_ms - true_lag)
        check(f"真のずれ {true_lag:+.1f} ms（種 {seed}）", abs(e.lag_ms - true_lag) < 5.0, f"推定 {e.lag_ms:+.1f} ms、相関 {e.r_peak:.3f}")
errs = np.array(errs)
print(f"  誤差：平均 {errs.mean():+.2f} ms、標準偏差 {errs.std():.2f} ms、最大 {np.abs(errs).max():.2f} ms")
check("誤差の平均が ±2 ms 以内（量子化の偏りが残らない）", abs(errs.mean()) < 2.0)

print("\n符号")
b, d, t0 = make(-80.0, 7)
e = estimate_lag(b, d, t0 + 1500, t0 + 11500, "y")
check("ブラウザの時刻が 80 ms 遅れて付いていれば、ラグは −80 ms（補正後 = timestampMs + lag）", abs(e.lag_ms + 80) < 5, f"{e.lag_ms:+.1f}")

print("\n検出が長く抜けても")
b, d, t0 = make(-60.0, 3)
m = ~((d.t_ms > t0 + 4000) & (d.t_ms < t0 + 6500))
d2 = Series(d.t_ms[m], d.y[m], d.x[m])
e = estimate_lag(b, d2, t0 + 1500, t0 + 11500, "y")
check("D405 側が 2.5 秒抜けても取り戻す（抜けた間は補間しない）", abs(e.lag_ms + 60) < 5, f"{e.lag_ms:+.1f}")

print("\n動きが無ければ")
rng = np.random.default_rng(0)
t = np.arange(0, 12, 1 / 30) * 1000 + 1.7e12
flat_b = Series(t, 0.5 + rng.normal(0, 0.002, len(t)), t * 0)
flat_d = Series(t + 5, 0.5 + rng.normal(0, 0.002, len(t)), t * 0)
e = estimate_lag(flat_b, flat_d, t[0] + 1000, t[-1] - 1000, "y")
check("雑音だけなら相関は低い（0.3 未満）", e.r_peak is not None and e.r_peak < 0.3, f"r {e.r_peak:.3f}")

print("\nmeta.json への書き足し")
with tempfile.TemporaryDirectory() as td:
    w = Path(td)
    orig = {"clock": {"offsetMs": 757.6484999761583, "timeOrigin": 1798166695300.5}, "ラベル": "日本語", "a": [1, 2.5, None, True]}
    (w / "meta.json").write_text(json.dumps(orig, ensure_ascii=False), encoding="utf-8")
    good = LagResult(-27.965, 0.983, None, 100, [], [])
    ok = write_a6_to_meta(w, good, "data/raw/x/x_20261225_114112")
    m = json.loads((w / "meta.json").read_text(encoding="utf-8"))
    check("lagMs を書き足し、ほかの値は変えない", ok and m["a6"]["lagMs"] == -27.965 and {k: v for k, v in m.items() if k != "a6"} == orig)
    check("改行は LF のまま、一時ファイルを残さない", b"\r" not in (w / "meta.json").read_bytes() and [p.name for p in w.iterdir()] == ["meta.json"])
    write_a6_to_meta(w, LagResult(-30.0, 0.95, None, 100, [], []), "y")
    m2 = json.loads((w / "meta.json").read_text(encoding="utf-8"))
    check("推定し直したら置き換える", m2["a6"]["lagMs"] == -30.0 and m2["a6"]["d405"] == "y")
    keep = (w / "meta.json").read_bytes()
    check("相関が低い・求まらない推定は書かない",
          not write_a6_to_meta(w, LagResult(82.0, 0.62, None, 100, [], []), "z")
          and not write_a6_to_meta(w, LagResult(None, None, None, 0, [], []), "z") and (w / "meta.json").read_bytes() == keep)

print(f"\noffset：{'すべて通った' if not failed else f'{failed} 件が失敗'}")
sys.exit(1 if failed else 0)

"""収録セッションの受け入れ判定（record/SPEC.md §9・§10）。

    python depth_recorder.py verify ../../data/raw/test/self_20261221_150000

項目ごとに合否を表示し、P_verify/ に判定結果（verify.json）と境界の目視用画像を出す。
12 番（境界の目視）だけは人が画像を見て判定する。
"""

from __future__ import annotations

import json
import random

import numpy as np

import session_io as sio

NOMINAL_GAP_MS = 1000.0 / 30
GAP_LIMIT_MS = NOMINAL_GAP_MS * 1.5        # 50 ms
ARRIVAL_LATE_MS = 20.0                     # 到着の遅れを数える閾値（表示のみ）
MIN_RECORD_S = 600.0
MIN_SEGMENTS = 3
LAG_SPREAD_MAX_MS = 5.0                    # p99 - p1
LAG_DRIFT_MAX_MS = 2.0                     # 最初と最後の 1 分の中央値の差
# 読み戻しの深度の妥当性。シーンに依存しない基準にする（中央値の範囲は背景で決まってしまう）。
# 隣り合う有効画素の差の中央値：実データ 3〜9 mm、1 バイトずれ 589 mm、乱数 1919 mm（2026-12-22 実測）
DEPTH_MIN_VALID_FRAC = 0.05
DEPTH_NEIGHBOR_DIFF_MAX_MM = 50.0
DEPTH_VIS_MAX_MM = 1000.0


def _neighbor_diff_mm(mm: np.ndarray, valid: np.ndarray) -> float | None:
    """横に隣り合う有効画素の深度差の中央値［mm］。

    深度画像は滑らかなので小さい。バイト位置がずれた読み出しや壊れたデータでは数百 mm 以上になる。
    """
    m = valid[:, :-1] & valid[:, 1:]
    if not m.any():
        return None
    return float(np.median(np.abs(mm[:, :-1] - mm[:, 1:])[m]))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """真が続く区間 [start, end]（行番号、両端含む）の一覧。"""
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


def _segments(fr: sio.Frames, n_blobs: int) -> list[dict]:
    """記録区間ごとの行範囲・blob 範囲・時刻範囲。"""
    segs = []
    for a, b in _runs(fr.recording):
        blobs = fr.blob_index[a:b + 1]
        blobs = blobs[(blobs >= 0) & (blobs < n_blobs)]
        segs.append({
            "rows": [a, b],
            "blobs": [int(blobs[0]), int(blobs[-1])] if len(blobs) else None,
            "start_ms": float(fr.host_epoch_ms[a]), "end_ms": float(fr.host_epoch_ms[b]),
            "seconds": float(fr.host_epoch_ms[b] - fr.host_epoch_ms[a] + NOMINAL_GAP_MS) / 1000,
        })
    return segs


def _depth_vis(mm: np.ndarray, valid: np.ndarray):
    import cv2
    v = np.clip(mm / DEPTH_VIS_MAX_MM * 255.0, 0, 255).astype(np.uint8)
    img = cv2.applyColorMap(v, cv2.COLORMAP_TURBO)
    img[~valid] = 0
    return img


def _panel(s: sio.Session, k: int, label: str):
    """1 フレーム分：深度（色付け）とカラーを横に並べ、番号と時刻を書き込む。"""
    import cv2
    mm, valid = s.depth_mm(k)
    left = _depth_vis(mm, valid)
    right = s.color_bgr(k)
    img = np.hstack([left, right])
    row = s.row(k)
    fr = s.frames
    lines = [
        f"{label}  blob {k}  csv row {row}  depth_fn {int(fr.depth_frame_number[row])}",
        f"host {fr.host_epoch_ms[row]:.1f}  depth_ts {fr.depth_ts_ms[row]:.1f}",
    ]
    for i, t in enumerate(lines):
        y = 24 + 24 * i
        cv2.putText(img, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return img


def run(prefix: str, n_random: int = 20, seed: int = 0) -> int:
    import cv2

    P = sio.session_paths(prefix)
    s = sio.open_session(P.prefix)
    fr = s.frames
    n = s.n_blobs
    summary = (json.loads(P.summary_json.read_text(encoding="utf-8"))
               if P.summary_json.exists() else None)
    P.verify_dir.mkdir(exist_ok=True)

    print(f"セッション: {P.prefix}")
    print(f"  行 {len(fr)} / 記録した組 {n}")

    results: list[dict] = []

    def add(no, name, ok, detail, warn=False):
        # ok: True 合格 / False 不合格 / None 人が見て判定。warn=True は合格だが要確認
        results.append({"no": no, "name": name,
                        "ok": None if ok is None else bool(ok), "warn": bool(warn),
                        "detail": detail})

    # 1. 記録時間と区間数
    segs = _segments(fr, n)
    rec_s = sum(g["seconds"] for g in segs)
    add(1, "記録時間・区間数", rec_s >= MIN_RECORD_S and len(segs) >= MIN_SEGMENTS,
        f"{rec_s:.1f} 秒（基準 {MIN_RECORD_S:.0f} 以上）、区間 {len(segs)}（基準 {MIN_SEGMENTS} 以上）")

    # 2. 落ち（連番の飛び）。一時停止中の行も含め、受信した全行で見る
    dfn = fr.depth_frame_number
    jumps = np.diff(dfn)
    dropped = int(np.sum(np.clip(jumps - 1, 0, None)))
    add(2, "落ち（連番の飛び）", dropped == 0, f"{dropped}")

    # 3. 溢れ
    if summary is None:
        add(3, "溢れ（待ち行列）", False, "P_summary.json が無い")
    else:
        # 記録中に書けなかった組。溢れとカラー欠けのどちらもデータの欠落
        ov = summary.get("queue_overflow", -1)
        cm = summary.get("color_missing", -1)
        peak = summary.get("write_queue_peak")
        qmax = summary.get("write_queue_max")
        add(3, "書けなかった組（溢れ・カラー欠け）", ov == 0 and cm == 0,
            f"溢れ {ov} / カラー欠け {cm}"
            + (f"（書き込み待ちの最大 {peak}/{qmax} 組 = {peak / 30:.1f} 秒分）"
               if peak is not None and qmax else ""))

    # 4. 中断
    gaps = np.diff(fr.host_epoch_ms)
    csv_interrupts = int(np.count_nonzero(gaps >= 1000.0))
    sum_interrupts = len(summary.get("interruptions", [])) if summary else -1
    add(4, "中断", csv_interrupts == 0 and sum_interrupts == 0,
        f"summary {sum_interrupts} 回 / CSV の 1 秒以上の空白 {csv_interrupts} 回"
        + (f" / 終了理由 {summary.get('end_reason')}" if summary else ""))

    # 5. 撮像間隔。カメラのタイムスタンプ（depth_ts_ms）で見る。到着時刻の揺れは、フレームを
    #    落とさない限りデータに効かない（時間軸は depth_ts_ms）ので、表示だけにする。
    #    2026-12-22：到着が 1 回だけ 40 ms 遅れ、次と続けて届いた（落ちなし）。撮像間隔は 33.8 ms 以内
    cap = np.diff(fr.depth_ts_ms)
    cmax = float(cap.max()) if len(cap) else 0.0
    lag_all = fr.host_epoch_ms - fr.depth_ts_ms
    lag_med = float(np.median(lag_all)) if len(lag_all) else 0.0
    late = int(np.count_nonzero(lag_all - lag_med > ARRIVAL_LATE_MS))
    add(5, "撮像間隔", cmax < GAP_LIMIT_MS,
        f"カメラのタイムスタンプの間隔 最大 {cmax:.1f} ms（基準 {GAP_LIMIT_MS:.0f} 未満）"
        f"／参考：到着間隔 最大 {float(gaps.max()) if len(gaps) else 0:.1f} ms、"
        f"到着−撮像 最大 {float(lag_all.max()) if len(lag_all) else 0:.1f} ms、"
        f"中央値より {ARRIVAL_LATE_MS:.0f} ms 以上遅れて届いた {late} 回")

    # 6. タイムスタンプ領域
    doms = sorted(set(fr.ts_domain))
    add(6, "タイムスタンプ領域", all("global_time" in d for d in doms) and len(doms) > 0,
        ", ".join(doms))

    # 7, 8, 10. 検算（全件走査と CRC つき）
    print("  全レコードを走査しています（CRC を含む）…", flush=True)
    checks = sio.consistency_checks(P.prefix, written=None, scan=True)
    by = {c["name"]: c for c in checks}

    def ck(*names):
        bad = [f"{nm}: 期待 {by[nm]['expected']} / 実際 {by[nm]['actual']}"
               for nm in names if not by[nm]["ok"]]
        return (not bad), ("一致" if not bad else "; ".join(bad))

    ok7, d7 = ck("pairs_bytes", "index_contiguous")
    add(7, "索引とファイルの大きさ", ok7, d7)
    ok8, d8 = ck("scan_records", "scan_bad_header_or_truncated", "scan_bad_zlib_start",
                 "scan_bad_jpeg_soi", "scan_crc_mismatch", "scan_blob_sequential",
                 "scan_vs_index_mismatch")
    add(8, "全件の走査（識別子・CRC・索引との一致）", ok8, d8)

    # 9. 時計のずれ
    lag = fr.host_epoch_ms - fr.depth_ts_ms
    p1, p99 = (float(np.percentile(lag, 1)), float(np.percentile(lag, 99))) if len(lag) else (0, 0)
    t = fr.host_epoch_ms - fr.host_epoch_ms[0] if len(fr) else np.array([])
    first = lag[t <= 60_000]
    last = lag[t >= (t[-1] - 60_000)] if len(t) else np.array([])
    drift = float(np.median(last) - np.median(first)) if len(first) and len(last) else 0.0
    add(9, "時計のずれ", (p99 - p1) <= LAG_SPREAD_MAX_MS and abs(drift) <= LAG_DRIFT_MAX_MS,
        f"到着−撮像 p1 {p1:.1f} / p99 {p99:.1f} ms（幅 {p99 - p1:.1f}、基準 {LAG_SPREAD_MAX_MS}）、"
        f"最初と最後の 1 分の差 {drift:+.2f} ms（基準 ±{LAG_DRIFT_MAX_MS}）")

    ok10, d10 = ck("frames_blob_rows", "frames_blob_sequential", "index_frame_number_mismatch",
                   "scan_frame_number_vs_frames_mismatch")
    add(10, "対応づけ", ok10, d10)

    # 11. 読み戻し：最初・最後・各境界の前後・無作為
    must: set[int] = set()
    boundaries: list[tuple[int, int]] = []
    if n:
        must |= {0, n - 1}
        segb = [g["blobs"] for g in segs if g["blobs"]]
        for a, b in zip(segb, segb[1:]):
            boundaries.append((a[1], b[0]))       # 一時停止の直前と直後
            must |= {a[1], b[0]}
    rng = random.Random(seed)
    extra = set(rng.sample(range(n), min(n_random, n))) if n else set()
    picks = sorted(must | extra)
    readback, bad = [], []
    for k in picks:
        rec = {"blob": k, "kind": "必須" if k in must else "無作為"}
        try:
            raw, img = s.pair(k)
            valid = raw > 0
            mm = raw.astype(np.float32) * np.float32(s.depth_scale_m * 1000.0)
            frac = float(valid.mean())
            med = float(np.median(mm[valid])) if valid.any() else 0.0
            nd = _neighbor_diff_mm(mm, valid)
            rec.update({"valid_frac": frac, "median_mm": med, "neighbor_diff_mm": nd,
                        "color_shape": list(img.shape)})
            ok = (frac >= DEPTH_MIN_VALID_FRAC and nd is not None
                  and nd <= DEPTH_NEIGHBOR_DIFF_MAX_MM
                  and img.shape == (sio.COLOR_H, sio.COLOR_W, 3))
        except Exception as e:     # noqa: BLE001
            rec["error"] = repr(e)
            ok = False
        rec["ok"] = bool(ok)
        readback.append(rec)
        if not ok:
            bad.append(k)
    add(11, "読み戻し", n > 0 and not bad,
        f"{len(picks)} 件（必須 {len(must)}）中 不合格 {len(bad)}"
        + (f"：blob {bad[:10]}" if bad else ""))

    # 12. 境界の目視用画像
    images = []
    if n:
        img = np.vstack([_panel(s, 0, "FIRST"), _panel(s, n - 1, "LAST")])
        path = P.verify_dir / "first_last.png"
        cv2.imwrite(str(path), img)
        images.append(path.name)
    for i, (a, b) in enumerate(boundaries, 1):
        ra, rb = s.row(a), s.row(b)
        pause_ms = fr.host_epoch_ms[rb] - fr.host_epoch_ms[ra]
        img = np.vstack([_panel(s, a, f"PAUSE {i} BEFORE"),
                         _panel(s, b, f"PAUSE {i} AFTER  (+{pause_ms / 1000:.2f} s)")])
        path = P.verify_dir / f"boundary_{i:02d}.png"
        cv2.imwrite(str(path), img)
        images.append(path.name)
    # 13. 書き込みの余裕。取りこぼし（2・3 番）は 0 でも、詰まりかけの兆候はここに出る
    if summary is None or summary.get("write_queue_peak") is None:
        add(13, "書き込みの余裕", False, "P_summary.json に write_queue_peak が無い")
    else:
        peak = int(summary["write_queue_peak"])
        lvl = sio.write_queue_level(peak)
        add(13, "書き込みの余裕", lvl != "fail",
            f"書き込み待ちの最大 {peak} / {summary.get('write_queue_max')} 組"
            f"（合格 {sio.WRITE_QUEUE_OK_MAX} 以下、不合格 {sio.WRITE_QUEUE_FAIL_OVER} 超）"
            + ("：次の被験者に進む前に P_status.csv の write_queue と written_mb の推移を見る"
               if lvl == "warn" else ""),
            warn=(lvl == "warn"))

    add(12, "境界の目視", None,
        f"{P.verify_dir} の {len(images)} 枚を見て、深度とカラーで手の位置が一致すること、"
        "AFTER の時刻差が一時停止の長さと合うことを確かめる")

    # 表示
    print()
    results.sort(key=lambda r: r["no"])
    for r in results:
        mark = ("要目視" if r["ok"] is None else
                "要確認" if r["warn"] else ("合格" if r["ok"] else "不合格"))
        print(f"  {r['no']:>2}. [{mark:^4}] {r['name']}：{r['detail']}")
    auto_ok = all(r["ok"] for r in results if r["ok"] is not None)
    print()
    print("  自動判定：すべて合格。残りは 12 の目視。" if auto_ok
          else "  自動判定：不合格の項目があります。")
    if any(r["warn"] for r in results):
        print("  要確認の項目があります。合格ですが、次の被験者に進む前に原因を見てください。")

    s.close()
    (P.verify_dir / "verify.json").write_text(json.dumps({
        "prefix": str(P.prefix), "results": results, "checks": checks,
        "segments": segs, "boundaries": boundaries, "readback": readback,
        "images": images, "auto_ok": auto_ok,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if auto_ok else 1

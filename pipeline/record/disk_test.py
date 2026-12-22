"""ディスクだけの書き込み試験（カメラを開かない）。

2026-12-22 の受け入れ試験で、収録中に 1〜5 秒の停止が 12 回起きた。毎回、書き込みが先に
止まり、受信があとから止まった。これがディスク（SSD・OS）側の原因かを、カメラ抜きで確かめる。

depth_recorder.py の record と同じ書き方を、同じ速さで再現する。
  - 書き込みスレッド：30 fps の予定どおりに 深度 814,080 B + カラー（16 B ヘッダ + 約 70 KB）
    + 索引 1 行 を書く。遅れたら追いつくまで詰めて書く（待ち行列が掃けるのと同じ）
  - 受信もどきスレッド：30 Hz で目を覚まし、フレーム表 1 行を書き、2 秒ごとに flush する
    （受信スレッドが flush で止まるかを見る）
  - typeperf：Windows のディスク・Defender・検索インデクサの値を 1 秒ごとに記録する

    python disk_test.py --out ..\\..\\data\\raw\\test --seconds 600

試験用の大きなファイルは終了時に消す（--keep で残す）。計時の記録と判定は残る。
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

FPS = 30
DEPTH_BYTES = 848 * 480 * 2      # 814,080
COLOR_MEAN = 69_800              # 受け入れ試験の実測（1,381,702,355 B / 19,796 組）
COLOR_SPREAD = 10_000
FLUSH_EVERY_S = 2.0
STALL_MS = 500.0                 # これを超えた 1 回の書き込みを「停止」とみなす
SLOW_MS = 100.0
MIN_FREE_GB = 20.0

COUNTERS = [
    r"\PhysicalDisk(_Total)\Avg. Disk sec/Write",
    r"\PhysicalDisk(_Total)\Current Disk Queue Length",
    r"\PhysicalDisk(_Total)\Disk Write Bytes/sec",
    r"\Processor(_Total)\% Processor Time",
    r"\Process(MsMpEng)\% Processor Time",
    r"\Process(MsMpEng)\IO Read Bytes/sec",
    r"\Process(SearchIndexer)\% Processor Time",
    r"\Process(SearchIndexer)\IO Read Bytes/sec",
]
COUNTER_KEYS = ["disk_sec_per_write", "disk_queue", "disk_write_Bps", "cpu_total_pct",
                "defender_cpu_pct", "defender_read_Bps", "indexer_cpu_pct", "indexer_read_Bps"]


def pct(a: list[float], p: float) -> float:
    if not a:
        return 0.0
    s = sorted(a)
    return s[min(len(s) - 1, int(p * len(s)))]


# ---------------------------------------------------------------- 書き込みスレッド
class Writer(threading.Thread):
    def __init__(self, prefix: Path, seconds: float, stop: threading.Event):
        super().__init__(daemon=True)
        self.prefix, self.seconds, self.stop = prefix, seconds, stop
        self.rows: list[tuple] = []   # (n, 予定[s], 開始[s], 深度[ms], カラー[ms], 遅れ[ms], 開始エポック[ms])
        self.n = 0
        self.bytes = 0
        self.error: BaseException | None = None
        self.t0 = 0.0

    def run(self) -> None:
        try:
            self._run()
        except BaseException as e:   # noqa: BLE001
            self.error = e
            self.stop.set()

    def _run(self) -> None:
        depth = os.urandom(DEPTH_BYTES)
        color_pool = os.urandom(COLOR_MEAN + COLOR_SPREAD)
        rng = __import__("random").Random(0)
        depth_fp = open(f"{self.prefix}_depth.bin", "wb")
        color_fp = open(f"{self.prefix}_color.bin", "wb")
        index_fp = open(f"{self.prefix}_index.csv", "w", encoding="utf-8", newline="")
        index_fp.write("blob_index,offset,length,depth_frame_number\n")
        offset = 0
        last_flush = time.perf_counter()
        self.t0 = t0 = time.perf_counter()
        try:
            while not self.stop.is_set():
                sched = t0 + self.n / FPS
                now = time.perf_counter()
                if now < sched:
                    time.sleep(sched - now)
                if time.perf_counter() - t0 >= self.seconds:
                    break
                ln = COLOR_MEAN + rng.randint(-COLOR_SPREAD, COLOR_SPREAD)
                rec = b"D4JP" + self.n.to_bytes(4, "little") + self.n.to_bytes(4, "little") \
                    + ln.to_bytes(4, "little")
                s = time.perf_counter()
                s_epoch = time.time() * 1000
                depth_fp.write(depth)
                a = time.perf_counter()
                color_fp.write(rec)
                color_fp.write(memoryview(color_pool)[:ln])
                index_fp.write(f"{self.n},{offset},{ln},{self.n}\n")
                b = time.perf_counter()
                offset += 16 + ln
                self.bytes += DEPTH_BYTES + 16 + ln
                if b - last_flush >= FLUSH_EVERY_S:
                    index_fp.flush()
                    last_flush = time.perf_counter()
                self.rows.append((self.n, sched - t0, s - t0, (a - s) * 1000, (b - a) * 1000,
                                  (s - sched) * 1000, s_epoch))
                self.n += 1
        finally:
            depth_fp.close()
            color_fp.close()
            index_fp.close()


# ------------------------------------------------------- 受信もどきスレッド
class RecvLike(threading.Thread):
    """受信スレッドの代わり。30 Hz で起き、行を書き、2 秒ごとに flush して時間を測る。"""

    def __init__(self, prefix: Path, stop: threading.Event, writer: Writer):
        super().__init__(daemon=True)
        self.prefix, self.stop, self.writer = prefix, stop, writer
        self.ticks: list[float] = []          # エポック ms
        self.flushes: list[tuple[float, float]] = []   # (エポック ms, flush ms)

    def run(self) -> None:
        fp = open(f"{self.prefix}_framesrow.csv", "w", encoding="utf-8", newline="")
        fp.write("idx,host_epoch_ms,depth_ts_ms,color_ts_ms,ts_domain,depth_sensor_ts_us,"
                 "depth_toa_ms,depth_frame_number,color_frame_number,recording,blob_index\n")
        nxt = time.perf_counter()
        last = time.perf_counter()
        last_n = 0
        i = 0
        try:
            while not self.stop.is_set():
                nxt += 1 / FPS
                d = nxt - time.perf_counter()
                if d > 0:
                    time.sleep(d)
                e = time.time() * 1000
                self.ticks.append(e)
                fp.write(f"{i},{e:.3f},{e - 42:.3f},{e - 42:.3f},timestamp_domain.global_time,"
                         f"{i * 33333},{e:.0f},{i},{i},1,{i}\n")
                i += 1
                if time.perf_counter() - last >= FLUSH_EVERY_S:
                    s = time.perf_counter()
                    fp.flush()
                    f_ms = (time.perf_counter() - s) * 1000
                    self.flushes.append((e, f_ms))
                    w = self.writer
                    el = time.perf_counter() - w.t0 if w.t0 else 0.0
                    lag = el * FPS - w.n
                    recent = [r[3] + r[4] for r in w.rows[last_n:]]
                    last_n = len(w.rows)
                    mx = max(recent) if recent else 0.0
                    mark = "!!!" if mx >= STALL_MS or f_ms >= STALL_MS else "   "
                    print(f"{mark} {el:6.0f} 秒 / 書いた {w.n} 組 / 遅れ {max(lag, 0):5.0f} 組 / "
                          f"直近の最長書き込み {mx:7.1f} ms / flush {f_ms:6.1f} ms", flush=True)
                    last = time.perf_counter()
        finally:
            fp.close()


# --------------------------------------------------------------- typeperf
def start_typeperf(path: Path, seconds: float):
    try:
        return subprocess.Popen(
            ["typeperf", *COUNTERS, "-si", "1", "-sc", str(int(seconds) + 15),
             "-f", "CSV", "-o", str(path), "-y"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None


def read_typeperf(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8", errors="replace", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 1 + len(COUNTER_KEYS):
                continue
            t = None
            for fmt in ("%m/%d/%Y %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S.%f", "%d/%m/%Y %H:%M:%S.%f"):
                try:
                    t = dt.datetime.strptime(row[0], fmt).timestamp() * 1000
                    break
                except ValueError:
                    pass
            if t is None:
                continue
            rec = {"epoch_ms": t}
            for k, v in zip(COUNTER_KEYS, row[1:]):
                try:
                    rec[k] = float(v)
                except ValueError:
                    rec[k] = None
            out.append(rec)
    return out


def around(perf: list[dict], t_ms: float, before_s: float = 3, after_s: float = 3) -> dict:
    """停止の前後の OS の値。多くは最大を取るが、書き込み速度は平均（落ちたかを見るため）。"""
    win = [p for p in perf if t_ms - before_s * 1000 <= p["epoch_ms"] <= t_ms + after_s * 1000]
    res = {}
    for k in COUNTER_KEYS:
        vals = [p[k] for p in win if p.get(k) is not None]
        res[k] = max(vals) if vals else None
    wb = [p["disk_write_Bps"] for p in win if p.get("disk_write_Bps") is not None]
    res["disk_write_Bps_mean"] = sum(wb) / len(wb) if wb else None
    return res


# ------------------------------------------------------------------- 本体
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="書き込み先（収録と同じディスクにすること）")
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--tag", default="disk")
    ap.add_argument("--keep", action="store_true", help="試験用の大きなファイルを消さない")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    need_gb = (DEPTH_BYTES + COLOR_MEAN) * FPS * args.seconds / 1024 ** 3
    free = shutil.disk_usage(out).free / 1024 ** 3
    print(f"書き込み先: {out}")
    print(f"書き込み  : 約 {(DEPTH_BYTES + COLOR_MEAN) * FPS / 1e6:.1f} MB/s を {args.seconds:.0f} 秒"
          f"（約 {need_gb:.1f} GB、終了時に消す）")
    print(f"空き容量  : {free:.1f} GB")
    if free - need_gb < MIN_FREE_GB:
        print(f"中止: 空き容量が足りません（試験後に {MIN_FREE_GB:.0f} GB を残せない）", file=sys.stderr)
        return 1

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = out / f"{args.tag}_{stamp}"
    perf_path = Path(f"{prefix}_perf.csv")

    tp = start_typeperf(perf_path, args.seconds)
    print("typeperf : " + ("記録中" if tp else "起動できませんでした（OS 側の値なしで続けます）"))
    print("Ctrl+C で途中終了できます（それまでの分で判定します）。\n")
    time.sleep(1.5)

    stop = threading.Event()
    w = Writer(prefix, args.seconds, stop)
    r = RecvLike(prefix, stop, w)
    w.start()
    r.start()
    try:
        while w.is_alive():
            w.join(0.5)
    except KeyboardInterrupt:
        print("\n途中で止めました。")
    stop.set()
    w.join()
    r.join()
    time.sleep(1.5)
    if tp and tp.poll() is None:
        tp.terminate()
        try:
            tp.wait(5)
        except subprocess.TimeoutExpired:
            tp.kill()

    if w.error is not None:
        print(f"!!! 書き込みスレッドの例外: {w.error!r}", file=sys.stderr)

    # ---------------------------------------------------------- 記録を残す
    with open(f"{prefix}_writes.csv", "w", encoding="utf-8", newline="") as f:
        f.write("n,sched_s,start_s,depth_ms,color_ms,lag_ms,start_epoch_ms\n")
        for row in w.rows:
            f.write(",".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + "\n")
    with open(f"{prefix}_ticks.csv", "w", encoding="utf-8", newline="") as f:
        f.write("epoch_ms\n")
        f.writelines(f"{t:.3f}\n" for t in r.ticks)

    if not args.keep:
        for suf in ("_depth.bin", "_color.bin", "_index.csv", "_framesrow.csv"):
            try:
                os.remove(f"{prefix}{suf}")
            except OSError:
                pass

    # ---------------------------------------------------------------- 判定
    perf = read_typeperf(perf_path)
    dur = [row[3] + row[4] for row in w.rows]
    lag = [row[5] for row in w.rows]
    tick_gaps = [b - a for a, b in zip(r.ticks, r.ticks[1:])]
    flush_ms = [f for _, f in r.flushes]
    secs = w.rows[-1][2] if w.rows else 0.0

    stalls = []
    for row in w.rows:
        d = row[3] + row[4]
        if d >= STALL_MS:
            stalls.append({"at_s": round(row[2], 1), "write_ms": round(d, 1),
                           "start_epoch_ms": row[6], "os": around(perf, row[6])})
    recv_stalls = [{"at_s": round((r.ticks[i] - w.rows[0][6]) / 1000, 1) if w.rows else None,
                    "gap_ms": round(g, 1)}
                   for i, g in enumerate(tick_gaps) if g >= STALL_MS]

    base = {}
    for k in COUNTER_KEYS:
        vals = [p[k] for p in perf if p.get(k) is not None]
        base[k] = {"p50": pct(vals, 0.5), "max": max(vals) if vals else None}

    print("\n--- ディスク試験 ---")
    print(f"  書いた組             : {w.n}（{secs:.0f} 秒、{w.bytes / 1024 ** 3:.1f} GB）")
    print(f"  1 組の書き込み p50/p99/最長: {pct(dur, .5):.1f} / {pct(dur, .99):.1f} / "
          f"{max(dur) if dur else 0:.1f} ms")
    print(f"  {SLOW_MS:.0f} ms 超 / {STALL_MS:.0f} ms 超 : {sum(d >= SLOW_MS for d in dur)} / {len(stalls)} 回")
    mlag = max(lag) if lag else 0.0
    print(f"  予定からの最大の遅れ : {mlag:.0f} ms（待ち行列に換算 {mlag / 1000 * FPS:.0f} 組、"
          f"今の上限は 60 組）")
    print(f"  受信もどき 最大の間隔: {max(tick_gaps) if tick_gaps else 0:.1f} ms"
          f"（{STALL_MS:.0f} ms 超 {len(recv_stalls)} 回）")
    print(f"  受信もどき flush 最長: {max(flush_ms) if flush_ms else 0:.1f} ms")

    if perf:
        def f(v, scale=1.0, nd=1):
            return "—" if v is None else f"{v * scale:.{nd}f}"
        print("\n  OS の値（平常 p50 → 最大）")
        print(f"    ディスク 書き込み 1 回の待ち: {f(base['disk_sec_per_write']['p50'], 1000)} → "
              f"{f(base['disk_sec_per_write']['max'], 1000)} ms")
        print(f"    ディスク 待ち行列長          : {f(base['disk_queue']['p50'])} → {f(base['disk_queue']['max'])}")
        print(f"    Defender CPU                 : {f(base['defender_cpu_pct']['p50'])} → "
              f"{f(base['defender_cpu_pct']['max'])} %")
        print(f"    検索インデクサ CPU           : {f(base['indexer_cpu_pct']['p50'])} → "
              f"{f(base['indexer_cpu_pct']['max'])} %")

    if stalls:
        print(f"\n  停止（{STALL_MS:.0f} ms 超）の前後 ±3 秒の OS の値（最大）")
        print("     時刻   書込ms  Disk待ちms  待ち行列  OS書込MB/s  Defender%  索引%")
        for s in stalls[:30]:
            o = s["os"]
            def g(k, scale=1.0):
                v = o.get(k)
                return "    —" if v is None else f"{v * scale:7.1f}"
            print(f"    {s['at_s']:6.1f} {s['write_ms']:7.0f} {g('disk_sec_per_write', 1000)}    "
                  f"{g('disk_queue')}  {g('disk_write_Bps_mean', 1e-6)}     "
                  f"{g('defender_cpu_pct')}  {g('indexer_cpu_pct')}")
        if len(stalls) > 30:
            print(f"    …ほか {len(stalls) - 30} 回（{prefix}_summary.json）")

    print("\n  見立て")
    if not stalls:
        print("    カメラなしでは停止しなかった。ディスク単体は原因ではない。")
        print("    次はブラウザの負荷モードを動かしながら同じ試験をする。それでも止まらなければ、")
        print("    カメラ（USB・SDK）との組み合わせで起きている。")
    else:
        print("    カメラなしでも書き込みが止まった。原因はディスク（SSD・OS）側で確定。")
        demand = (DEPTH_BYTES + COLOR_MEAN) * FPS
        slow = sum(1 for s in stalls
                   if (s["os"].get("disk_write_Bps_mean") or demand) < demand * 0.9
                   and (s["os"].get("disk_sec_per_write") or 0) >= 0.01)
        print(f"    停止の前後で、OS から見たディスクの書き込みが必要量 {demand / 1e6:.1f} MB/s の"
              f" 9 割を下回り、1 回の待ちが 10 ms 以上に伸びていた回: {slow} / {len(stalls)}")
        print("    多ければ、SSD そのものが必要な速さで書けていない（QLC の詰まり）。")
        print("    Defender やインデクサの CPU は、停止のない時間にも上がるかを見てから疑うこと。")
        print("    （2026-12-22：停止のない 230 秒にも Defender は 74.6% に達しており、原因ではなかった）")
    if recv_stalls:
        print(f"    受信もどきも {len(recv_stalls)} 回止まった。flush で受信スレッドが巻き込まれる経路が再現している。")

    summary = {
        "seconds": secs, "framesets": w.n, "bytes": w.bytes,
        "write_ms": {"p50": pct(dur, .5), "p99": pct(dur, .99), "max": max(dur) if dur else None},
        "slow_count": sum(d >= SLOW_MS for d in dur), "stall_ms": STALL_MS, "stalls": stalls,
        "max_lag_ms": mlag, "recv_like_stalls": recv_stalls,
        "recv_like_flush_max_ms": max(flush_ms) if flush_ms else None,
        "os_baseline": base, "typeperf": bool(perf),
        "writer_error": repr(w.error) if w.error else None,
    }
    with open(f"{prefix}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n  記録: {prefix}_summary.json / _writes.csv / _ticks.csv / _perf.csv")
    return 0 if w.error is None else 1


if __name__ == "__main__":
    sys.exit(main())

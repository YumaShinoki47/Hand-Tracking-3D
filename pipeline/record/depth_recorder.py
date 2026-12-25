"""D405 の深度とカラーを収録する。仕様は record/SPEC.md。

収録構成は「案B」＝内蔵カメラ（ブラウザ）と D405 の2台同時収録。
本スクリプトは D405 側だけを担当し、ブラウザのことは何も知らない。
2つのプロセスは収録中に一切結合しない。片方が落ちてももう片方は生き残る。

**カラーは必須。** A6（定常オフセットの推定）が、D405 のカラーに MediaPipe をかけて
手のひら中心の y 軌跡を作り、ブラウザ側の HandFrame の軌跡と相互相関を取るため。

D405 は深度とカラーを同じセンサから出すので、両者の解像度を揃えないと開けない。
深度は較正（A1〜A5）の都合で 848×480 から動かせないので、カラーも 848×480。

SDK の記録機能（rosbag2 / .db3）は使わない。試し録りで約 20 秒で停止し、
圧縮もされず 8 名分が容量に収まらなかった（SPEC §1）。
深度（zlib で可逆圧縮）とカラー（JPEG）を組にして 1 つのファイルへ自前で書く。形式は session_io.py。

スレッドは 4 本。受信（メイン）はディスクにも画面にも触らない（SPEC §4）。
    受信 → [符号化待ち 60 組] → 符号化 → [書き込み待ち 900 組 ≒ 30 秒] → 書き込み
    受信 → [行と表示] → 監視（P_frames.csv・P_status.csv・進捗表示）

使い方:

    # 一度だけ。利用可能なプロファイルを列挙し、本番の組み合わせが開けるか試し、
    # 内部パラメータと外部パラメータを JSON に保存する
    python depth_recorder.py probe --out ../../data/calib

    # 配信レートとタイムスタンプ領域の確認（記録しない）
    python depth_recorder.py check --seconds 10

    # 固定時間の記録
    python depth_recorder.py record --out ../../data/raw/test --tag self --seconds 30

    # 本番：試行ごとに区切って記録（Enter で記録の開始/停止、q + Enter で終了）
    python depth_recorder.py record --out ../../data/raw/s01 --tag s01 --interactive

    # 受け入れ基準（SPEC §10）の判定
    python depth_recorder.py verify ../../data/raw/test/self_20261221_150000
"""

from __future__ import annotations

import argparse
import json
import queue
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pyrealsense2 as rs

import session_io as sio

DEPTH_W, DEPTH_H = sio.DEPTH_W, sio.DEPTH_H
COLOR_W, COLOR_H = sio.COLOR_W, sio.COLOR_H
COLOR_FORMAT = rs.format.yuyv
FPS = 30

# 収録中にディスクが埋まるのが最悪のシナリオなので、ここを切ったら起動しない／止める。
MIN_FREE_GB = 20.0
# 1 秒あたりの書き込み量の見積もり（多めに）：圧縮深度 約 360 KB（最悪 2.3 倍）＋ JPEG 約 80 KB
EST_BYTES_PER_SEC = (360_000 + 80_000) * FPS

# この PC の SSD（QLC）は、書き続けると 30〜40 秒ずつ約 20 MB/s に落ちる（2026-12-22、disk_test.py）。
# 書き込み待ちの列で、その間の遅れを吸収する。符号化してから溜めるので 1 組 約 0.4 MB。
ENCODE_QUEUE_MAX = 60     # 受信 → 符号化。生の組（1.63 MB）× 60 ≒ 100 MB
WRITE_QUEUE_MAX = 900     # 符号化 → 書き込み。30 秒分、約 370 MB
# 表示の閾値は verify の 13 番と同じ（session_io.WRITE_QUEUE_OK_MAX / WRITE_QUEUE_FAIL_OVER）
REPORT_EVERY_S = 2.0      # 進捗表示・状態ログ・CSV の flush の周期
INTERRUPT_GAP_MS = 1000.0 # これ以上フレームが来なければ中断とみなす
STALL_ABORT_S = 10.0      # 中断がこれだけ続いたら止める
WAIT_MS = 1000            # try_wait_for_frames の待ち時間


# --------------------------------------------------------------------- 補助

def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1024 ** 3


def intrinsics_dict(intr: rs.intrinsics) -> dict:
    return {
        "width": intr.width, "height": intr.height,
        "fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy,
        "model": str(intr.model), "coeffs": list(intr.coeffs),
    }


def extrinsics_dict(ext: rs.extrinsics) -> dict:
    # rotation は列優先の 3x3。translation はメートル。
    return {"rotation": list(ext.rotation), "translation": list(ext.translation)}


def find_depth_sensor(dev: rs.device) -> rs.depth_sensor:
    # query_sensors() は汎用の rs.sensor を返す。get_depth_scale() を呼ぶには
    # as_depth_sensor() で深度センサ型に変換する必要がある。
    for s in dev.query_sensors():
        if s.is_depth_sensor():
            return s.as_depth_sensor()
    raise RuntimeError("深度センサが見つかりません")


def enable_global_time(dev: rs.device) -> bool:
    """タイムスタンプをホスト時計の領域に揃える。

    有効だと frame.get_timestamp() がホスト時計のミリ秒（エポック基準）を返す。
    ブラウザ側の HandFrame.timestampMs も同じエポック基準のミリ秒（mediaTime 由来のフレームの時刻。
    spec/handframe.md 第 3 節）なので、定常オフセット（A6）を除けばそのまま突き合わせられる。
    無効だとデバイス内蔵クロックになり、比較する土台が無い。
    """
    ok = False
    for s in dev.query_sensors():
        if s.supports(rs.option.global_time_enabled):
            s.set_option(rs.option.global_time_enabled, 1)
            ok = True
    return ok


def find_temperature_sensor(dev: rs.device):
    """asic_temperature を読めるセンサ。D405 が対応していなければ None。"""
    opt = getattr(rs.option, "asic_temperature", None)
    if opt is None:
        return None, None
    for s in dev.query_sensors():
        try:
            if s.supports(opt):
                return s, opt
        except Exception:
            pass
    return None, None


def read_temperature(sensor, opt) -> float | None:
    if sensor is None:
        return None
    try:
        return float(sensor.get_option(opt))
    except Exception:
        return None


def build_config() -> rs.config:
    cfg = rs.config()
    cfg.enable_stream(rs.stream.depth, DEPTH_W, DEPTH_H, rs.format.z16, FPS)
    cfg.enable_stream(rs.stream.color, COLOR_W, COLOR_H, COLOR_FORMAT, FPS)
    return cfg


def yuyv_to_bgr(raw: np.ndarray, cv2) -> np.ndarray:
    """D405 の yuyv を BGR に変換する。

    pyrealsense2 は yuyv を (H, W) の uint16 で返す（1 画素 2 バイトを 1 要素に詰めている）。
    cv2.COLOR_YUV2BGR_YUYV は (H, W, 2) の uint8 を要求するので、バイト列として読み替える。
    版によって (H, W, 2) の uint8 で返る場合も、同じ読み替えで扱える。
    """
    b = np.ascontiguousarray(raw).view(np.uint8)
    if b.size != COLOR_H * COLOR_W * 2:
        raise ValueError(f"yuyv の大きさが想定と違う: shape {raw.shape}, dtype {raw.dtype}")
    return cv2.cvtColor(b.reshape(COLOR_H, COLOR_W, 2), cv2.COLOR_YUV2BGR_YUYV)


def check_first_frames(depth: np.ndarray, color: np.ndarray, cv2) -> str | None:
    """記録を始める前に、実際のフレームで書き込みスレッドと同じ処理を試す。問題があれば理由を返す。"""
    if depth.dtype != np.uint16 or depth.shape != (DEPTH_H, DEPTH_W):
        return f"深度が想定と違う: shape {depth.shape}, dtype {depth.dtype}"
    try:
        bgr = yuyv_to_bgr(color, cv2)
        ok, _ = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, sio.JPEG_QUALITY])
    except Exception as e:  # noqa: BLE001
        return f"カラーの変換に失敗: {e}"
    if not ok:
        return "カラーの JPEG 符号化に失敗"
    try:
        if not np.array_equal(sio.decode_depth(sio.encode_depth(depth)), depth):
            return "深度の圧縮が可逆になっていない"
    except Exception as e:  # noqa: BLE001
        return f"深度の圧縮に失敗: {e}"
    return None


def fmt_name(fmt: rs.format) -> str:
    return str(fmt).rsplit(".", 1)[-1]


def sdk_version() -> str:
    return getattr(rs, "__version__", "unknown")


def is_global_time(domains) -> bool:
    domains = list(domains)
    return len(domains) > 0 and all("global_time" in d.lower() for d in domains)


def stream_calibration(profile: rs.pipeline_profile) -> dict:
    """そのセッションで実際に開いたプロファイルから較正値を取る（SPEC §3.5）。"""
    dev = profile.get_device()
    dprof = profile.get_stream(rs.stream.depth).as_video_stream_profile()
    cprof = profile.get_stream(rs.stream.color).as_video_stream_profile()
    return {
        "device": {
            "name": dev.get_info(rs.camera_info.name),
            "serial": dev.get_info(rs.camera_info.serial_number),
            "firmware": dev.get_info(rs.camera_info.firmware_version),
            "sdk": sdk_version(),
        },
        "streams": {
            "depth": {"width": DEPTH_W, "height": DEPTH_H, "format": "z16", "fps": FPS},
            "color": {"width": COLOR_W, "height": COLOR_H,
                      "format": fmt_name(COLOR_FORMAT), "fps": FPS},
        },
        "depth_scale_m_per_unit": find_depth_sensor(dev).get_depth_scale(),
        "depth_intrinsics": intrinsics_dict(dprof.get_intrinsics()),
        "color_intrinsics": intrinsics_dict(cprof.get_intrinsics()),
        "depth_to_color": extrinsics_dict(dprof.get_extrinsics_to(cprof)),
        "color_to_depth": extrinsics_dict(cprof.get_extrinsics_to(dprof)),
    }


# ------------------------------------------------------------------- probe

def list_profiles(dev: rs.device) -> dict:
    """このデバイスが単独で出せるプロファイルを列挙する。

    一覧にあっても組み合わせで開けるとは限らない（D405 は深度とカラーの解像度を揃える必要がある）。
    """
    out: dict[str, list] = {"depth": [], "color": []}
    for sensor in dev.query_sensors():
        for p in sensor.get_stream_profiles():
            vp = p.as_video_stream_profile()
            if vp is None:
                continue
            st = vp.stream_type()
            key = "depth" if st == rs.stream.depth else "color" if st == rs.stream.color else None
            if key is None:
                continue
            out[key].append({
                "width": vp.width(), "height": vp.height(),
                "format": fmt_name(vp.format()), "fps": vp.fps(),
            })
    for k in out:
        out[k].sort(key=lambda r: (-r["width"], -r["height"], r["format"], -r["fps"]))
    return out


def cmd_probe(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ctx = rs.context()
    devs = ctx.query_devices()
    if len(devs) == 0:
        print("D405 が見つかりません。", file=sys.stderr)
        return 1
    dev0 = devs[0]

    print(f"デバイス: {dev0.get_info(rs.camera_info.name)} "
          f"(S/N {dev0.get_info(rs.camera_info.serial_number)}, "
          f"FW {dev0.get_info(rs.camera_info.firmware_version)})")

    profiles = list_profiles(dev0)
    print(f"\n=== 深度プロファイル（{len(profiles['depth'])} 件）===")
    for r in profiles["depth"]:
        print(f"  {r['width']:>5}x{r['height']:<4} {r['format']:<8} {r['fps']:>3} fps")
    print(f"\n=== カラープロファイル（{len(profiles['color'])} 件）===")
    for r in profiles["color"]:
        print(f"  {r['width']:>5}x{r['height']:<4} {r['format']:<8} {r['fps']:>3} fps")

    print("\n=== 本番の組み合わせを試す ===")
    print(f"  深度 {DEPTH_W}x{DEPTH_H} z16 {FPS}fps + "
          f"カラー {COLOR_W}x{COLOR_H} {fmt_name(COLOR_FORMAT)} {FPS}fps")

    pipe = rs.pipeline()
    try:
        profile = pipe.start(build_config())
    except RuntimeError as e:
        print(f"  開けませんでした: {e}", file=sys.stderr)
        return 1

    try:
        gt = enable_global_time(profile.get_device())
        frames = pipe.wait_for_frames(5000)
        d, c = frames.get_depth_frame(), frames.get_color_frame()
        domain = str(d.get_frame_timestamp_domain()) if d else "unknown"
        print(f"  開けました。タイムスタンプ領域: {domain}")
        if d and c:
            print(f"  深度とカラーのタイムスタンプ差: "
                  f"{c.get_timestamp() - d.get_timestamp():.3f} ms")

        info = {"recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "global_time_supported": gt, "timestamp_domain": domain}
        info.update(stream_calibration(profile))
        info["available_profiles"] = profiles

        # 確認用にカラーを1枚だけ静止画で残す
        if c:
            try:
                import cv2
                raw = np.asanyarray(c.get_data())
                cv2.imwrite(str(out / "color_reference.png"), yuyv_to_bgr(raw, cv2))
                info["color_reference"] = "color_reference.png"
            except ImportError:
                info["color_reference"] = None
    finally:
        pipe.stop()

    path = out / "d405_calib.json"
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n保存: {path}")
    print(f"  深度スケール : {info['depth_scale_m_per_unit']} m/count "
          f"= {info['depth_scale_m_per_unit'] * 1000:.3f} mm/count")
    di = info["depth_intrinsics"]
    print(f"  深度 内部    : fx={di['fx']:.2f} fy={di['fy']:.2f} "
          f"cx={di['ppx']:.2f} cy={di['ppy']:.2f}")
    ci = info["color_intrinsics"]
    print(f"  カラー 内部  : fx={ci['fx']:.2f} fy={ci['fy']:.2f} "
          f"cx={ci['ppx']:.2f} cy={ci['ppy']:.2f}")
    t = info["depth_to_color"]["translation"]
    print(f"  深度→カラー 並進: [{t[0]*1000:.2f}, {t[1]*1000:.2f}, {t[2]*1000:.2f}] mm")
    if info.get("color_reference"):
        print(f"  確認用カラー : {out / 'color_reference.png'}")
    return 0


# ------------------------------------------------------- フレーム表

class FrameLog:
    """P_frames.csv の 1 行を作り、統計を取る。書くのは監視スレッド（受信はディスクに触らない）。"""

    def __init__(self):
        self.n = 0
        self.dropped_by_number = 0
        self._prev_fn = None
        self._prev_host = None
        self.first_host = None
        self.last_host = None
        self.gaps_ms: list[float] = []
        self.dc_skew_ms: list[float] = []
        self.domains: set[str] = set()

    def add(self, depth: rs.frame, color: rs.frame | None, host_ms: float,
            recording: bool, blob_index: int = -1) -> str:
        """統計を更新し、P_frames.csv の 1 行（改行つき）を返す。"""
        fn = depth.get_frame_number()
        if self._prev_fn is not None and fn > self._prev_fn + 1:
            self.dropped_by_number += fn - self._prev_fn - 1
        self._prev_fn = fn

        if self.first_host is None:
            self.first_host = host_ms
        self.last_host = host_ms
        if self._prev_host is not None:
            self.gaps_ms.append(host_ms - self._prev_host)
        self._prev_host = host_ms

        domain = str(depth.get_frame_timestamp_domain())
        self.domains.add(domain)

        d_ts = depth.get_timestamp()
        if color:
            c_ts = color.get_timestamp()
            self.dc_skew_ms.append(c_ts - d_ts)

        def meta(key):
            try:
                return depth.get_frame_metadata(key)
            except Exception:
                return -1

        # 数値の欠損に NaN を使わない。カラーが欠けた組は空欄と -1
        row = (f"{self.n},{host_ms:.3f},{d_ts:.3f},"
               f"{f'{c_ts:.3f}' if color else ''},{domain},"
               f"{meta(rs.frame_metadata_value.sensor_timestamp)},"
               f"{meta(rs.frame_metadata_value.time_of_arrival)},"
               f"{fn},{color.get_frame_number() if color else -1},"
               f"{int(recording)},{blob_index}\n")
        self.n += 1
        return row

    def summary(self) -> dict:
        sec = (self.last_host - self.first_host) / 1000 if self.n > 1 else 0.0
        gaps = sorted(self.gaps_ms)
        skew = sorted(self.dc_skew_ms)

        def q(xs, p):
            return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else 0.0

        return {
            "frames": self.n,
            "seconds": sec,
            "fps": self.n / sec if sec else 0.0,
            "dropped_by_frame_number": self.dropped_by_number,
            "gap_p50_ms": q(gaps, 0.5), "gap_p95_ms": q(gaps, 0.95),
            "gap_max_ms": gaps[-1] if gaps else 0.0,
            "depth_color_skew_p50_ms": q(skew, 0.5),
            "depth_color_skew_max_abs_ms": max((abs(x) for x in skew), default=0.0),
            "timestamp_domains": sorted(self.domains),
        }


def print_summary(label: str, s: dict) -> None:
    print(f"\n--- {label} ---")
    print(f"  フレーム数           : {s['frames']}"
          f"（{s['seconds']:.1f} 秒、{s['fps']:.2f} fps）")
    print(f"  落ち（連番の飛び）   : {s['dropped_by_frame_number']}")
    print(f"  到着間隔 p50/p95/max : "
          f"{s['gap_p50_ms']:.1f} / {s['gap_p95_ms']:.1f} / {s['gap_max_ms']:.1f} ms")
    print(f"  深度↔カラーのずれ    : "
          f"中央値 {s['depth_color_skew_p50_ms']:.3f} ms / "
          f"最大 {s['depth_color_skew_max_abs_ms']:.3f} ms")
    print(f"  タイムスタンプ領域   : {', '.join(s['timestamp_domains'])}")


# ------------------------------------------------------------------- check

def cmd_check(args) -> int:
    """記録せずに配信レートとタイムスタンプ領域だけ確認する。止めずに報告する。"""
    pipe = rs.pipeline()
    profile = pipe.start(build_config())
    try:
        gt = enable_global_time(profile.get_device())
        print(f"global_time_enabled: {'設定できた' if gt else '未対応'}")

        flog = FrameLog()
        t_end = time.perf_counter() + args.seconds
        while time.perf_counter() < t_end:
            ok, frames = pipe.try_wait_for_frames(WAIT_MS)
            if not ok:
                continue
            d = frames.get_depth_frame()
            if d:
                flog.add(d, frames.get_color_frame(), time.time() * 1000, False)
    finally:
        pipe.stop()

    s = flog.summary()
    print_summary("確認", s)
    if not is_global_time(s["timestamp_domains"]):
        print("\n  ⚠ 領域が GLOBAL_TIME ではありません。record はこの状態では起動を拒否します。")
    else:
        print("\n  領域は GLOBAL_TIME。ブラウザ側と同じ時計に乗ります。")
    return 0


# ------------------------------------------------------------------ record

def _put_while(q: queue.Queue, item, alive) -> bool:
    """alive() が真のあいだ、入るまで待って入れる。入れられなかったら False。"""
    while True:
        try:
            q.put(item, timeout=0.5)
            return True
        except queue.Full:
            if not alive():
                return False


class PairWriter(threading.Thread):
    """書き込みスレッド。符号化済みの組を P_pairs.bin に追記し、索引を書く。

    ディスクが詰まったときに止まってよいのはこのスレッドだけ（SPEC §4）。
    """

    def __init__(self, paths: sio.SessionPaths):
        super().__init__(name="pair-writer", daemon=True)
        self.q: queue.Queue = queue.Queue(maxsize=WRITE_QUEUE_MAX)
        self.fp = paths.pairs.open("wb")
        self.index_fp = paths.pairs_index.open("w", encoding="utf-8", newline="")
        self.index_fp.write(",".join(sio.INDEX_COLUMNS) + "\n")
        self.written = 0
        self.offset = 0
        self.depth_bytes = 0
        self.jpeg_bytes = 0
        self.error: BaseException | None = None
        self._last_flush = time.monotonic()

    def run(self) -> None:
        try:
            while True:
                try:
                    item = self.q.get(timeout=0.5)
                except queue.Empty:
                    self._maybe_flush()
                    continue
                if item is None:
                    break
                blob, dfn, zd, jpg = item
                if blob != self.written:
                    raise RuntimeError(f"blob_index の順序が狂った: {blob} != {self.written}")
                rec = sio.pack_record(blob, dfn, zd, jpg)
                self.fp.write(rec)
                self.index_fp.write(f"{blob},{self.offset},{len(zd)},{len(jpg)},{dfn}\n")
                self.offset += len(rec)
                self.depth_bytes += len(zd)
                self.jpeg_bytes += len(jpg)
                self.written += 1
                self._maybe_flush()
        except BaseException as e:   # noqa: BLE001  受信スレッドに伝える
            self.error = e
        finally:
            for fp in (self.fp, self.index_fp):
                try:
                    fp.close()
                except Exception:
                    pass

    def _maybe_flush(self) -> None:
        # 索引を失うとレコードの位置が分からなくなる（SPEC §4.2）
        now = time.monotonic()
        if now - self._last_flush >= REPORT_EVERY_S:
            self.index_fp.flush()
            self._last_flush = now


class Encoder(threading.Thread):
    """符号化スレッド。生の組（深度 uint16、yuyv）を、圧縮深度と JPEG にして書き込み待ちへ渡す。

    書き込み待ちが満杯なら空くまで待つ。待っているあいだは符号化待ちが伸び、それも満杯になると
    受信スレッドが組を落とす（溢れ）。blob_index は受信スレッドが符号化待ちに入れた時点で
    振るので、落とすのはその入口だけにする。ここで落とすと番号に穴が開く。
    """

    def __init__(self, writer: PairWriter):
        super().__init__(name="encoder", daemon=True)
        import cv2
        self.cv2 = cv2
        self.writer = writer
        self.q: queue.Queue = queue.Queue(maxsize=ENCODE_QUEUE_MAX)
        self.encoded = 0
        self.write_queue_peak = 0
        self.encode_queue_peak = 0
        self.error: BaseException | None = None

    def run(self) -> None:
        cv2 = self.cv2
        params = [cv2.IMWRITE_JPEG_QUALITY, sio.JPEG_QUALITY]
        try:
            while True:
                self.encode_queue_peak = max(self.encode_queue_peak, self.q.qsize())
                item = self.q.get()
                if item is None:
                    break
                blob, dfn, depth, yuyv = item
                ok, jpg = cv2.imencode(".jpg", yuyv_to_bgr(yuyv, cv2), params)
                if not ok:
                    raise RuntimeError(f"JPEG 符号化に失敗 (blob {blob})")
                zd = sio.encode_depth(depth)
                if not _put_while(self.writer.q, (blob, dfn, zd, jpg.tobytes()),
                                  self.writer.is_alive):
                    raise RuntimeError("書き込みスレッドが止まっています")
                self.encoded += 1
                self.write_queue_peak = max(self.write_queue_peak, self.writer.q.qsize())
        except BaseException as e:   # noqa: BLE001
            self.error = e
        finally:
            # 書き込みスレッドに終わりを伝える（残りを書き切ってから止まる）
            _put_while(self.writer.q, None, self.writer.is_alive)

    def finish(self) -> None:
        """符号化待ちと書き込み待ちを掃き出してから止める。"""
        _put_while(self.q, None, self.is_alive)
        self.join()
        self.writer.join()


class Monitor(threading.Thread):
    """監視スレッド。P_frames.csv と P_status.csv を書き、進捗を表示する。

    受信スレッドは行と表示文をこのスレッドに渡すだけで、ディスクにも画面にも触らない。
    2026-12-22 の受け入れ試験では、受信スレッドが CSV の flush でディスクの詰まりに巻き込まれ、
    フレームを取りに行けずに落とした（SPEC §4）。
    """

    def __init__(self, P: sio.SessionPaths, out: Path, flog: FrameLog, counters: dict,
                 state: dict, encoder: Encoder, writer: PairWriter, temp, free0: float):
        super().__init__(name="monitor", daemon=True)
        self.q: queue.SimpleQueue = queue.SimpleQueue()
        self.out = out
        self.flog, self.c, self.state = flog, counters, state
        self.encoder, self.writer = encoder, writer
        self.temp_sensor, self.temp_opt = temp
        self.free_gb = free0          # 受信スレッドは空き容量の判定にこの値を使う
        self.temps: list[float] = []
        self.frames_fp = P.frames_csv.open("w", encoding="utf-8", newline="")
        self.frames_fp.write(",".join(sio.FRAMES_COLUMNS) + "\n")
        self.status_fp = P.status_csv.open("w", encoding="utf-8", newline="")
        self.status_fp.write(",".join(sio.STATUS_COLUMNS) + "\n")
        self._last_bytes = 0
        self._last_t = time.perf_counter()
        self.error: BaseException | None = None

    # 受信スレッドから呼ぶ（どちらも待たない）
    def row(self, line: str) -> None:
        self.q.put(("row", line))

    def say(self, text: str) -> None:
        self.q.put(("msg", text))

    def run(self) -> None:
        last = time.perf_counter()
        done = False
        try:
            while not done:
                try:
                    item = self.q.get(timeout=0.2)
                except queue.Empty:
                    item = ("tick", None)
                while True:
                    kind, val = item if item is not None else ("end", None)
                    if kind == "row":
                        self.frames_fp.write(val)
                    elif kind == "msg":
                        print(val, flush=True)
                    elif kind == "end":
                        done = True
                    try:
                        item = self.q.get_nowait()
                    except queue.Empty:
                        break
                if done or time.perf_counter() - last >= REPORT_EVERY_S:
                    last = time.perf_counter()
                    self.report()
        except BaseException as e:   # noqa: BLE001
            self.error = e
        finally:
            for fp in (self.frames_fp, self.status_fp):
                try:
                    fp.close()
                except Exception:
                    pass

    def report(self) -> None:
        now = time.perf_counter()
        self.free_gb = free_gb(self.out)
        t = read_temperature(self.temp_sensor, self.temp_opt)
        if t is not None:
            self.temps.append(t)
        w, e, f, c = self.writer, self.encoder, self.flog, self.c
        eq, wq = e.q.qsize(), w.q.qsize()
        mbps = (w.offset - self._last_bytes) / max(now - self._last_t, 1e-6) / 1e6
        self._last_bytes, self._last_t = w.offset, now
        alarm = c["overflow"] > 0 or c["color_missing"] > 0 or f.dropped_by_number > 0
        mark = "REC" if self.state["recording"] else "   "
        head = "!!! " if alarm else "  "
        print(f"{head}[{mark}] 受信 {f.n} / 記録 {w.written} / "
              f"落ち {f.dropped_by_number} / 溢れ {c['overflow']} / 欠け {c['color_missing']} / "
              f"待ち {eq}+{wq}/{WRITE_QUEUE_MAX} / 書込 {mbps:4.1f} MB/s / "
              f"温度 {_fmt_temp(t)} / 空き {self.free_gb:.1f} GB", flush=True)
        if alarm:
            print("!!! 取りこぼしが発生しています。この収録は受け入れ基準を満たしません。",
                  flush=True)
        elif wq > sio.WRITE_QUEUE_FAIL_OVER:
            print(f"!!! 書き込み待ちが {wq} 組（{wq / FPS:.0f} 秒分）。受け入れ基準 13 番の線"
                  f"（{sio.WRITE_QUEUE_FAIL_OVER} 組）を超えました。収録は続けますが、"
                  "このあと次の被験者に進まないこと。", flush=True)
        elif wq > sio.WRITE_QUEUE_OK_MAX:
            print(f"  … ディスクの書き込みが遅れています（{wq} 組 = {wq / FPS:.0f} 秒分を保持中、"
                  f"上限 {WRITE_QUEUE_MAX} 組）。収録は続いています。", flush=True)
        self.status_fp.write(
            f"{time.time() * 1000:.3f},{int(self.state['recording'])},{f.n},{w.written},"
            f"{f.dropped_by_number},{c['overflow']},{eq},{ENCODE_QUEUE_MAX},{wq},"
            f"{WRITE_QUEUE_MAX},{w.offset / 1e6:.1f},"
            f"{'' if t is None else f'{t:.1f}'},{self.free_gb:.2f}\n")
        self.status_fp.flush()
        self.frames_fp.flush()

    def finish(self) -> None:
        self.q.put(None)
        self.join()


def _fmt_temp(t: float | None) -> str:
    return f"{t:.1f}℃" if t is not None else "-"


def cmd_record(args) -> int:
    try:
        import cv2  # noqa: F401
    except ImportError:
        print("中止: OpenCV がありません。pip install opencv-python", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    avail = free_gb(out)
    need = EST_BYTES_PER_SEC * (args.seconds or 600) / 1024 ** 3
    print(f"保存先    : {out}")
    print(f"ストリーム: 深度 {DEPTH_W}x{DEPTH_H} z16 + "
          f"カラー {COLOR_W}x{COLOR_H} {fmt_name(COLOR_FORMAT)}、{FPS} fps")
    print(f"書き込み  : 約 {EST_BYTES_PER_SEC / 1e6:.0f} MB/s 以下（深度は可逆圧縮。記録中のみ）")
    print(f"空き容量  : {avail:.1f} GB（この収録の想定 {need:.1f} GB）")
    if avail - need < MIN_FREE_GB:
        print(f"中止: この収録で空きが {MIN_FREE_GB} GB を下回ります。", file=sys.stderr)
        return 1

    stamp = time.strftime("%Y%m%d_%H%M%S")
    P = sio.session_paths(out / f"{args.tag}_{stamp}")

    pipe = rs.pipeline()
    profile = pipe.start(build_config())
    dev = profile.get_device()
    enable_global_time(dev)

    # 仕様どおり、領域が GLOBAL_TIME でなければ録らずに止める（まだ何も書いていない）
    ok, first = pipe.try_wait_for_frames(5000)
    pd = first.get_depth_frame() if ok else None
    domain = str(pd.get_frame_timestamp_domain()) if pd else ""
    if not is_global_time([domain] if domain else []):
        pipe.stop()
        print(f"中止: タイムスタンプ領域が {domain or '不明'} です。"
              "ブラウザ側と同じ時計に乗らないため、ペアリングが成立しません。", file=sys.stderr)
        return 1
    print(f"タイムスタンプ領域: {domain}")

    # 符号化スレッドと同じ変換を、最初のフレームで試す（まだ何も書いていない）
    import cv2
    pc = first.get_color_frame()
    problem = ("最初の組にカラーがありません" if not pc else
               check_first_frames(np.asanyarray(pd.get_data()).copy(),
                                  np.asanyarray(pc.get_data()).copy(), cv2))
    if problem:
        pipe.stop()
        print(f"中止: {problem}", file=sys.stderr)
        return 1
    print("最初の組の変換: OK（深度 uint16 848x480 → zlib 可逆、カラー → JPEG）")
    del first, pd, pc   # フレームを手放す

    session = {"spec": sio.SPEC_ID, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "tag": args.tag, "mode": "interactive" if args.interactive else "seconds"}
    session.update(stream_calibration(profile))
    session["files"] = {
        "pairs": {
            "name": P.pairs.name, "index": P.pairs_index.name,
            "record_header": {"bytes": sio.RECORD_HEADER_BYTES,
                              "magic": sio.RECORD_MAGIC.decode(),
                              "fields": ["blob_index:u32", "depth_frame_number:u32",
                                         "depth_length:u32", "jpeg_length:u32", "crc32:u32"],
                              "crc32_of": "圧縮深度 + JPEG"},
            "record_body": ["depth (zlib)", "color (jpeg)"],
        },
        "depth": {"codec": "zlib", "level": sio.DEPTH_ZLIB_LEVEL, "dtype": sio.DEPTH_DTYPE,
                  "shape": [DEPTH_H, DEPTH_W], "decoded_bytes": sio.DEPTH_FRAME_BYTES},
        "color": {"codec": "jpeg", "quality": sio.JPEG_QUALITY,
                  "decoded_shape": [COLOR_H, COLOR_W, 3], "channel_order": "BGR"},
        "frames": P.frames_csv.name, "status": P.status_csv.name,
        "summary": P.summary_json.name,
    }
    P.session_json.write_text(json.dumps(session, indent=2, ensure_ascii=False),
                              encoding="utf-8")

    state = {"recording": not args.interactive, "quit": False}
    counters = {"overflow": 0, "color_missing": 0}
    flog = FrameLog()
    writer = PairWriter(P)
    encoder = Encoder(writer)
    monitor = Monitor(P, out, flog, counters, state, encoder, writer,
                      find_temperature_sensor(dev), avail)

    if args.interactive:
        print("\nEnter で記録の開始/停止、q + Enter で終了。")
        print("⚠ 冒頭の手振り区間（A6 用、10 秒）は必ず記録に含めること。")

        def reader():
            while not state["quit"]:
                line = sys.stdin.readline()
                cmd = line.strip().lower()
                if not line or cmd == "q":
                    state["quit"] = True
                    return
                if cmd:
                    # 打ち間違いで記録を切り替えない。切り替えは空の Enter だけ
                    print(f"!!! 入力 {line.strip()!r} は無視しました。"
                          "Enter だけで開始/停止、q + Enter で終了。", flush=True)
                    continue
                state["recording"] = not state["recording"]
                print(">>> 記録 開始" if state["recording"] else "--- 記録 停止", flush=True)

        threading.Thread(target=reader, daemon=True).start()
    else:
        print(f"\n{args.seconds} 秒記録します。")

    writer.start()
    encoder.start()
    monitor.start()

    next_blob = 0
    segments = 0
    prev_rec = False
    interruptions: list[dict] = []
    end_reason = None
    t_end = time.perf_counter() + args.seconds if args.seconds else float("inf")
    last_frame_wall = time.time() * 1000
    stall_started = False

    # 受信ループ。ここではディスクにも画面にも触らない（行と表示は monitor へ渡す）
    try:
        while end_reason is None:
            if state["quit"]:
                end_reason = "user_quit"
                break
            if time.perf_counter() >= t_end:
                end_reason = "seconds_elapsed"
                break
            if writer.error is not None or encoder.error is not None:
                end_reason = "writer_error"
                break
            if monitor.free_gb < MIN_FREE_GB:
                monitor.say("!!! 空き容量が下限を切りました。停止します。")
                end_reason = "disk_low"
                break

            ok, frames = pipe.try_wait_for_frames(WAIT_MS)
            now_ms = time.time() * 1000

            if not ok:
                # 中断：記録して待ち続ける。パイプラインは開き直さない（SPEC §5.3）
                silent = now_ms - last_frame_wall
                if silent >= INTERRUPT_GAP_MS and not stall_started:
                    stall_started = True
                    monitor.say(f"!!! フレームが {silent / 1000:.1f} 秒届いていません")
                if silent >= STALL_ABORT_S * 1000:
                    interruptions.append({"start_epoch_ms": last_frame_wall,
                                          "duration_ms": silent, "resumed": False})
                    end_reason = "stall"
                    break
                continue

            d = frames.get_depth_frame()
            if not d:
                continue
            c = frames.get_color_frame()

            gap = now_ms - last_frame_wall
            if flog.n > 0 and gap >= INTERRUPT_GAP_MS:
                interruptions.append({"start_epoch_ms": last_frame_wall,
                                      "duration_ms": gap, "resumed": True})
                monitor.say(f"!!! 中断から復帰（{gap / 1000:.1f} 秒）。"
                            "この区間以降は冒頭の A6 が効かない可能性があります。")
            stall_started = False
            last_frame_wall = now_ms

            rec = state["recording"]
            if rec and not prev_rec:
                segments += 1
            prev_rec = rec

            blob = -1
            if rec:
                if c:
                    # rs.frame を待ち行列に入れない。画素をコピーしてフレームを手放す
                    item = (next_blob, d.get_frame_number(),
                            np.asanyarray(d.get_data()).copy(),
                            np.asanyarray(c.get_data()).copy())
                    try:
                        encoder.q.put_nowait(item)
                        blob = next_blob
                        next_blob += 1
                    except queue.Full:
                        counters["overflow"] += 1
                else:
                    counters["color_missing"] += 1
            monitor.row(flog.add(d, c, now_ms, rec, blob))
            del d, c, frames
    except KeyboardInterrupt:
        end_reason = "keyboard_interrupt"
        monitor.say("\n中断されました。")
    finally:
        state["quit"] = True
        try:
            pipe.stop()
        except Exception:
            pass
        monitor.say("待ち行列の残りを書き切っています…")
        encoder.finish()
        monitor.finish()

    err = writer.error or encoder.error
    if err is not None:
        end_reason = "writer_error"
        print(f"!!! 書き込みの例外: {err!r}", file=sys.stderr)
    if monitor.error is not None:
        print(f"!!! 監視スレッドの例外: {monitor.error!r}", file=sys.stderr)

    # 終了時の検算（SPEC §7）。索引だけ読む。全件走査は verify で行う
    checks = sio.consistency_checks(P.prefix, written=writer.written, scan=False)
    all_ok = all(c["ok"] for c in checks) and monitor.error is None

    temps = monitor.temps
    s = flog.summary()
    rec_s = writer.written / FPS
    s.update({
        "spec": sio.SPEC_ID,
        "end_reason": end_reason,
        "recorded_framesets": writer.written,
        "queued_framesets": next_blob,
        "queue_overflow": counters["overflow"],
        "color_missing": counters["color_missing"],
        "encode_queue_peak": encoder.encode_queue_peak,
        "write_queue_peak": encoder.write_queue_peak,
        "write_queue_max": WRITE_QUEUE_MAX,
        "recording_segments": segments,
        "interruptions": interruptions,
        "pipeline_restarted": False,
        "asic_temp_c": ({"min": min(temps), "max": max(temps)} if temps else None),
        "writer_error": repr(err) if err else None,
        "monitor_error": repr(monitor.error) if monitor.error else None,
        "checks": checks,
        "checks_ok": all_ok,
        "bytes": {"pairs": P.pairs.stat().st_size, "depth": writer.depth_bytes,
                  "jpeg": writer.jpeg_bytes},
        "depth_compression_ratio": (sio.DEPTH_FRAME_BYTES * writer.written / writer.depth_bytes
                                    if writer.depth_bytes else None),
        "mb_per_recorded_second": (writer.offset / rec_s / 1e6 if rec_s else None),
    })
    P.summary_json.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")

    print_summary("収録", s)
    print(f"  終了理由             : {end_reason}")
    print(f"  記録した組           : {writer.written}（記録区間 {segments}）")
    print(f"  溢れ / カラー欠け    : {counters['overflow']} / {counters['color_missing']}")
    lvl = sio.write_queue_level(encoder.write_queue_peak)
    print(f"  書き込み待ちの最大   : {encoder.write_queue_peak} / {WRITE_QUEUE_MAX} 組"
          f"（{encoder.write_queue_peak / FPS:.1f} 秒分）"
          + {"ok": "", "warn": "  ← 要確認：次の被験者に進む前に原因を見る",
             "fail": "  ← !!! 不合格：次の被験者に進まない"}[lvl])
    print(f"  中断                 : {len(interruptions)} 回")
    print(f"  温度                 : "
          f"{'-' if not temps else f'{min(temps):.1f}〜{max(temps):.1f}℃'}")
    ratio = s["depth_compression_ratio"]
    print(f"  データ               : {s['bytes']['pairs'] / 1024**3:.2f} GB"
          + (f"（深度の圧縮 {ratio:.2f} 倍、記録 1 秒あたり {s['mb_per_recorded_second']:.1f} MB）"
             if ratio else ""))
    print(f"  接頭辞               : {P.prefix}")
    if all_ok:
        print("  検算                 : すべて一致")
    else:
        print("\n!!! 検算が一致しません。このセッションのデータは信用できません。", file=sys.stderr)
        for c in checks:
            if not c["ok"]:
                print(f"!!!   {c['name']}: 期待 {c['expected']} / 実際 {c['actual']}",
                      file=sys.stderr)
    return 0 if (all_ok and end_reason in ("seconds_elapsed", "user_quit")) else 1


# ------------------------------------------------------------------ verify

def cmd_verify(args) -> int:
    import verify_session
    return verify_session.run(args.prefix, n_random=args.random, seed=args.seed)


# --------------------------------------------------------------------- CLI

def main() -> int:
    # 出力をファイルにリダイレクトすると Windows では cp932 になり、「↔」「⚠」で
    # 落ちる。収録が終わった後の表示で落ちるのを避けるため、表せない文字は置き換える。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass

    p = argparse.ArgumentParser(description="D405 収録（深度＋カラー）")
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("probe", help="プロファイル列挙＋組み合わせの確認＋較正値の保存")
    q.add_argument("--out", default="../../data/calib")
    q.set_defaults(func=cmd_probe)

    c = sub.add_parser("check", help="配信レートとタイムスタンプ領域の確認（記録しない）")
    c.add_argument("--seconds", type=float, default=10.0)
    c.set_defaults(func=cmd_check)

    r = sub.add_parser("record", help="深度とカラーを記録")
    r.add_argument("--out", required=True, help="保存先ディレクトリ")
    r.add_argument("--tag", default="rec", help="ファイル名の接頭辞（被験者ID等）")
    r.add_argument("--seconds", type=float, default=None, help="固定時間で記録")
    r.add_argument("--interactive", action="store_true",
                   help="Enter で記録の開始/停止を切り替える")
    r.set_defaults(func=cmd_record)

    v = sub.add_parser("verify", help="受け入れ基準（SPEC §10）の判定")
    v.add_argument("prefix", help="セッションの接頭辞（例 ../../data/raw/test/self_20261221_150000）")
    v.add_argument("--random", type=int, default=20, help="無作為に読み戻す件数")
    v.add_argument("--seed", type=int, default=0)
    v.set_defaults(func=cmd_verify)

    args = p.parse_args()
    if args.cmd == "record" and not args.seconds and not args.interactive:
        p.error("record には --seconds か --interactive のどちらかが要ります")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

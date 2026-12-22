"""D405 収録セッションの形式定義・読み出し・検算。仕様は record/SPEC.md。

形式の知識を持つのはこのファイルと depth_recorder.py だけにする。
sync/ と dataset/ はこのファイルの open_session() 経由でのみデータに触れる。

セッションは接頭辞 P（例 data/raw/s01/s01_20261222_101500）で指す。

    P_session.json      自己記述（開いたプロファイルの較正値、ファイル形式）
    P_frames.csv        受信した組 1 つにつき 1 行。時間軸はここ
    P_pairs.bin         [24 バイトのヘッダ + zlib 圧縮した深度 + JPEG] を連結
    P_pairs_index.csv   各レコードの位置と長さ
    P_status.csv        2 秒ごとの状態
    P_summary.json      終了時の集計と検算
"""

from __future__ import annotations

import csv
import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPEC_ID = "record/SPEC.md 2026-12-22"

DEPTH_W, DEPTH_H = 848, 480
DEPTH_DTYPE = "<u2"
DEPTH_FRAME_BYTES = DEPTH_W * DEPTH_H * 2          # 814,080（展開後）
# 可逆圧縮。2026-12-22 の実データで 2.41 倍（最悪 2.30 倍）、1 枚 2.6 ms
DEPTH_ZLIB_LEVEL = 1

COLOR_W, COLOR_H = 848, 480
JPEG_QUALITY = 90

# 各レコードの先頭：識別子, blob_index, depth_frame_number, 圧縮深度のバイト数, JPEG のバイト数,
# 本体（圧縮深度 + JPEG）の CRC32
RECORD_HEADER = struct.Struct("<4sIIIII")
RECORD_MAGIC = b"D4R2"
RECORD_HEADER_BYTES = RECORD_HEADER.size            # 24
JPEG_SOI = b"\xff\xd8"
ZLIB_FIRST = 0x78                                   # zlib ストリームの先頭バイト（CMF）

# 書き込み待ち（上限 900 組 = 30 秒）の最大の判定。収録（表示）と verify（13 番）で共用する。
# この PC の SSD は空きが減るほど遅い時間帯が伸びるはずで、静かに悪化するのを線で捕まえる（SPEC §10）
WRITE_QUEUE_OK_MAX = 100        # ここまで合格（約 3 秒分）
WRITE_QUEUE_FAIL_OVER = 450     # これを超えたら不合格（上限の半分、15 秒分）。間は要確認


def write_queue_level(peak: int) -> str:
    """'ok'（合格）/ 'warn'（次の被験者に進む前に原因を見る）/ 'fail'（不合格）。"""
    if peak <= WRITE_QUEUE_OK_MAX:
        return "ok"
    return "warn" if peak <= WRITE_QUEUE_FAIL_OVER else "fail"


FRAMES_COLUMNS = ["idx", "host_epoch_ms", "depth_ts_ms", "color_ts_ms", "ts_domain",
                  "depth_sensor_ts_us", "depth_toa_ms", "depth_frame_number",
                  "color_frame_number", "recording", "blob_index"]
INDEX_COLUMNS = ["blob_index", "offset", "depth_length", "jpeg_length", "depth_frame_number"]
STATUS_COLUMNS = ["host_epoch_ms", "recording", "received", "written",
                  "dropped_by_number", "queue_overflow",
                  "encode_queue", "encode_queue_max", "write_queue", "write_queue_max",
                  "written_mb", "asic_temp_c", "free_gb"]


# ------------------------------------------------------------------ パス

@dataclass(frozen=True)
class SessionPaths:
    prefix: Path

    def _p(self, suffix: str) -> Path:
        return self.prefix.with_name(self.prefix.name + suffix)

    @property
    def session_json(self): return self._p("_session.json")
    @property
    def frames_csv(self): return self._p("_frames.csv")
    @property
    def pairs(self): return self._p("_pairs.bin")
    @property
    def pairs_index(self): return self._p("_pairs_index.csv")
    @property
    def status_csv(self): return self._p("_status.csv")
    @property
    def summary_json(self): return self._p("_summary.json")
    @property
    def verify_dir(self): return self._p("_verify")


SUFFIXES = ("_session.json", "_frames.csv", "_pairs.bin", "_pairs_index.csv",
            "_status.csv", "_summary.json")


def session_paths(prefix: str | Path) -> SessionPaths:
    p = Path(prefix)
    # ファイル名を渡されても接頭辞に直す（例 ..._frames.csv → ...）
    for suf in SUFFIXES:
        if p.name.endswith(suf):
            p = p.with_name(p.name[: -len(suf)])
            break
    return SessionPaths(p)


# ------------------------------------------------------------------ 書き込み側の補助

def encode_depth(depth: np.ndarray) -> bytes:
    """(480, 848) uint16 → zlib。可逆。"""
    return zlib.compress(np.ascontiguousarray(depth, dtype=DEPTH_DTYPE).tobytes(),
                         DEPTH_ZLIB_LEVEL)


def decode_depth(buf: bytes) -> np.ndarray:
    raw = zlib.decompress(buf)
    if len(raw) != DEPTH_FRAME_BYTES:
        raise ValueError(f"展開した深度の大きさが違う: {len(raw)} != {DEPTH_FRAME_BYTES}")
    return np.frombuffer(raw, dtype=DEPTH_DTYPE).reshape(DEPTH_H, DEPTH_W)


def pack_record(blob_index: int, depth_frame_number: int, zdepth: bytes, jpeg: bytes) -> bytes:
    crc = zlib.crc32(jpeg, zlib.crc32(zdepth))
    return RECORD_HEADER.pack(RECORD_MAGIC, blob_index, depth_frame_number,
                              len(zdepth), len(jpeg), crc) + zdepth + jpeg


# ------------------------------------------------------------------ CSV の読み込み

def _read_csv_columns(path: Path) -> dict[str, list[str]]:
    with path.open(encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        cols: dict[str, list[str]] = {h: [] for h in header}
        for row in r:
            if len(row) != len(header):
                break           # 異常終了で書きかけになった最終行は捨てる
            for h, v in zip(header, row):
                cols[h].append(v)
    return cols


@dataclass
class Frames:
    """P_frames.csv の列。color_ts_ms は欠けた組で has_color=False（NaN は使わない）。"""
    idx: np.ndarray
    host_epoch_ms: np.ndarray
    depth_ts_ms: np.ndarray
    color_ts_ms: np.ndarray
    has_color: np.ndarray
    ts_domain: list[str]
    depth_frame_number: np.ndarray
    color_frame_number: np.ndarray
    recording: np.ndarray
    blob_index: np.ndarray

    def __len__(self):
        return len(self.idx)


def read_frames(path: Path) -> Frames:
    c = _read_csv_columns(path)
    has_color = np.array([v != "" for v in c["color_ts_ms"]], dtype=bool)
    return Frames(
        idx=np.array(c["idx"], dtype=np.int64),
        host_epoch_ms=np.array(c["host_epoch_ms"], dtype=np.float64),
        depth_ts_ms=np.array(c["depth_ts_ms"], dtype=np.float64),
        color_ts_ms=np.array([float(v) if v else 0.0 for v in c["color_ts_ms"]]),
        has_color=has_color,
        ts_domain=c["ts_domain"],
        depth_frame_number=np.array(c["depth_frame_number"], dtype=np.int64),
        color_frame_number=np.array(c["color_frame_number"], dtype=np.int64),
        recording=np.array(c["recording"], dtype=np.int64).astype(bool),
        blob_index=np.array(c["blob_index"], dtype=np.int64),
    )


@dataclass
class PairsIndex:
    blob_index: np.ndarray
    offset: np.ndarray
    depth_length: np.ndarray
    jpeg_length: np.ndarray
    depth_frame_number: np.ndarray

    def __len__(self):
        return len(self.blob_index)

    def end(self) -> np.ndarray:
        """各レコードの終わり（次のレコードの先頭）。"""
        return self.offset + RECORD_HEADER_BYTES + self.depth_length + self.jpeg_length


def read_pairs_index(path: Path) -> PairsIndex:
    c = _read_csv_columns(path)
    return PairsIndex(*(np.array(c[k], dtype=np.int64) for k in INDEX_COLUMNS))


@dataclass
class ScannedRecord:
    offset: int
    magic_ok: bool
    blob_index: int
    depth_frame_number: int
    depth_length: int
    jpeg_length: int
    complete: bool            # 本体がファイル内に収まっている
    zlib_ok: bool | None      # 圧縮深度の先頭が zlib か
    soi_ok: bool | None       # JPEG が FF D8 で始まるか
    crc_ok: bool | None       # check_crc=True のときだけ確かめる


def scan_records(path: Path, check_crc: bool = False) -> list[ScannedRecord]:
    """P_pairs.bin を先頭から走査する。索引を失ったときの復元と、verify の全件検算に使う。

    check_crc=False なら本体は先頭の数バイトしか読まない。True なら本体を全部読んで CRC を確かめる。
    壊れたヘッダや書きかけのレコードに当たったら、それを最後の要素として止まる。
    """
    size = path.stat().st_size
    out: list[ScannedRecord] = []
    with path.open("rb", buffering=0) as f:
        off = 0
        while off + RECORD_HEADER_BYTES <= size:
            f.seek(off)
            magic, blob, dfn, dl, jl, crc = RECORD_HEADER.unpack(f.read(RECORD_HEADER_BYTES))
            end = off + RECORD_HEADER_BYTES + dl + jl
            if magic != RECORD_MAGIC or end > size:
                out.append(ScannedRecord(off, magic == RECORD_MAGIC, blob, dfn, dl, jl,
                                         False, None, None, None))
                break
            if check_crc:
                body = f.read(dl + jl)
                zlib_ok = len(body) > 0 and body[0] == ZLIB_FIRST
                soi_ok = body[dl:dl + 2] == JPEG_SOI
                crc_ok = zlib.crc32(body) == crc
            else:
                zlib_ok = f.read(1) == bytes([ZLIB_FIRST])
                f.seek(off + RECORD_HEADER_BYTES + dl)
                soi_ok = f.read(2) == JPEG_SOI
                crc_ok = None
            out.append(ScannedRecord(off, True, blob, dfn, dl, jl, True, zlib_ok, soi_ok, crc_ok))
            off = end
    return out


# ------------------------------------------------------------------ 読み出し

class Session:
    def __init__(self, prefix: str | Path):
        self.paths = session_paths(prefix)
        self.meta = json.loads(self.paths.session_json.read_text(encoding="utf-8"))
        self.frames = read_frames(self.paths.frames_csv)
        self.index = read_pairs_index(self.paths.pairs_index)
        self.depth_scale_m = float(self.meta["depth_scale_m_per_unit"])

        # 索引のうち、ファイルに本体が収まっている件数
        size = self.paths.pairs.stat().st_size
        ends = self.index.end()
        self.n_blobs = int(np.count_nonzero(ends <= size)) if len(ends) else 0
        self._fp = None

        # blob_index → P_frames.csv の行
        self.row_of_blob = np.full(self.n_blobs, -1, dtype=np.int64)
        for row, b in enumerate(self.frames.blob_index):
            if 0 <= b < self.n_blobs:
                self.row_of_blob[b] = row

    def close(self) -> None:
        if self._fp:
            self._fp.close()
            self._fp = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _check(self, k: int) -> None:
        if not 0 <= k < self.n_blobs:
            raise IndexError(f"blob_index {k} は範囲外（0..{self.n_blobs - 1}）")

    def _record(self, k: int) -> tuple[bytes, bytes]:
        """レコード k の (圧縮深度, JPEG)。ヘッダが索引と一致し、CRC が合うことを確かめる。"""
        self._check(k)
        if self._fp is None:
            self._fp = self.paths.pairs.open("rb")
        off = int(self.index.offset[k])
        dl, jl = int(self.index.depth_length[k]), int(self.index.jpeg_length[k])
        self._fp.seek(off)
        magic, blob, _dfn, hdl, hjl, crc = RECORD_HEADER.unpack(
            self._fp.read(RECORD_HEADER_BYTES))
        if magic != RECORD_MAGIC or blob != k or hdl != dl or hjl != jl:
            raise ValueError(f"blob_index {k}: ヘッダが索引と一致しない "
                             f"(magic={magic!r}, blob={blob}, len={hdl}/{dl}, {hjl}/{jl})")
        body = self._fp.read(dl + jl)
        if zlib.crc32(body) != crc:
            raise ValueError(f"blob_index {k}: CRC が一致しない（データが壊れている）")
        return body[:dl], body[dl:]

    def depth_raw(self, k: int) -> np.ndarray:
        """(480, 848) uint16。生のカウント。0 は無効。"""
        zd, _ = self._record(k)
        return decode_depth(zd)

    def depth_mm(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(480, 848) float32 の mm と、有効画素の真偽値マスク。無効画素の値は 0。"""
        raw = self.depth_raw(k)
        valid = raw > 0
        return raw.astype(np.float32) * np.float32(self.depth_scale_m * 1000.0), valid

    def color_bgr(self, k: int) -> np.ndarray:
        """(480, 848, 3) uint8 BGR。"""
        import cv2
        _, jpg = self._record(k)
        img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"blob_index {k}: JPEG を復号できない")
        return img

    def pair(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(深度の生カウント, カラー BGR) を 1 回の読み込みで返す。"""
        import cv2
        zd, jpg = self._record(k)
        img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"blob_index {k}: JPEG を復号できない")
        return decode_depth(zd), img

    def row(self, k: int) -> int:
        """blob_index k に対応する P_frames.csv の行番号。"""
        self._check(k)
        return int(self.row_of_blob[k])


def open_session(prefix: str | Path) -> Session:
    return Session(prefix)


# ------------------------------------------------------------------ 検算（SPEC §7）

def consistency_checks(prefix: str | Path, written: int | None = None,
                       scan: bool = False) -> list[dict]:
    """ファイル間の整合を確かめる。各項目 {name, expected, actual, ok} のリストを返す。

    written は書き込みスレッドが書いたと報告した件数。None なら索引の行数を使う。
    scan=True でレコードを全件走査し、CRC まで確かめる（verify 用。終了時は索引だけ見る）。
    """
    P = session_paths(prefix)
    idx = read_pairs_index(P.pairs_index)
    frames = read_frames(P.frames_csv)
    n = len(idx) if written is None else written
    checks: list[dict] = []

    def add(name, expected, actual):
        checks.append({"name": name, "expected": expected, "actual": actual,
                       "ok": expected == actual})

    add("index_rows", n, len(idx))
    size = P.pairs.stat().st_size
    ends = idx.end()
    add("pairs_bytes", int(ends[-1]) if len(idx) else 0, size)
    # 索引の連続性：blob_index が 0..n-1 で、各レコードが隙間なく並ぶ
    contiguous = bool(np.array_equal(idx.blob_index, np.arange(len(idx))) and (
        len(idx) == 0 or (idx.offset[0] == 0 and np.array_equal(idx.offset[1:], ends[:-1]))))
    add("index_contiguous", True, contiguous)

    blobs = frames.blob_index[frames.blob_index >= 0]
    add("frames_blob_rows", n, int(len(blobs)))
    add("frames_blob_sequential", True, bool(np.array_equal(blobs, np.arange(len(blobs)))))

    # 対応づけ：同じ blob_index の depth_frame_number が CSV と索引で一致する
    m = min(len(blobs), len(idx))
    fr_dfn = frames.depth_frame_number[frames.blob_index >= 0][:m]
    add("index_frame_number_mismatch", 0, int(np.count_nonzero(fr_dfn != idx.depth_frame_number[:m])))

    if scan:
        rs = scan_records(P.pairs, check_crc=True)
        good = [r for r in rs if r.magic_ok and r.complete]
        add("scan_records", len(idx), len(rs))
        add("scan_bad_header_or_truncated", 0, len(rs) - len(good))
        add("scan_bad_zlib_start", 0, sum(1 for r in good if not r.zlib_ok))
        add("scan_bad_jpeg_soi", 0, sum(1 for r in good if not r.soi_ok))
        add("scan_crc_mismatch", 0, sum(1 for r in good if not r.crc_ok))
        h_blob = np.array([r.blob_index for r in good], dtype=np.int64)
        add("scan_blob_sequential", True, bool(np.array_equal(h_blob, np.arange(len(good)))))
        h_dfn = np.array([r.depth_frame_number for r in good], dtype=np.int64)
        k = min(len(good), m)
        add("scan_frame_number_vs_frames_mismatch", 0, int(np.count_nonzero(h_dfn[:k] != fr_dfn[:k])))
        k2 = min(len(good), len(idx))
        h_off = np.array([r.offset for r in good], dtype=np.int64)
        h_dl = np.array([r.depth_length for r in good], dtype=np.int64)
        h_jl = np.array([r.jpeg_length for r in good], dtype=np.int64)
        add("scan_vs_index_mismatch", 0, int(np.count_nonzero(
            (h_off[:k2] != idx.offset[:k2]) | (h_dl[:k2] != idx.depth_length[:k2])
            | (h_jl[:k2] != idx.jpeg_length[:k2]))))
    return checks


# ------------------------------------------------------------------ 索引の復元

def rebuild_pairs_index(prefix: str | Path, out: Path | None = None) -> int:
    """P_pairs.bin のヘッダを走査して索引を作り直す（SPEC §3.2）。書いた行数を返す。

    索引ファイルを失った・末尾が欠けたときの最後の手段。既存の索引は上書きしない。
    既定の書き出し先は P_pairs_index.rebuilt.csv。CRC が合わないレコードか、
    壊れたヘッダ・書きかけのレコードに当たったら、そこで止める。
    """
    P = session_paths(prefix)
    out = out or P.pairs_index.with_name(P.pairs_index.stem + ".rebuilt.csv")
    n = 0
    with out.open("w", encoding="utf-8", newline="") as f:
        f.write(",".join(INDEX_COLUMNS) + "\n")
        for r in scan_records(P.pairs, check_crc=True):
            if not (r.magic_ok and r.complete and r.crc_ok) or r.blob_index != n:
                break
            f.write(f"{r.blob_index},{r.offset},{r.depth_length},{r.jpeg_length},"
                    f"{r.depth_frame_number}\n")
            n += 1
    return n

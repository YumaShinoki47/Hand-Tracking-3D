"""ブラウザ側の収録（simulator の収録モード）が途中で終わったセッションを、parts/ から組み立て直す。

シミュレータは収録中、10 秒ごとに「その 10 秒分」を parts/ に別のファイルとして書く（simulator/ui/recorder.js）。
正常に終われば parts/ は消え、handframes.jsonl などが 1 つずつ残る。タブを閉じた・ブラウザが落ちたなどで
途中で終わると、parts/ と meta.json（status が "recording"）だけが残る。このスクリプトは parts/ のファイルを
番号順に連結して元のファイルを作る。失うのは最後の書き出しから落ちるまでの最大 10 秒分。

    python recover_web_session.py ..\\..\\data\\raw\\pilot\\pilot_20261224_150000_web

- 既にあるファイルは上書きしない（--force で上書き）
- 組み立てたあとも parts/ は消さない。確かめてから手で消す
- meta.json の status を "recovered" に書き換え、元の値を status_before_recovery に残す
- 最後の行が途中で切れていれば（JSON として読めなければ）捨てて報告する
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PART_RE = re.compile(r"^(?P<base>.+)\.(?P<seq>\d{5})(?P<ext>\.[^.]+)$")


def group_parts(parts_dir: Path) -> dict[str, list[Path]]:
    """parts/ のファイルを元のファイル名ごとにまとめ、番号順に並べる。"""
    groups: dict[str, list[tuple[int, Path]]] = {}
    for p in parts_dir.iterdir():
        m = PART_RE.match(p.name)
        if not m:
            continue
        groups.setdefault(m["base"] + m["ext"], []).append((int(m["seq"]), p))
    out = {}
    for name, items in groups.items():
        items.sort()
        seqs = [s for s, _ in items]
        if seqs != list(range(1, len(seqs) + 1)):
            raise SystemExit(f"{name} の部分の番号が飛んでいる：{seqs}。手で確かめること")
        out[name] = [p for _, p in items]
    return out


def check_jsonl(path: Path) -> tuple[int, int]:
    """読める行の数と、読めずに捨てた末尾の行の数。末尾以外で読めなければ止める。"""
    lines = path.read_bytes().split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    bad_tail = 0
    for i, ln in enumerate(lines):
        try:
            json.loads(ln)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                bad_tail = 1
            else:
                raise SystemExit(f"{path.name} の {i + 1} 行目が読めない（末尾ではない）")
    if bad_tail:
        path.write_bytes(b"\n".join(lines[:-1]) + b"\n")
    return len(lines) - bad_tail, bad_tail


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path, help="セッションのフォルダ（…_web）")
    ap.add_argument("--force", action="store_true", help="既にあるファイルを上書きする")
    a = ap.parse_args()

    parts_dir = a.session / "parts"
    if not parts_dir.is_dir():
        print(f"{parts_dir} が無い。正常に終わったセッションか、フォルダの指定が違う")
        return 1
    groups = group_parts(parts_dir)
    if not groups:
        print("parts/ に部分が無い")
        return 1

    for name, files in sorted(groups.items()):
        dst = a.session / name
        if dst.exists() and not a.force:
            print(f"  飛ばした {name}：既にある（--force で上書き）")
            continue
        with dst.open("wb") as f:
            for p in files:
                f.write(p.read_bytes())
        msg = f"  作った   {name}：{len(files)} 個の部分、{dst.stat().st_size / 1e6:.1f} MB"
        if dst.suffix == ".jsonl":
            n, bad = check_jsonl(dst)
            msg += f"、{n} 行" + (f"（途中で切れた末尾の 1 行を捨てた）" if bad else "")
        print(msg)

    meta_path = a.session / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("status") != "recovered":
            meta["status_before_recovery"] = meta.get("status")
            meta["status"] = "recovered"
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"  meta.json：status を recovered に（元は {meta.get('status_before_recovery')}）")
        print("  ※ meta.json は最後の書き出しの時点の値。trials・stalls などはそこまでの分")
    else:
        print("  meta.json が無い")
    print("parts/ は消していない。確かめてから手で消すこと")
    return 0


if __name__ == "__main__":
    sys.exit(main())

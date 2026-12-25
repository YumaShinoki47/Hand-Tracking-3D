"""D405 の深度とカラーを内蔵カメラの画像に写し、ブラウザのランドマークを重ねた絵を作る（目で確かめる用）。

    python pipeline/dataset/overlay.py <D405 の接頭辞> <ブラウザのフォルダ> [--extrinsics <JSON>] [--frames 120,980]

左が D405 のカラー、右が深度（赤 250 mm 〜 青 650 mm）。どちらも内蔵カメラから見た形で、黒は点が落ちなかった画素。
丸がランドマーク（桃色は親指、中に × があるのは手首）。A5 と A6 が正しければ、丸は手の上に乗る。
--frames を省くと、手が映っている映像フレームから 6 枚を収録の全体に均等に選ぶ。

出力：data/derived/a5check/<ブラウザのセッション名>/overlay.jpg（--extrinsics を渡すと overlay_provisional.jpg）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "pipeline" / "record")]
from dataset.build import pair_frames                             # noqa: E402
from dataset.depth_map import DepthProjector, landmark_pixels     # noqa: E402

NEAR_MM, FAR_MM = 250.0, 650.0


def main() -> int:
    import cv2
    import session_io as sio
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("d405"); ap.add_argument("web", type=Path)
    ap.add_argument("--extrinsics", type=Path); ap.add_argument("--frames")
    a = ap.parse_args()
    lag = json.loads((a.web / "meta.json").read_text(encoding="utf-8"))["a6"]["lagMs"]
    times = [json.loads(line)["timestampMs"] for line in open(a.web / "state.jsonl", encoding="utf-8")]
    hands: dict[float, list[dict]] = {}
    for line in open(a.web / "handframes.jsonl", encoding="utf-8"):
        h = json.loads(line); hands.setdefault(h["timestampMs"], []).append(h)
    if a.frames:
        ids = [int(x) for x in a.frames.split(",")]
    else:
        seen = [i for i, t in enumerate(times) if t in hands]
        ids = [seen[int(k)] for k in np.linspace(0, len(seen) - 1, 8)[1:-1]]

    s = sio.open_session(a.d405)
    pr = DepthProjector(extrinsics=a.extrinsics); pr.check_session(s.meta)
    m = s.frames.blob_index >= 0
    k, dt = pair_frames(np.array([times[i] for i in ids]) + lag, s.frames.depth_ts_ms[m])
    rows = []
    for i, blob, d in zip(ids, s.frames.blob_index[m][k], dt):
        z, color = pr.render(s.depth_mm(int(blob))[0], None, s.color_bgr(int(blob)))
        near = np.clip((FAR_MM - z) / (FAR_MM - NEAR_MM), 0, 1)
        depth = cv2.applyColorMap((255 * near).astype(np.uint8), cv2.COLORMAP_TURBO); depth[z == 0] = 0
        color = color.copy()
        for h in hands.get(times[i], []):
            for n, (x, y) in enumerate(landmark_pixels(h)):
                p = (int(round(x)), int(round(y)))
                for im in (color, depth):
                    cv2.circle(im, p, 4, (255, 0, 255) if 1 <= n <= 4 else (255, 255, 255), -1)
                    cv2.circle(im, p, 4, (0, 0, 0), 1)
                    if n == 0:
                        cv2.drawMarker(im, p, (0, 0, 0), cv2.MARKER_TILTED_CROSS, 7, 1)
        cv2.putText(color, f"frame {i}  {(times[i] - times[0]) / 1000:.1f} s  dt {d:+.0f} ms", (6, 22), 0, .6, (0, 255, 255), 2)
        rows.append(np.hstack([color, depth]))
    s.close()
    if len(rows) % 2:
        rows.append(np.zeros_like(rows[0]))
    grid = np.vstack([np.hstack(rows[j:j + 2]) for j in range(0, len(rows), 2)])
    out = ROOT / "data" / "derived" / "a5check" / a.web.name; out.mkdir(parents=True, exist_ok=True)
    path = out / ("overlay_provisional.jpg" if a.extrinsics else "overlay.jpg")
    ok, buf = cv2.imencode(".jpg", cv2.resize(grid, None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA))
    path.write_bytes(buf.tobytes())
    print(f"保存：{path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

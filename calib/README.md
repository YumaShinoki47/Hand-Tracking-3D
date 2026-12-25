# calib — 較正の結果（A1・A2・A5）

両 `core`（`simulator/core`、`pipeline/core`）とデータセット構築（`pipeline/dataset`）が読む較正値。**ここが唯一の置き場所。** 数値の要約と、どの値を採ったかの理由は `pipeline/CLAUDE.md`「較正（A1〜A6）」。

| ファイル | 内容 |
|---|---|
| `webcam_intrinsics.json` | **A1** 内蔵カメラの内部パラメータと歪み係数（640 × 480、OpenCV の 5 係数モデル）。A1 の撮影と A5 の内蔵カメラ側の撮影を合わせた合同較正 |
| `d405_intrinsics_848x480.json` | **A2** D405 の内部パラメータ（深度・カラー、848 × 480）と、深度 → カラーの外部パラメータ（`depth_to_color`） |
| `webcam_to_d405.json` | **A5** 内蔵カメラ → D405 の**カラー**の外部パラメータ。`X_d405_color = R · X_webcam + T`［mm］。両方とも歪みを除いた座標 |

> **⚠ `webcam_to_d405.json`（A5）は、2026-12-25 の時点の装置では成り立っていない**（回転で約 3.6°、画像で約 33 画素）。較正をやり直すまで本番に使わない。経緯は `pipeline/CLAUDE.md`「較正」。収録ごとに `pipeline/dataset/check_extrinsics.py` で確かめる

- 2026-12-23 に `C:\Users\s2333\Research\A_realsense_exp\` から**そのまま**複製した（内容は変えていない）。較正をやり直したら、ここを置き換え、`pipeline/CLAUDE.md` の要約も直す
- 複製元の SHA-256：`webcam_intrinsics.json` 8a05fe09…、`d405_intrinsics_848x480.json` 07bb983b…、`webcam_to_d405.json` 817c5cec…
- D405 の深度の点を内蔵カメラの座標へ移すときは、**深度 → カラー（`depth_to_color`、0.12°・0.01 mm）→ 内蔵カメラ（A5 の逆変換）** の順に 2 段で移す。A5 は D405 の深度ではなくカラーに対して求めてある
- 較正を撮った画像（`calib_shots/`、`stereo_shots/`）と較正のスクリプト（`01_calib_webcam.py` など）は複製元にある

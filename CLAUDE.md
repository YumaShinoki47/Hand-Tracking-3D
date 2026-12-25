# CLAUDE.md

修士論文「Webベース無菌操作訓練シミュレータのための単眼カメラによる手指絶対深度推定」の実装リポジトリ。

**このファイルを最新に保つこと。** 仕様・構成・既知の問題を変えたら、同じコミットで CLAUDE.md を直す。直せないなら、その記述を消す。古い CLAUDE.md は、無い CLAUDE.md より害がある（2026-12-18 に 4 箇所の誤記が見つかり、それを信じた判断ミスが起きた）。

## ディレクトリ

| パス | 状態 | 内容 |
|---|---|---|
| `spec/` | **現役** | 共通仕様。`HandFrame` 形式の定義、スキーマ、テストベクタ |
| `simulator/` | **現役** | ブラウザ側（JavaScript）。3D シミュレータ本体 |
| `pipeline/` | **現役** | Python 側。収録・同期・データセット構築・学習・評価 |
| `spike/` | 検証用 | 実装前の実現可能性の確認（ブラウザの fps と時刻、ONNX）。`spike/README.md` |
| `thesis/` | 原稿用 | 原稿の図 |
| `calib/` | **現役** | 較正の結果（A1・A2・A5）の JSON。両 `core` とデータセット構築が読む。`calib/README.md` |
| `layout/` | **現役** | 作業域の配置（容器・置き場所・手振りの印）と、机に敷くシートの生成。シミュレータとシートが同じ `layout.json` を読む。`layout/README.md` |
| `data/` | **git 管理外** | 較正値・収録データ。1 名 10 分で約 7.4 GB。`.gitignore` で除外 |
| `environments/env-4/` | **凍結** | 2D の参照実装。論文の既存実装にあたる。変更しない |
| `environments/env-1..3/` | **凍結** | 初期プロトタイプ |
| `webapp/` | **未使用** | React + FastAPI の骨組み。本研究では使わない |

`webapp/` を使わない理由：深度推定モデルは ONNX Runtime Web でブラウザ内実行するため、バックエンドが不要。React を挟むとビルド手順が増えるだけで得るものがない。

## 最重要の規律：core は 2 実装ある

`simulator/core/` と `pipeline/core/` は、**`spec/` に定めた同一仕様の 2 実装**である。

- 学習と評価は Python、推論はブラウザで動く。**両者の入力表現が一致していなければ、学習したモデルはシミュレータで別の分布の入力を受け取る。**
- しかもこの食い違いはテストで気づきにくい。モデルは動くし、それらしい値を返す。
- したがって **片方を変えたら、他方と `spec/vectors/` を同じコミットで直す。**

`spec/vectors/` は両実装が通すべき入出力の組（JSON）。`HandFrame` と `DepthEstimate` を与えて、3 次元位置・正規化入力ベクトル・コンタミネーション判定の期待値を記す。**両実装が同じ値を再現することを確認する。** 期待値の出どころと形式は `spec/handframe.md` 第 10 節。

```bash
python spec/vectors/make_vectors.py           # ベクタを作り直す（numpy・OpenCV）
python pipeline/core/tests/run_vectors.py     # Python 実装（numpy だけ）
node simulator/core/tests/run_vectors.mjs     # JavaScript 実装（依存なし）
```

## 座標系・単位の約束（両実装が従う）

- **長さは mm。** 深度センサは 0.1 mm 単位で出すが、`core` の境界では mm に揃える
- **時刻はエポックミリ秒。** `performance.now()` のような単調時計を `HandFrame` に入れない
- **`HandFrame.timestampMs` は撮像時刻ではない。** フレームのメディア時刻をエポックに写した値で、撮像時刻から一定だけずれている（試験収録で約 30 ms 後ろ）。D405 の `depth_ts_ms` と突き合わせるときは、A6 の推定値 L（`meta.json` の `a6.lagMs`）を足す（`spec/handframe.md` 第 3 節）。到着側の時刻（返却時刻、`host_epoch_ms`）は診断用
- **カメラ座標系は OpenCV 慣習。** 光軸 +Z（奥が正）、+X 右、+Y 下
- **`HandFrame` の座標は鏡像化しない。** 鏡像化は描画層だけの責任
- **左手の x 反転はモデル入力を作るときだけ。** `HandFrame` は生のまま持つ
- **深度が無効なランドマークは真偽値マスクで表す。** NaN を使わない（計算で伝播して追えなくなる）
- **速度は `HandFrame` の属性ではない。** フレーム列を受け取る選別器が計算する（推論は 1 フレーム独立のため）

## 起動方法

```bash
# シミュレータ（静的。ビルド不要。ES Modules のため file:// では動かない）
# リポジトリの根で立てる。シミュレータが calib/ と layout/ を読むため
python -m http.server 8080
# → http://localhost:8080/simulator/

# パイプライン
pip install -r pipeline/requirements.txt      # Python 3.14。コマンドはリポジトリの根で打つ（pipeline/CLAUDE.md）
```

`environments/env-*` も同様に `python -m http.server` で動く。

**404 になったら、同じポートで古いサーバが残っていないか見る。** Windows は同じポートを複数のプロセスが掴めるので、2 つ目の `http.server` も黙って起動し、古いほう（別のフォルダを配っている）が応答する。2026-12-24 に、12/21 の `spike/fps` 用のサーバが残っていて 404 になった。`netstat -ano | findstr :8080` で確かめる。

## 各ディレクトリの詳細

根には書かない。それぞれの CLAUDE.md を見ること。

- `simulator/CLAUDE.md` — 層の分け方、DOM を触らない規律、env-4 からの流用点
- `pipeline/CLAUDE.md` — 収録手順、較正値、学習・評価
- `environments/env-4/CLAUDE.md` — 凍結した 2D 実装の構造

## 既知の注意点

- `environments/env-3` に実験プロトコル（グリッド移動の順序判定、`PhaseFailed`）があるとされるが**未確認**。env-4 には無い
- `backend/.env`（Gemini の API キーを含む）は、コミット e6712d9 から 655ffa6 の直前まで履歴に残っている。削除はしたが、履歴からは消えていない。キーは 2026-12-22 に無効化済み

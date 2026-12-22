# CLAUDE.md — env-4

> **凍結。2D の参照実装。変更しないこと。**
> 論文では既存実装（第3章）にあたる。動く状態で保存しておく。
> 3D 版は `/simulator/` を参照。

## 起動方法

```
cd env-4
python -m http.server 8080
# → http://localhost:8080 をブラウザで開く
```

ビルド・テスト・Lint のコマンドはない（静的な HTML/CSS/JS のみ）。

## アーキテクチャ概要

### モジュール構成

| ファイル | 役割 |
|---|---|
| `js/handTracking.js` | `HandTracker` クラス。MediaPipe Hand Landmarker の初期化・Webカメラ起動・`detectHands()` の実行・ランドマークスムージング |
| `js/gestures.js` | `GestureRecognizer` クラス。グー（FIST）/パー（OPEN）の判定、手のひら中心（`palmCenter`）、ヒステリシス、グー中の細分（`fistSubType`） |
| `js/main.js` | `HandGridController` クラス（メインアプリ、1691 行）。グリッド・オブジェクト管理、掴む/離す、ピペット操作、コンタミネーション計算、工程表示、描画ループ |

エントリポイントは `index.html` が `<script type="module" src="js/main.js">` で読み込む形。MediaPipe は `esm.sh` 経由で CDN から動的 import される（`hand_landmarker.task` モデルも Google Storage の URL から取得）。

### env-3 との差分

- **env-3**: MediaPipe Holistic（全身）を使用。pose の手首座標もコンタミ加算に利用。
- **env-4**: MediaPipe **Hand Landmarker のみ**（全身ポーズなし）。コンタミ加算は手のひら中心のみ。**ピペットオブジェクト**が追加されており、吸引・排出の機能がある。

### データフロー（毎フレーム）

```
HandTracker.detectHands()
  → 手ごとに { landmarks, worldLandmarks, handedness, handednessScore }
    → GestureRecognizer.recognize(landmarks, handIndex)
      → { type: FIST/OPEN/NONE, confidence, palmCenter, fistSubType }
    → processHands() で掴む/離す/ピペット操作
    → コンタミ加算（animate() 内に直書き）
    → updateStepHighlight() で工程表示を更新
    → drawHandLandmarks() でキャンバス描画
```

### 重要な座標変換

- カメラ映像は CSS `scaleX(-1)` で鏡像表示。**MediaPipe は鏡像化前の映像を見ている。**
- `getCellIndex(x, y)`: 正規化座標を受け、**x を反転**（`vx = (1 - x) * W`）し、サイドバー幅 `SIDEBAR_W = 190` を差し引いてからグリッドのセルインデックスを算出。
- `worldLandmarks`（メートル単位の3D座標）は手の裏表判定（手のひら法線 z）と、ピペットの親指の伸び・屈曲判定に使用。**平滑化されず生のまま通る。**

### 工程の表示（env-4 の方式）

`updateStepHighlight()`（299〜347 行）が、**遷移履歴を持たず、現在の状態から現在の工程を導出する。**

```javascript
const phase1Done = boxBLidClosed && boxBDrained;
const allDone = phase1Done && boxALidClosed && boxAFilled;
```

7 状態：①箱Bのフタをとる ②ピペットで吸う ③箱Bのフタを閉める ④箱Aのフタをとる ⑤排出する ⑥箱Aのフタを閉める ⑦完了。

**工程の順序違反を検出する仕組みはない。** コンタミは別軸で連続加算される。

### コンタミネーション判定

`animate()` の 1128〜1139 行に直書き。

- 蓋が開いている `ExperimentBox` についてのみ加算（`if (expBox.isLidClosed()) continue;`）
- `ExperimentBox.isPalmCenterInForContamination()` が、**手のひら中心 1 点**を画面座標に写し、箱の DOM 矩形に入っているかを判定する（`clientX = (1 - pc.x) * window.innerWidth`）
- 入っていればフレームごとに `CONTAMINATION_RATE_PER_FRAME` を加算
- `multiplier` の計算は `count = 1` 固定のため**常に 1**（死んだコード）

### ピペット機能（env-4 固有）

- `pipette.png` を右上 3×2 マスに横向きで固定表示。
- 吸引: 親指先端と手のひら中心の距離（`getThumbExtentWorld`）が閾値を超え、口が箱の上にあること。
- 排出: 親指 IP 関節の屈曲（`getThumbIPBendCos`）、または満タン時に完全グーで箱 A へ。
- 液量 0〜100 をゲージで表示。液量の物理は `animate()` 内に直書き（約 60 行、ネスト 5 段）。

### グリッドとオブジェクト状態

- `cellObjects` — マス上のオブジェクト一覧。
- `heldObjects: { [handIndex]: { element, isCover, isPipette, ... } }` — 手が掴んでいるオブジェクト。
- オブジェクト要素は `dataset.initialCell` で「元のマス番号」を保持。

## 既知の問題

- **`recognize()` が 1 フレームに最大 3 回呼ばれる**（`processHands`、`animate()` の把持追従、`isPalmCenterInForContamination`）。`applyHysteresis()` は呼ばれるたびに履歴へ push するため、`historySize = 3` の履歴が同一フレームの 3 回で埋まり、**3 フレーム分のヒステリシスが実質 1 フレームになっている。**
- **`getUserMedia` が 1280 × 720 を要求している**（`ideal`）。内部パラメータの較正は 640 × 480（4:3）で行ったため、16:9 で動くと画角が合わない。3D 版では `exact` で 640 × 480 を要求すること。
- `smoothingFactor = 0.8`（現在フレーム 80 % + 前フレーム 20 % の EMA）。正規化ランドマークの x, y, z に適用され、`worldLandmarks` には適用されない。
- コンタミ判定が `window.innerWidth` に依存しており、ウィンドウサイズで結果が変わる。

## 2026-12-18 に修正した記述

この CLAUDE.md には以下の誤記があった。3D 版の設計時に、これを信じた判断ミスが起きた。

- ~~`smoothingFactor = 1.0`（スムージングなし）~~ → 実際は `0.8`
- ~~`GestureRecognizer.recognize(landmarks, worldLandmarks)` が `isBack` を返す~~ → 実際のシグネチャは `(landmarks, handIndex)`、返り値に `isBack` はない
- ~~実験プロトコル（objects を 6→3, 7→4, 8→5 の順に移動、違反で `PhaseFailed`）~~ → **env-4 には存在しない。** env-3 のものとされるが未確認。env-4 は上記の導出方式
- ~~`fetch('http://127.0.0.1:7242/...')` のデバッグログ送信が残っている~~ → **env-4 には既にない**（`fetch(` も `7242` も 1 箇所も無い）

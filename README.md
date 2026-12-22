# Hand-Tracking-3D

ハンドトラッキングを用いたインタラクションの研究用リポジトリ。

## ディレクトリ構成

```
Hand-Tracking-3D/
├── environments/        # 実験環境（静的 HTML/CSS/JS・ビルド不要）
│   ├── env-1/           # Three.js パーティクルエフェクト（グリッドなし）
│   ├── env-2/           # グリッド + 掴む/離す、基本的なコンタミ判定
│   ├── env-3/           # MediaPipe Holistic（手＋全身ポーズ）、実験プロトコル
│   └── env-4/           # Hand Landmarker のみ + ピペット（吸引/排出）★最新
└── webapp/              # Web アプリ（雛形段階）
    ├── frontend/        # React + Vite + Three.js
    └── backend/         # FastAPI
```

## 環境一覧

| 環境 | MediaPipe モデル | 主な機能 |
|------|-----------------|---------|
| [env-1](environments/env-1/) | Hand Landmarker | Three.js 3D パーティクル、グリッドなし |
| [env-2](environments/env-2/) | Hand Landmarker | グリッド + 掴む/離す、基本コンタミ |
| [env-3](environments/env-3/) | Holistic | ポーズ手首もコンタミ加算、実験プロトコル |
| [env-4](environments/env-4/) | Hand Landmarker | ピペット操作、サイドバー、手順強調表示 |

## 起動方法

### 実験環境（env-1〜4）

```bash
cd environments/env-4      # env-1〜env-4 のいずれか
python -m http.server 8080
# http://localhost:8080 を開く
```

### Web アプリ

```bash
cd webapp/backend
venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload   # http://localhost:8000
```

```bash
cd webapp/frontend
npm install
npm run dev                 # http://localhost:3000
```

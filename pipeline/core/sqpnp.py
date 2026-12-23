"""SQPnP（Terzakis & Lourakis, ECCV 2020）。simulator/core/sqpnp.js と同じ手順の Python 版。

spec/handframe.md 第 6.3 節の Z_pnp を解く。OpenCV の calib3d/src/sqpnp.cpp と同じ手順
（Ω 行列 → 固有ベクトルからの初期値 → SQP 反復 → 奥行きの符号の確認 → 誤差最小の解）に、
候補ごとの仕上げ（回転の多様体の上のニュートン法）を加えている。

OpenCV を直接呼ばない理由（2026-12-23、実データ 745 手で確認）：
- OpenCV は SQP の反復を δ² < 1e-10 で打ち切る。終盤は 1 次収束しかしないので、並進に最大 1.7 mm の誤差が残る
- 3 手で、OpenCV は目的関数が 2〜4 倍大きい解を返した（この実装はより小さい解を見つけた）
この実装は SQPnP の目的関数で OpenCV より悪くなった手が 1 つもない。OpenCV は検算に使う。
"""
from __future__ import annotations

import math

import numpy as np

RANK_TOLERANCE = 1e-7
SQP_SQUARED_TOLERANCE = 1e-10
SQP_DET_THRESHOLD = 1.001
ORTHOGONALITY_SQUARED_ERROR_THRESHOLD = 1e-8
EQUAL_VECTORS_SQUARED_DIFF = 1e-10
EQUAL_SQUARED_ERRORS_DIFF = 1e-6
POINT_VARIANCE_THRESHOLD = 1e-5
SQP_MAX_ITERATION = 15
SQRT3 = math.sqrt(3.0)
# ここから下の 2 つは OpenCV に無い（_polish を参照）
POLISH_MAX_ITERATION = 20
POLISH_SQUARED_TOLERANCE = 1e-30

_SKEW = [np.array(m, dtype=float).reshape(3, 3) for m in (
    [0, 0, 0, 0, 0, -1, 0, 1, 0],
    [0, 0, 1, 0, 0, 0, -1, 0, 0],
    [0, -1, 0, 1, 0, 0, 0, 0, 0],
)]
_SYM = [[0.5 * (_SKEW[a] @ _SKEW[b] + _SKEW[b] @ _SKEW[a]) for b in range(3)] for a in range(3)]


def _nearest_rotation(m: np.ndarray) -> np.ndarray:
    """行優先 9 要素の行列に最も近い回転行列（U·diag(1, 1, det(UVᵀ))·Vᵀ）。"""
    u, _, vt = np.linalg.svd(m.reshape(3, 3))
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])
    return (u @ d @ vt).reshape(9)


def _orthogonality_error(a: np.ndarray) -> float:
    r1, r2, r3 = a[0:3], a[3:6], a[6:9]
    return ((r1 @ r1 - 1) ** 2 + (r2 @ r2 - 1) ** 2 + (r3 @ r3 - 1) ** 2
            + 2 * ((r1 @ r2) ** 2 + (r1 @ r3) ** 2 + (r2 @ r3) ** 2))


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th2 = float(w @ w)
    th = math.sqrt(th2)
    a = 1 - th2 / 6 if th < 1e-4 else math.sin(th) / th
    b = 0.5 - th2 / 24 if th < 1e-4 else (1 - math.cos(th)) / th2
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + a * k + b * (k @ k)


def _cholesky_or_none(a: np.ndarray):
    try:
        return np.linalg.cholesky(a)
    except np.linalg.LinAlgError:
        return None


class _PoseSolver:
    def __init__(self, obj: np.ndarray, img: np.ndarray):
        self.obj = obj
        self._compute_omega(obj, img)
        self.solutions: list[dict] = []
        self.min_error = float('inf')

    def _compute_omega(self, obj, img):
        n = len(obj)
        x, y = img[:, 0], img[:, 1]
        sq = x * x + y * y
        # 各点の代数的誤差 [I₂ | −m]·(R X + t) を r（行優先の R）と t で書いた係数
        om = np.zeros((9, 9))
        qa = np.zeros((3, 9))
        for i in range(n):
            X = obj[i]
            A = np.zeros((2, 9))
            A[0, 0:3] = X
            A[0, 6:9] = -x[i] * X
            A[1, 3:6] = X
            A[1, 6:9] = -y[i] * X
            B = np.array([[1.0, 0.0, -x[i]], [0.0, 1.0, -y[i]]])
            om += A.T @ A
            qa += B.T @ A
        Q = np.array([[n, 0, -x.sum()], [0, n, -y.sum()], [-x.sum(), -y.sum(), sq.sum()]], dtype=float)
        det_q = n * (n * sq.sum() - y.sum() ** 2 - x.sum() ** 2)
        if det_q / n ** 3 < POINT_VARIANCE_THRESHOLD:
            raise ValueError('SQPnP: 像点の広がりが小さすぎる')
        self.P = -np.linalg.inv(Q) @ qa
        om = om + qa.T @ self.P
        self.omega = 0.5 * (om + om.T)
        self.point_mean = obj.mean(axis=0)
        w, v = np.linalg.eigh(self.omega)
        order = np.argsort(-np.abs(w), kind='stable')
        self.s = np.abs(w[order])
        self.u = v[:, order].T                     # u[k] が k 番目（降順）の固有ベクトル
        nul = -1
        while nul < 8 and self.s[7 - nul] < RANK_TOLERANCE:
            nul += 1
        nul += 1
        if nul > 6:
            raise ValueError('SQPnP: Ω の零空間が大きすぎる')
        self.num_null_vectors = nul

    def _f(self, r):
        return float(r @ self.omega @ r)

    def _positive_depth(self, r, t):
        return r[6:9] @ self.point_mean + t[2] > 0

    def _positive_majority_depths(self, r, t):
        z = self.obj @ r[6:9] + t[2]
        pos = int((z > 0).sum())
        return pos >= len(z) - pos

    def _check(self, r, t):
        if not (self._positive_depth(r, t) or self._positive_majority_depths(r, t)):
            return
        err = self._f(r)
        if abs(self.min_error - err) > EQUAL_SQUARED_ERRORS_DIFF:
            if self.min_error > err:
                self.min_error = err
                self.solutions = [{'r': r, 't': t, 'err': err}]
        else:
            for sol in self.solutions:
                if float(((sol['r'] - r) ** 2).sum()) < EQUAL_VECTORS_SQUARED_DIFF:
                    if sol['err'] > err:
                        sol.update(r=r, t=t, err=err)
                    break
            else:
                self.solutions.append({'r': r, 't': t, 'err': err})
            if self.min_error > err:
                self.min_error = err

    def _sqp_step(self, r):
        r1, r2, r3 = r[0:3], r[3:6], r[6:9]
        z = np.zeros(3)
        # 制約のヤコビ行列。並びは OpenCV と同じ：|r1|², |r2|², |r3|², r1·r2, r2·r3, r1·r3
        J = np.array([
            np.concatenate([2 * r1, z, z]),
            np.concatenate([z, 2 * r2, z]),
            np.concatenate([z, z, 2 * r3]),
            np.concatenate([r2, r1, z]),
            np.concatenate([z, r3, r2]),
            np.concatenate([r3, z, r1]),
        ])
        g = np.array([1 - r1 @ r1, 1 - r2 @ r2, 1 - r3 @ r3, -(r1 @ r2), -(r2 @ r3), -(r1 @ r3)])
        JJt = J @ J.T
        delta = J.T @ np.linalg.solve(JJt, g)                     # 行空間の成分（最小ノルム解）
        Pn = np.eye(9) - J.T @ np.linalg.solve(JJt, J)            # 零空間への射影
        cols = [Pn[:, c].copy() for c in range(9)]
        N = []
        for _ in range(3):                                        # ノルムの大きい列から直交化
            norms = [math.sqrt(float(c @ c)) for c in cols]
            best = int(np.argmax(norms))
            v = cols[best] / norms[best]
            N.append(v)
            cols = [c - (c @ v) * v for c in cols]
        N = np.array(N).T                                         # 9×3
        ON = self.omega @ N
        W = N.T @ ON
        y = np.linalg.solve(W, -(ON.T @ (delta + r)))
        return delta + N @ y

    def _run_sqp(self, r0):
        r = r0.copy()
        dsq, step = float('inf'), 0
        while dsq > SQP_SQUARED_TOLERANCE and step < SQP_MAX_ITERATION:
            step += 1
            d = self._sqp_step(r)
            r = r + d
            dsq = float(d @ d)
        det_r = np.linalg.det(r.reshape(3, 3))
        if det_r < 0:
            r, det_r = -r, -det_r
        if det_r > SQP_DET_THRESHOLD:
            r = _nearest_rotation(r)
        return r

    def _polish(self, r0):
        """回転の多様体の上のニュートン法で f(R) = vec(R)ᵀ Ω vec(R) の極小まで収束させる。"""
        R = _nearest_rotation(r0).reshape(3, 3)
        f = self._f(R.reshape(9))
        for _ in range(POLISH_MAX_ITERATION):
            r = R.reshape(9)
            D = [(_SKEW[a] @ R).reshape(9) for a in range(3)]
            Or = self.omega @ r
            g = np.array([2 * (d @ Or) for d in D])
            H = np.array([[2 * (D[a] @ self.omega @ D[b] + Or @ (_SYM[a][b] @ R).reshape(9))
                           for b in range(3)] for a in range(3)])
            if _cholesky_or_none(H) is None:
                break
            w = np.linalg.solve(H, -g)
            Rn = _rodrigues(w) @ R
            fn = self._f(Rn.reshape(9))
            if fn > f:
                break
            R, f = Rn, fn
            if float(w @ w) < POLISH_SQUARED_TOLERANCE:
                break
        return R.reshape(9)

    def _try(self, e):
        r = self._polish(self._run_sqp(_nearest_rotation(e)))
        self._check(r, self.P @ r)

    def solve(self):
        num_eigen = self.num_null_vectors if self.num_null_vectors > 0 else 1
        for i in range(9 - num_eigen, 9):
            e = SQRT3 * self.u[i]
            if _orthogonality_error(e) < ORTHOGONALITY_SQUARED_ERROR_THRESHOLD:
                r = self._polish(np.linalg.det(e.reshape(3, 3)) * e)
                self._check(r, self.P @ r)
            else:
                self._try(e)
                self._try(-e)
        c = 1
        while True:
            index = 9 - num_eigen - c
            if not (index > 0 and self.min_error > 3 * self.s[index]):
                break
            self._try(self.u[index])
            self._try(-self.u[index])
            c += 1
        return self.solutions


def solve_sqpnp(object_points, image_points):
    """SQPnP で姿勢を解く。

    object_points: 物体点 (n, 3)。image_points: 正規化した像点 (n, 2)（カメラ行列は単位行列とみなす）。
    戻り値：(R, t)。R は (3, 3)、t は (3,)。解が無ければ None。誤差最小の解を返す。
    """
    obj = np.asarray(object_points, dtype=float)
    img = np.asarray(image_points, dtype=float)
    if len(obj) < 3 or len(obj) != len(img):
        return None
    try:
        sols = _PoseSolver(obj, img).solve()
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not sols:
        return None
    return sols[0]['r'].reshape(3, 3), sols[0]['t']

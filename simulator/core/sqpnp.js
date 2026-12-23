// SQPnP（Terzakis & Lourakis, "A Consistently Fast and Globally Optimal Solution to the
// Perspective-n-Point Problem", ECCV 2020）。
//
// spec/handframe.md 第 6.3 節の Z_pnp の基準の実装は OpenCV の solvePnP(SOLVEPNP_SQPNP)。
// これはその JavaScript 版で、OpenCV の calib3d/src/sqpnp.cpp と同じ手順をたどる：
//   Ω 行列の構成 → 固有ベクトルからの初期値 → SQP 反復 → 奥行きの符号の確認 → 誤差最小の解。
// 定数も OpenCV と同じ。OpenCV と違うのは、SQP の 1 ステップで使う「制約の行空間」と
// 「零空間」の基底の取り方だけ。ステップの結果は基底の取り方によらない（どちらも正規直交
// 基底への射影なので）ため、結果は丸め誤差の範囲で一致する。一致は spec/vectors/ で確かめる。
//
// DOM を触らない（simulator/CLAUDE.md の core の規律）。

const RANK_TOLERANCE = 1e-7;
const SQP_SQUARED_TOLERANCE = 1e-10;
const SQP_DET_THRESHOLD = 1.001;
const ORTHOGONALITY_SQUARED_ERROR_THRESHOLD = 1e-8;
const EQUAL_VECTORS_SQUARED_DIFF = 1e-10;
const EQUAL_SQUARED_ERRORS_DIFF = 1e-6;
const POINT_VARIANCE_THRESHOLD = 1e-5;
const SQP_MAX_ITERATION = 15;
const SQRT3 = Math.sqrt(3);
// ここから下の 2 つは OpenCV に無い（polish の説明を参照）
const POLISH_MAX_ITERATION = 20;
const POLISH_SQUARED_TOLERANCE = 1e-30;

// [e_a]×
const SKEW = [
  [0, 0, 0, 0, 0, -1, 0, 1, 0],
  [0, 0, 1, 0, 0, 0, -1, 0, 0],
  [0, -1, 0, 1, 0, 0, 0, 0, 0],
];

function matmul3(A, B) {
  const C = new Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    C[i * 3 + j] = A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j];
  }
  return C;
}

// ½([e_a]×[e_b]× + [e_b]×[e_a]×)
function symmetricProduct(a, b) {
  const P = matmul3(SKEW[a], SKEW[b]), Q = matmul3(SKEW[b], SKEW[a]);
  return P.map((x, k) => 0.5 * (x + Q[k]));
}

// exp([w]×)（ロドリゲスの式）
function rodrigues(w) {
  const th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
  const th = Math.sqrt(th2);
  // sin(θ)/θ と (1 − cos θ)/θ²。θ が小さいときは級数で
  const A = th < 1e-4 ? 1 - th2 / 6 : Math.sin(th) / th;
  const B = th < 1e-4 ? 0.5 - th2 / 24 : (1 - Math.cos(th)) / th2;
  const K = [0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0];
  const K2 = matmul3(K, K);
  return [1, 0, 0, 0, 1, 0, 0, 0, 1].map((x, k) => x + A * K[k] + B * K2[k]);
}

// ---- 小さな線形代数（行優先の平坦な配列） ----

// 対称行列の固有分解（巡回 Jacobi 法）。固有値の絶対値の降順に並べる（OpenCV の SVD の並びに合わせる）。
// 戻り値：{ values: [n], vectors: [n][n]（vectors[k] が k 番目の固有ベクトル） }
export function symmetricEigen(A, n) {
  const a = Float64Array.from(A);
  const v = new Float64Array(n * n);
  for (let i = 0; i < n; i++) v[i * n + i] = 1;
  for (let sweep = 0; sweep < 100; sweep++) {
    let changed = false;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q];
        if (apq === 0) continue;
        const app = a[p * n + p], aqq = a[q * n + q];
        // 対角成分に比べて無視できる大きさなら 0 にする（Numerical Recipes の jacobi と同じ判定）
        if (sweep > 3 && Math.abs(app) + 100 * Math.abs(apq) === Math.abs(app)
            && Math.abs(aqq) + 100 * Math.abs(apq) === Math.abs(aqq)) {
          a[p * n + q] = a[q * n + p] = 0;
          continue;
        }
        changed = true;
        const theta = (aqq - app) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {           // 列 p, q
          const akp = a[k * n + p], akq = a[k * n + q];
          a[k * n + p] = c * akp - s * akq;
          a[k * n + q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {           // 行 p, q
          const apk = a[p * n + k], aqk = a[q * n + k];
          a[p * n + k] = c * apk - s * aqk;
          a[q * n + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k * n + p], vkq = v[k * n + q];
          v[k * n + p] = c * vkp - s * vkq;
          v[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
    if (!changed) break;
  }
  const order = [...Array(n).keys()].sort((i, j) => Math.abs(a[j * n + j]) - Math.abs(a[i * n + i]));
  return {
    values: order.map(i => Math.abs(a[i * n + i])),
    vectors: order.map(i => Array.from({ length: n }, (_, k) => v[k * n + i])),
  };
}

function det3(r) {
  return r[0] * (r[4] * r[8] - r[5] * r[7]) - r[1] * (r[3] * r[8] - r[5] * r[6]) + r[2] * (r[3] * r[7] - r[4] * r[6]);
}

function inv3(m) {
  const d = det3(m);
  return [
    (m[4] * m[8] - m[5] * m[7]) / d, (m[2] * m[7] - m[1] * m[8]) / d, (m[1] * m[5] - m[2] * m[4]) / d,
    (m[5] * m[6] - m[3] * m[8]) / d, (m[0] * m[8] - m[2] * m[6]) / d, (m[2] * m[3] - m[0] * m[5]) / d,
    (m[3] * m[7] - m[4] * m[6]) / d, (m[1] * m[6] - m[0] * m[7]) / d, (m[0] * m[4] - m[1] * m[3]) / d,
  ];
}

// 9×9 行列とベクトルの積
function mul99v(M, x) {
  const y = new Array(9).fill(0);
  for (let i = 0; i < 9; i++) { let s = 0; for (let j = 0; j < 9; j++) s += M[i * 9 + j] * x[j]; y[i] = s; }
  return y;
}

function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }

// 3×3 行列（行優先 9 要素）に最も近い回転行列。trace(Rᵀ M) を最大にする回転を
// 四元数の 4×4 対称行列の最大固有ベクトルとして求める（Horn 1987、Bar-Itzhack 2000）。
// SVD で U·diag(1, 1, det(UVᵀ))·Vᵀ とするのと同じ解で、階数が落ちた行列でも安定する。
export function nearestRotationMatrix(m) {
  const [m00, m01, m02, m10, m11, m12, m20, m21, m22] = m;
  const N = [
    m00 + m11 + m22, m21 - m12,        m02 - m20,        m10 - m01,
    m21 - m12,       m00 - m11 - m22,  m01 + m10,        m02 + m20,
    m02 - m20,       m01 + m10,       -m00 + m11 - m22,  m12 + m21,
    m10 - m01,       m02 + m20,        m12 + m21,       -m00 - m11 + m22,
  ];
  // 最大の固有値（符号つき）の固有ベクトル
  const e = symmetricEigenSigned(N, 4);
  const [w, x, y, z] = e;
  return [
    w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z,
  ];
}

// 符号つきで最大の固有値に対応する単位固有ベクトル
function symmetricEigenSigned(A, n) {
  const shift = A.reduce((s, x) => s + Math.abs(x), 0) + 1;   // 正定値にずらして、絶対値の順 = 符号つきの順にする
  const B = A.slice();
  for (let i = 0; i < n; i++) B[i * n + i] += shift;
  const { vectors } = symmetricEigen(B, n);
  const q = vectors[0];
  const norm = Math.sqrt(dot(q, q));
  return q.map(x => x / norm);
}

function orthogonalityError(a) {
  const n1 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
  const n2 = a[3] * a[3] + a[4] * a[4] + a[5] * a[5];
  const n3 = a[6] * a[6] + a[7] * a[7] + a[8] * a[8];
  const d12 = a[0] * a[3] + a[1] * a[4] + a[2] * a[5];
  const d13 = a[0] * a[6] + a[1] * a[7] + a[2] * a[8];
  const d23 = a[3] * a[6] + a[4] * a[7] + a[5] * a[8];
  return (n1 - 1) ** 2 + (n2 - 1) ** 2 + (n3 - 1) ** 2 + 2 * (d12 * d12 + d13 * d13 + d23 * d23);
}

// ---- SQPnP 本体 ----

class PoseSolver {
  constructor(objectPoints, imagePoints) {
    this.obj = objectPoints;
    this.computeOmega(objectPoints, imagePoints);
    this.solutions = [];
  }

  computeOmega(obj, img) {
    const n = obj.length;
    const om = new Array(81).fill(0);
    const qa = new Array(27).fill(0);          // 3×9
    let sx = 0, sy = 0, sqSum = 0;
    const mean = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      const [x, y] = img[i];
      const [X, Y, Z] = obj[i];
      sx += x; sy += y;
      mean[0] += X; mean[1] += Y; mean[2] += Z;
      const sq = x * x + y * y;
      sqSum += sq;
      const X2 = X * X, XY = X * Y, XZ = X * Z, Y2 = Y * Y, YZ = Y * Z, Z2 = Z * Z;
      om[0 * 9 + 0] += X2; om[0 * 9 + 1] += XY; om[0 * 9 + 2] += XZ;
      om[1 * 9 + 1] += Y2; om[1 * 9 + 2] += YZ; om[2 * 9 + 2] += Z2;
      om[0 * 9 + 6] += -x * X2; om[0 * 9 + 7] += -x * XY; om[0 * 9 + 8] += -x * XZ;
      om[1 * 9 + 7] += -x * Y2; om[1 * 9 + 8] += -x * YZ; om[2 * 9 + 8] += -x * Z2;
      om[3 * 9 + 6] += -y * X2; om[3 * 9 + 7] += -y * XY; om[3 * 9 + 8] += -y * XZ;
      om[4 * 9 + 7] += -y * Y2; om[4 * 9 + 8] += -y * YZ; om[5 * 9 + 8] += -y * Z2;
      om[6 * 9 + 6] += sq * X2; om[6 * 9 + 7] += sq * XY; om[6 * 9 + 8] += sq * XZ;
      om[7 * 9 + 7] += sq * Y2; om[7 * 9 + 8] += sq * YZ; om[8 * 9 + 8] += sq * Z2;
      qa[0 * 9 + 0] += X; qa[0 * 9 + 1] += Y; qa[0 * 9 + 2] += Z;
      qa[0 * 9 + 6] += -x * X; qa[0 * 9 + 7] += -x * Y; qa[0 * 9 + 8] += -x * Z;
      qa[1 * 9 + 6] += -y * X; qa[1 * 9 + 7] += -y * Y; qa[1 * 9 + 8] += -y * Z;
      qa[2 * 9 + 6] += sq * X; qa[2 * 9 + 7] += sq * Y; qa[2 * 9 + 8] += sq * Z;
    }
    qa[1 * 9 + 3] = qa[0]; qa[1 * 9 + 4] = qa[1]; qa[1 * 9 + 5] = qa[2];
    qa[2 * 9 + 0] = qa[6]; qa[2 * 9 + 1] = qa[7]; qa[2 * 9 + 2] = qa[8];
    qa[2 * 9 + 3] = qa[1 * 9 + 6]; qa[2 * 9 + 4] = qa[1 * 9 + 7]; qa[2 * 9 + 5] = qa[1 * 9 + 8];

    om[1 * 9 + 6] = om[0 * 9 + 7]; om[2 * 9 + 6] = om[0 * 9 + 8]; om[2 * 9 + 7] = om[1 * 9 + 8];
    om[4 * 9 + 6] = om[3 * 9 + 7]; om[5 * 9 + 6] = om[3 * 9 + 8]; om[5 * 9 + 7] = om[4 * 9 + 8];
    om[7 * 9 + 6] = om[6 * 9 + 7]; om[8 * 9 + 6] = om[6 * 9 + 8]; om[8 * 9 + 7] = om[7 * 9 + 8];
    om[3 * 9 + 3] = om[0]; om[3 * 9 + 4] = om[1]; om[3 * 9 + 5] = om[2];
    om[4 * 9 + 4] = om[1 * 9 + 1]; om[4 * 9 + 5] = om[1 * 9 + 2];
    om[5 * 9 + 5] = om[2 * 9 + 2];
    for (let r = 0; r < 9; r++) for (let c = 0; c < r; c++) om[r * 9 + c] = om[c * 9 + r];

    const Q = [n, 0, -sx, 0, n, -sy, -sx, -sy, sqSum];
    const detQ = n * (n * sqSum - sy * sy - sx * sx);
    if (detQ / (n * n * n) < POINT_VARIANCE_THRESHOLD) throw new Error('SQPnP: 像点の広がりが小さすぎる');
    const Qinv = inv3(Q);
    const P = new Array(27).fill(0);          // P = -Q⁻¹ · qa（3×9）
    for (let i = 0; i < 3; i++) for (let j = 0; j < 9; j++) {
      let s = 0; for (let k = 0; k < 3; k++) s += Qinv[i * 3 + k] * qa[k * 9 + j];
      P[i * 9 + j] = -s;
    }
    for (let i = 0; i < 9; i++) for (let j = 0; j < 9; j++) {   // Ω += qaᵀ · P
      let s = 0; for (let k = 0; k < 3; k++) s += qa[k * 9 + i] * P[k * 9 + j];
      om[i * 9 + j] += s;
    }
    for (let r = 0; r < 9; r++) for (let c = 0; c < r; c++) {   // 丸めによる非対称を消す
      const m = 0.5 * (om[r * 9 + c] + om[c * 9 + r]); om[r * 9 + c] = om[c * 9 + r] = m;
    }
    this.omega = om;
    this.P = P;
    this.pointMean = mean.map(m => m / n);

    const { values, vectors } = symmetricEigen(om, 9);
    this.s = values;
    this.u = vectors;                          // u[k] が k 番目（降順）の固有ベクトル
    let nul = -1;
    while (nul < 8 && values[7 - nul] < RANK_TOLERANCE) nul++;
    nul++;
    if (nul > 6) throw new Error('SQPnP: Ω の零空間が大きすぎる');
    this.numNullVectors = nul;
  }

  translation(r) {
    const t = [0, 0, 0];
    for (let i = 0; i < 3; i++) { let s = 0; for (let j = 0; j < 9; j++) s += this.P[i * 9 + j] * r[j]; t[i] = s; }
    return t;
  }

  positiveDepth(r, t) {
    const m = this.pointMean;
    return r[6] * m[0] + r[7] * m[1] + r[8] * m[2] + t[2] > 0;
  }

  positiveMajorityDepths(r, t) {
    let pos = 0, neg = 0;
    for (const [X, Y, Z] of this.obj) {
      if (r[6] * X + r[7] * Y + r[8] * Z + t[2] > 0) pos++; else neg++;
    }
    return pos >= neg;
  }

  checkSolution(sol) {
    if (!(this.positiveDepth(sol.r, sol.t) || this.positiveMajorityDepths(sol.r, sol.t))) return;
    sol.sqError = dot(mul99v(this.omega, sol.r), sol.r);
    if (Math.abs(this.minError - sol.sqError) > EQUAL_SQUARED_ERRORS_DIFF) {
      if (this.minError > sol.sqError) {
        this.minError = sol.sqError;
        this.solutions = [sol];
      }
    } else {
      let found = false;
      for (let i = 0; i < this.solutions.length; i++) {
        const d = this.solutions[i].r.reduce((s, x, k) => s + (x - sol.r[k]) ** 2, 0);
        if (d < EQUAL_VECTORS_SQUARED_DIFF) {
          if (this.solutions[i].sqError > sol.sqError) this.solutions[i] = sol;
          found = true;
          break;
        }
      }
      if (!found) this.solutions.push(sol);
      if (this.minError > sol.sqError) this.minError = sol.sqError;
    }
  }

  // SQP の 1 ステップ：制約（行ベクトルが単位長・互いに直交）の 1 次近似を満たしつつ、rᵀΩr を下げる
  sqpStep(r) {
    const r1 = r.slice(0, 3), r2 = r.slice(3, 6), r3 = r.slice(6, 9);
    const z3 = [0, 0, 0];
    // 制約のヤコビ行列 J（6×9）。並びは OpenCV と同じ：|r1|², |r2|², |r3|², r1·r2, r2·r3, r1·r3
    const J = [
      [...r1.map(x => 2 * x), ...z3, ...z3],
      [...z3, ...r2.map(x => 2 * x), ...z3],
      [...z3, ...z3, ...r3.map(x => 2 * x)],
      [...r2, ...r1, ...z3],
      [...z3, ...r3, ...r2],
      [...r3, ...z3, ...r1],
    ];
    const g = [1 - dot(r1, r1), 1 - dot(r2, r2), 1 - dot(r3, r3), -dot(r1, r2), -dot(r2, r3), -dot(r1, r3)];
    // 行空間の成分：δ_row = Jᵀ (J Jᵀ)⁻¹ g（J δ = g の最小ノルム解。OpenCV の H·x と同じもの）
    const JJt = [];
    for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) JJt.push(dot(J[i], J[j]));
    const lam = solveSpd(JJt, g, 6);
    const delta = new Array(9).fill(0);
    for (let i = 0; i < 6; i++) for (let k = 0; k < 9; k++) delta[k] += J[i][k] * lam[i];
    // 零空間の正規直交基底 N（9×3）：射影 I − Jᵀ(JJᵀ)⁻¹J の列を、ノルムの大きい順に直交化する
    const Pn = new Array(81).fill(0);
    for (let c = 0; c < 9; c++) {
      const ec = new Array(6); for (let i = 0; i < 6; i++) ec[i] = J[i][c];
      const w = solveSpd(JJt, ec, 6);
      for (let k = 0; k < 9; k++) {
        let s = 0; for (let i = 0; i < 6; i++) s += J[i][k] * w[i];
        Pn[k * 9 + c] = (k === c ? 1 : 0) - s;
      }
    }
    const N = [];
    const cols = [...Array(9).keys()].map(c => Array.from({ length: 9 }, (_, k) => Pn[k * 9 + c]));
    for (let b = 0; b < 3; b++) {
      let best = -1, bestNorm = -1;
      for (let c = 0; c < 9; c++) {
        const nc = Math.sqrt(dot(cols[c], cols[c]));
        if (nc > bestNorm) { bestNorm = nc; best = c; }
      }
      const v = cols[best].map(x => x / bestNorm);
      N.push(v);
      for (let c = 0; c < 9; c++) {
        const p = dot(cols[c], v);
        for (let k = 0; k < 9; k++) cols[c][k] -= p * v[k];
      }
    }
    // 零空間の成分：y = −(Nᵀ Ω N)⁻¹ Nᵀ Ω (δ + r)
    const ON = N.map(v => mul99v(this.omega, v));             // Ω n_b
    const W = [];
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) W.push(dot(N[a], ON[b]));
    const dr = delta.map((x, k) => x + r[k]);
    const rhs = ON.map(on => -dot(on, dr));                    // Nᵀ Ω は対称なので (Ω n_b)·(δ + r)
    const y = solveSpd(W, rhs, 3);
    for (let b = 0; b < 3; b++) for (let k = 0; k < 9; k++) delta[k] += N[b][k] * y[b];
    return delta;
  }

  runSQP(r0) {
    let r = r0.slice();
    let dsq = Infinity, step = 0;
    while (dsq > SQP_SQUARED_TOLERANCE && step++ < SQP_MAX_ITERATION) {
      const d = this.sqpStep(r);
      for (let k = 0; k < 9; k++) r[k] += d[k];
      dsq = dot(d, d);
    }
    let detR = det3(r);
    if (detR < 0) { r = r.map(x => -x); detR = -detR; }
    if (detR > SQP_DET_THRESHOLD) r = nearestRotationMatrix(r);
    return { r };
  }

  // 回転の多様体の上のニュートン法で、f(R) = vec(R)ᵀ Ω vec(R) の極小まで収束させる。
  // SQP の反復は終盤で 1 次収束しかしないため、OpenCV の打ち切り（δ² < 1e-10）では
  // 並進に最大 1.7 mm の誤差が残る（2026-12-23、実データ 745 手で確認）。2 実装の答えを
  // 丸め誤差の範囲で一致させるため、候補ごとにここで 2 次収束させる。
  polish(r0) {
    let R = nearestRotationMatrix(r0);
    let f = dot(mul99v(this.omega, R), R);
    for (let it = 0; it < POLISH_MAX_ITERATION; it++) {
      // R(ω) = exp([ω]×)·R。1 階の微分 D_a = vec([e_a]× R)、2 階の微分 S_ab = vec(½([e_a]×[e_b]× + [e_b]×[e_a]×) R)
      const D = [0, 1, 2].map(a => matmul3(SKEW[a], R));
      const OR = mul99v(this.omega, R);
      const g = D.map(d => 2 * dot(d, OR));
      const H = [];
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
        const S = matmul3(symmetricProduct(a, b), R);
        H.push(2 * (dot(D[a], mul99v(this.omega, D[b])) + dot(OR, S)));
      }
      const w = solveSpdOrNull(H, g.map(x => -x), 3);
      if (!w) break;                                   // 極小の近くでない（ヘッセ行列が正定値でない）
      const Rn = matmul3(rodrigues(w), R);
      const fn = dot(mul99v(this.omega, Rn), Rn);
      if (fn > f) break;                               // 丸め誤差の床に達した
      R = Rn; f = fn;
      if (dot(w, w) < POLISH_SQUARED_TOLERANCE) break;
    }
    return R;
  }

  tryCandidate(e) {
    const sol = this.runSQP(nearestRotationMatrix(e));
    sol.r = this.polish(sol.r);
    sol.t = this.translation(sol.r);
    this.checkSolution(sol);
  }

  solve() {
    this.minError = Number.MAX_VALUE;
    const numEigen = this.numNullVectors > 0 ? this.numNullVectors : 1;
    for (let i = 9 - numEigen; i < 9; i++) {
      const e = this.u[i].map(x => SQRT3 * x);
      if (orthogonalityError(e) < ORTHOGONALITY_SQUARED_ERROR_THRESHOLD) {
        const d = det3(e);
        const sol = { r: this.polish(e.map(x => d * x)) };
        sol.t = this.translation(sol.r);
        this.checkSolution(sol);
      } else {
        this.tryCandidate(e);
        this.tryCandidate(e.map(x => -x));
      }
    }
    let c = 1, index;
    while ((index = 9 - numEigen - c) > 0 && this.minError > 3 * this.s[index]) {
      const e = this.u[index];
      this.tryCandidate(e);
      this.tryCandidate(e.map(x => -x));
      c++;
    }
    return this.solutions;
  }
}

// 正定値対称行列の連立方程式（コレスキー分解）
function solveSpd(A, b, n) {
  const x = solveSpdOrNull(A, b, n);
  if (!x) throw new Error('SQPnP: 正定値でない行列');
  return x;
}

// 正定値でなければ null
function solveSpdOrNull(A, b, n) {
  const L = new Array(n * n).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i * n + j];
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      if (i === j && !(s > 0)) return null;
      L[i * n + j] = i === j ? Math.sqrt(s) : s / L[j * n + j];
    }
  }
  const y = new Array(n);
  for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i * n + k] * y[k]; y[i] = s / L[i * n + i]; }
  const x = new Array(n);
  for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i]; }
  return x;
}

/**
 * SQPnP で姿勢を解く。
 * @param {number[][]} objectPoints  物体点 [[X, Y, Z], ...]（n ≥ 3）
 * @param {number[][]} imagePoints   正規化した像点 [[x, y], ...]（カメラ行列は単位行列とみなす）
 * @returns {{R: number[], t: number[]} | null}  R は行優先 9 要素。解が無ければ null
 *          （OpenCV の solvePnP と同じく、誤差最小の解を返す）
 */
export function solveSqpnp(objectPoints, imagePoints) {
  if (objectPoints.length < 3 || objectPoints.length !== imagePoints.length) return null;
  let solver;
  try {
    solver = new PoseSolver(objectPoints, imagePoints);
  } catch {
    return null;
  }
  const sols = solver.solve();
  if (sols.length === 0) return null;
  return { R: sols[0].r, t: sols[0].t };
}

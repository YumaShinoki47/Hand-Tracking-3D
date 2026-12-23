// モデル入力（spec/handframe.md 第 5 節）。pipeline/core/model_input.py と対。

export const UNDISTORT_ITERATIONS = 20;

/**
 * 21 点の正規化座標 [xn, yn]。歪みを除き、左右の反転はしない（第 5.1 節）。
 * @returns {number[][]}
 */
export function normalizedLandmarks(hf) {
  const { fx, fy, cx, cy, dist } = hf.intrinsics;
  const [k1, k2, p1, p2, k3] = dist;
  const w = hf.width, h = hf.height;
  return hf.landmarks.map(p => {
    const u = p.x * w - 0.5;
    const v = p.y * h - 0.5;
    const x0 = (u - cx) / fx;
    const y0 = (v - cy) / fy;
    let x = x0, y = y0;
    for (let i = 0; i < UNDISTORT_ITERATIONS; i++) {
      const r2 = x * x + y * y;
      const radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
      const dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
      const dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
      x = (x0 - dx) / radial;
      y = (y0 - dy) / radial;
    }
    return [x, y];
  });
}

/**
 * 42 次元 [xn_0, yn_0, ..., xn_20, yn_20]。左手は xn の符号を反転する（第 5.2 節）。
 * @returns {number[]}
 */
export function modelInput(hf) {
  const sign = hf.handedness === 'Left' ? -1 : 1;
  const vec = [];
  for (const [xn, yn] of normalizedLandmarks(hf)) vec.push(sign * xn, yn);
  return vec;
}

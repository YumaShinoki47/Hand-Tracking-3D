// 3 次元位置（spec/handframe.md 第 6 節）。pipeline/core/geometry.py と対。
//
// Z_pnp（第 6.3 節）は幾何的なベースラインと共用する。core/depth/geometric.js は geometricWristDepth（第 6.6 節）を呼ぶこと。

import { normalizedLandmarks } from './modelInput.js';
import { solveSqpnp } from './sqpnp.js';

export const PALM = [0, 5, 9, 13, 17];
export const HAND_LENGTH_PATH = [0, 9, 10, 11, 12];       // 手首 → 中指の付け根 → 第 2 関節 → 第 1 関節 → 指先
export const POPULATION_HAND_LENGTH_MM = 178.0;           // B2（男女込みの母集団平均）
export const SEX_HAND_LENGTH_MM = { male: 183.4, female: 169.3 };   // B2′

/**
 * 平均的な手としての姿勢（第 6.3 節）。
 * @returns {{R: number[], t: number[], points: number[][]} | null}
 *   R は行優先 9 要素、points は R·worldLandmarks + t［mm］。
 *   worldLandmarks が null、解が無い、または手首の深度が 0 以下なら null。
 */
export function meanHandPose(hf) {
  if (hf.worldLandmarks === null) return null;
  const obj = hf.worldLandmarks.map(p => [p.x, p.y, p.z]);
  const sol = solveSqpnp(obj, normalizedLandmarks(hf));
  if (!sol) return null;
  const { R, t } = sol;
  const points = obj.map(([X, Y, Z]) => [0, 1, 2].map(i => R[i * 3] * X + R[i * 3 + 1] * Y + R[i * 3 + 2] * Z + t[i]));
  if (!(points[0][2] > 0)) return null;
  return { R, t, points };
}

/** 平均的な手を仮定した手首の深度［mm］。求まらなければ null。 */
export function zPnp(hf) {
  const pose = meanHandPose(hf);
  return pose === null ? null : pose.points[0][2];
}

/** MediaPipe の手長 L_mp［mm］（第 6.6 節）。worldLandmarks の骨の長さの和 0→9→10→11→12。null なら null。 */
export function handLengthMp(hf) {
  const wl = hf.worldLandmarks;
  if (wl === null) return null;
  let total = 0;
  for (let k = 0; k + 1 < HAND_LENGTH_PATH.length; k++) {
    const a = wl[HAND_LENGTH_PATH[k]], b = wl[HAND_LENGTH_PATH[k + 1]];
    const dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
    total += Math.sqrt(dx * dx + dy * dy + dz * dz);
  }
  return total;
}

/** 幾何的な手首深度（第 6.6 節）。Z_pnp × L / L_mp。assumedLengthMm が null なら Z_pnp（B2₀）。 */
export function geometricWristDepth(hf, assumedLengthMm = null) {
  const z = zPnp(hf);
  if (z === null || assumedLengthMm === null) return z;
  return z * assumedLengthMm / handLengthMp(hf);
}

/**
 * カメラ座標の 21 点（第 6.1・6.2 節）。
 * @returns {{positions: (number[] | null)[], valid: boolean[]}}  無効な点は null（NaN を使わない）
 */
export function positions3d(hf, de) {
  const xy = normalizedLandmarks(hf);
  let z;
  if (de.perLandmarkDepthMm !== null) {
    z = de.perLandmarkDepthMm.slice();
  } else {
    const pose = meanHandPose(hf);
    if (pose === null) return { positions: Array(21).fill(null), valid: Array(21).fill(false) };
    const s = de.wristDepthMm / pose.points[0][2];
    z = pose.points.map(p => s * p[2]);
  }
  const positions = [], valid = [];
  for (let i = 0; i < 21; i++) {
    if (de.valid[i] && z[i] > 0) {
      positions.push([xy[i][0] * z[i], xy[i][1] * z[i], z[i]]);
      valid.push(true);
    } else {
      positions.push(null);
      valid.push(false);
    }
  }
  return { positions, valid };
}

/** 手のひら中心（第 6.5 節）。landmarks の正規化座標（0〜1）の 5 点平均。 */
export function palmCenter2d(hf) {
  const lm = hf.landmarks;
  let x = 0, y = 0;
  for (const i of PALM) { x += lm[i].x; y += lm[i].y; }
  return [x / 5, y / 5];
}

/** 手のひら中心（第 6.5 節）。5 点のうち 1 つでも無効なら null。 */
export function palmCenter3d(positions, valid) {
  if (!PALM.every(i => valid[i])) return null;
  const c = [0, 0, 0];
  for (const i of PALM) for (let k = 0; k < 3; k++) c[k] += positions[i][k];
  return c.map(v => v / 5);
}

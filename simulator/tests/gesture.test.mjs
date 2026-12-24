// ui/gesture.js：グー・パーの判定。リポジトリの根で：node simulator/tests/gesture.test.mjs
//
// 手は合成する（worldLandmarks、mm）。手首が原点、指は −y（上）へ、手のひらは +z を向く。

import { check, finish } from './check.mjs';
import { GESTURE, FIST_SUBTYPE, GestureRecognizer, fingerStates, classify, thumbExtentMm, thumbBendCos, selectHandsByLabel } from '../ui/gesture.js';
import { SUCK_EXTENT_MM, DISPENSE_BEND_COS } from '../ui/pipette.js';

const v = (x, y, z) => ({ x, y, z });
const MCP = { 5: v(20, -90, 0), 9: v(0, -95, 0), 13: v(-18, -90, 0), 17: v(-34, -80, 0) };
const add = (p, x, y, z) => v(p.x + x, p.y + y, p.z + z);

/** 指 4 本は extended で伸ばす・曲げる。thumb は 'out'（伸ばす）/ 'folded'（握る）/ 'bent'（IP を強く曲げる） */
function hand({ extended, thumb }) {
  const w = Array(21);
  w[0] = v(0, 0, 0);
  w[1] = v(20, -15, 0);
  w[2] = v(40, -30, 0);
  if (thumb === 'out') { w[3] = v(68, -42, 0); w[4] = v(95, -50, 0); }
  else if (thumb === 'folded') { w[3] = v(30, -55, 15); w[4] = v(15, -70, 25); }
  else { w[3] = v(30, -55, 15); w[4] = v(35, -50, 40); }
  for (const m of [5, 9, 13, 17]) {
    w[m] = MCP[m];
    if (extended) { w[m + 1] = add(w[m], 0, -40, 0); w[m + 2] = add(w[m + 1], 0, -25, 0); w[m + 3] = add(w[m + 2], 0, -22, 0); }
    else { w[m + 1] = add(w[m], 0, -30, 15); w[m + 2] = add(w[m + 1], 0, 5, 20); w[m + 3] = add(w[m + 2], 0, 15, 5); }
  }
  return w;
}

/** 回転（オイラー角、ラジアン）・拡大・平行移動。手の向きと大きさに依らないことを確かめる */
function transform(w, [a, b, c], s, t = [0, 0, 0]) {
  const [ca, sa, cb, sb, cc, sc] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b), Math.cos(c), Math.sin(c)];
  return w.map(({ x, y, z }) => {
    let [X, Y, Z] = [x, y * ca - z * sa, y * sa + z * ca];
    [X, Z] = [X * cb + Z * sb, -X * sb + Z * cb];
    [X, Y] = [X * cc - Y * sc, X * sc + Y * cc];
    return v(s * X + t[0], s * Y + t[1], s * Z + t[2]);
  });
}

const OPEN = hand({ extended: true, thumb: 'out' });
const FIST = hand({ extended: false, thumb: 'folded' });
const THUMB_UP = hand({ extended: false, thumb: 'out' });
const PRESS = hand({ extended: false, thumb: 'bent' });

check('パー：5 本伸び → OPEN', classify(fingerStates(OPEN)) === GESTURE.OPEN, `伸び ${fingerStates(OPEN).extendedCount} 本`);
check('グー：0 本 → FIST', classify(fingerStates(FIST)) === GESTURE.FIST, `伸び ${fingerStates(FIST).extendedCount} 本`);
check('親指だけ立てたグー：1 本 → FIST', classify(fingerStates(THUMB_UP)) === GESTURE.FIST && fingerStates(THUMB_UP).thumb);
const two = hand({ extended: false, thumb: 'out' });
for (const m of [5]) { two[m + 1] = add(two[m], 0, -40, 0); two[m + 2] = add(two[m + 1], 0, -25, 0); two[m + 3] = add(two[m + 2], 0, -22, 0); }
check('2 本伸び → NONE（掴みも離しもしない）', classify(fingerStates(two)) === GESTURE.NONE);

// 向き・大きさ・位置に依らない（比で判定しているため。worldLandmarks の単位 m → mm にも依らない）
const poses = [[0.3, -0.5, 1.2], [-1.0, 0.8, -2.5], [1.4, 0.2, 0.7], [Math.PI / 2, 0, 0]];
for (const [name, w, want] of [['パー', OPEN, GESTURE.OPEN], ['グー', FIST, GESTURE.FIST], ['親指グー', THUMB_UP, GESTURE.FIST]]) {
  const ok = poses.every(r => [0.7, 1.3, 0.001].every(s => classify(fingerStates(transform(w, r, s, [5, -3, 400]))) === want));
  check(`${name}：回転 4 通り × 大きさ 3 通り（0.001 倍 = m 単位を含む）で同じ判定`, ok);
}

// ピペットの押し子
check(`親指を伸ばす：親指の先と手のひら中心の距離 > ${SUCK_EXTENT_MM} mm（吸う）`, thumbExtentMm(THUMB_UP) > SUCK_EXTENT_MM, `${thumbExtentMm(THUMB_UP).toFixed(0)} mm`);
check(`握った親指：距離 ≤ ${SUCK_EXTENT_MM} mm（吸わない）`, thumbExtentMm(FIST) <= SUCK_EXTENT_MM, `${thumbExtentMm(FIST).toFixed(0)} mm`);
check(`親指の IP を曲げる：cos < ${DISPENSE_BEND_COS}（出す）`, thumbBendCos(PRESS) < DISPENSE_BEND_COS, thumbBendCos(PRESS).toFixed(2));
check(`伸ばした親指：cos ≥ ${DISPENSE_BEND_COS}`, thumbBendCos(THUMB_UP) >= DISPENSE_BEND_COS, thumbBendCos(THUMB_UP).toFixed(2));

// ヒステリシス：ラベルごと、フレームごとに 1 回
const hf = (label, w) => ({ handedness: label, handednessScore: 0.9, worldLandmarks: w, landmarks: [] });
const run = seq => {
  const g = new GestureRecognizer();
  return seq.map(f => g.update(new Map(f.map(([l, w]) => [l, hf(l, w)]))));
};
{
  const out = run([[['Right', OPEN]], [['Right', OPEN]], [['Right', FIST]], [['Right', FIST]], [['Right', OPEN]]]);
  const types = out.map(m => m.get('Right').type);
  check('1 フレームだけのグーは確定しない（3 フレームの多数決）', types.join(',') === 'OPEN,OPEN,OPEN,FIST,FIST', types.join(' → '));
}
{
  // 左右の履歴は別々。左がグーを続けても、右の 1 フレームのグーは確定しない
  const out = run([[['Left', FIST], ['Right', OPEN]], [['Left', FIST], ['Right', OPEN]], [['Left', FIST], ['Right', FIST]]]);
  check('履歴はラベルごと', out[2].get('Left').type === GESTURE.FIST && out[2].get('Right').type === GESTURE.OPEN);
}
{
  // 消えたラベルの履歴は捨てる：パーを 2 回見たあと消え、戻ってすぐのグーはそのまま出る（古いパーに引かれない）
  const out = run([[['Right', OPEN]], [['Right', OPEN]], [], [['Right', FIST]]]);
  check('画面から消えたら履歴を捨てる', out[3].get('Right').type === GESTURE.FIST);
}
{
  const out = run([[['Right', THUMB_UP]], [['Right', THUMB_UP]]]);
  check('親指だけ立てたグーの細分は THUMB_UP', out[1].get('Right').fistSubType === FIST_SUBTYPE.THUMB_UP);
  const out2 = run([[['Right', FIST]]]);
  check('握ったグーの細分は FULL', out2[0].get('Right').fistSubType === FIST_SUBTYPE.FULL);
}
{
  const g = new GestureRecognizer();
  const r = g.update(new Map([['Right', hf('Right', null)]])).get('Right');
  check('worldLandmarks が null なら NONE', r.type === GESTURE.NONE && r.thumbExtentMm === null);
}

// 同じラベルの手が 2 つ：前のフレームの手のひらに近いほう
{
  const a = { handedness: 'Right', handednessScore: 0.95, p: [0.2, 0.5] };
  const b = { handedness: 'Right', handednessScore: 0.70, p: [0.7, 0.5] };
  const palmOf = f => f.p;
  check('同じラベルが 2 つ：前の手のひらに近いほうを採る', selectHandsByLabel([a, b], new Map([['Right', [0.68, 0.52]]]), palmOf).get('Right') === b);
  check('前が無ければ信頼度の高いほう', selectHandsByLabel([a, b], new Map(), palmOf).get('Right') === a);
  const l = { handedness: 'Left', handednessScore: 0.9, p: [0.5, 0.5] };
  const m = selectHandsByLabel([l, a], new Map(), palmOf);
  check('ラベルが違えば両方', m.get('Left') === l && m.get('Right') === a && m.size === 2);
}

finish('gesture');

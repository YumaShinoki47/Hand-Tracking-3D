// ui/protocol.js の全数テスト（16 状態）。リポジトリの根で：node simulator/tests/protocol.test.mjs
//
// 期待値は判定木の規則を写したものではなく、状態ごとに「次にやるべきこと」を手で書いた表。

import { deriveStep } from '../ui/protocol.js';

// 蓋 A 開, 蓋 B 開, 液あり, ピペットを持つ → 工程, 段階, 想定外か, 理由
const TABLE = [
  ['0000', 1, null, false, '初期状態'],
  ['0001', 1, null, true, 'A を開ける前にピペットを取った'],
  ['0010', 4, null, false, '液が入ったままピペットを置いた（A は閉じた）。置いてもよい'],
  ['0011', 4, null, false, '吸って A を閉じた'],
  ['0100', 6, null, false, '出してピペットを戻した'],
  ['0101', 5, 'return', false, '出した。ピペットを戻す'],
  ['0110', 5, 'dispense', false, '液が入ったままピペットを置いて B を開けた。置いてもよい'],
  ['0111', 5, 'dispense', false, 'B を開けた。出す'],
  ['1000', 2, null, false, 'A を開けた'],
  ['1001', 2, null, false, 'ピペットを取った。吸う'],
  ['1010', 3, null, false, '吸ったあとピペットを置いた。置いてもよい'],
  ['1011', 3, null, false, '吸った。A を閉じる'],
  ['1100', 'error', null, true, '両方開いている'],
  ['1101', 'error', null, true, '両方開いている'],
  ['1110', 'error', null, true, '両方開いている（蓋 B の規則に先に捕まってはいけない）'],
  ['1111', 'error', null, true, '両方開いている（蓋 B の規則に先に捕まってはいけない）'],
];

let failed = 0;
for (const [key, step, phase, unexpected, why] of TABLE) {
  const [lidAOpen, lidBOpen, liquid, pipetteHeld] = [...key].map(c => c === '1');
  const got = deriveStep({ lidAOpen, lidBOpen, liquid, pipetteHeld });
  const ok = got.step === step && got.phase === phase && got.unexpected === unexpected;
  if (!ok) failed += 1;
  console.log(`  ${ok ? 'ok  ' : 'FAIL'}  ${key}  期待 ${step}/${phase}/${unexpected}  実際 ${got.step}/${got.phase}/${got.unexpected}  （${why}）`);
}

// 正しい手順を 1 周たどり、工程が 1 → 6 → 1 と進むこと
const cycle = [
  ['0000', 1], ['1000', 2], ['1001', 2], ['1011', 3], ['0011', 4], ['0111', 5], ['0101', 5], ['0100', 6], ['0000', 1],
];
const steps = cycle.map(([k]) => deriveStep(Object.fromEntries(['lidAOpen', 'lidBOpen', 'liquid', 'pipetteHeld'].map((n, i) => [n, k[i] === '1']))));
const cycleOk = steps.every((s, i) => s.step === cycle[i][1] && !s.unexpected);
if (!cycleOk) failed += 1;
console.log(`  ${cycleOk ? 'ok  ' : 'FAIL'}  1 周：${steps.map(s => s.step).join(' → ')}（想定外なし）`);

// 吸ったあとピペットを置いてから A を閉じる道（2026-12-25 の試験収録で実験者が自然にとった順序）
const cycle2 = [
  ['0000', 1], ['1000', 2], ['1001', 2], ['1011', 3], ['1010', 3], ['0010', 4], ['0110', 5], ['0111', 5], ['0101', 5], ['0100', 6], ['0000', 1],
];
const steps2 = cycle2.map(([k]) => deriveStep(Object.fromEntries(['lidAOpen', 'lidBOpen', 'liquid', 'pipetteHeld'].map((n, i) => [n, k[i] === '1']))));
const cycle2Ok = steps2.every((s, i) => s.step === cycle2[i][1] && !s.unexpected);
if (!cycle2Ok) failed += 1;
console.log(`  ${cycle2Ok ? 'ok  ' : 'FAIL'}  ピペットを置く道の 1 周：${steps2.map(s => s.step).join(' → ')}（想定外なし）`);

console.log(`\nprotocol：${TABLE.length + 2 - failed} / ${TABLE.length + 2} 件が通った`);
process.exit(failed ? 1 : 0);

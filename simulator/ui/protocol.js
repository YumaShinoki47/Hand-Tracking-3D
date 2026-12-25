// 工程の導出（層 6）。遷移の履歴を持たず、現在の状態だけから現在の工程を決める。リセットしても壊れない。
//
// 6 工程（2026-12-24、指示元と合意）。容器ごとに 開ける → 操作 → 閉じる を完結させる。
// **強制する規則は「2 つの容器を同時に開けない」だけ**（下の判定木の 'error'）。開いている時間を短くすることは、
// そこから導かれる望ましさで、規則としては強制しない（2026-12-25、指示元と合意）。
//   1 容器 A の蓋を開ける（左手）
//   2 ピペットを取り、A から吸う（右手）
//   3 容器 A の蓋を閉じる（左手）
//   4 容器 B の蓋を開ける（左手）
//   5 B へ出し、ピペットを置き場所へ戻す（右手）
//   6 容器 B の蓋を閉じる（左手）
//
// DOM を触らない。テストは simulator/tests/protocol.test.mjs（node で実行）。

/** 工程の表示文。phase は工程 5 の中の段階。 */
export const STEP_TEXT = {
  1: '容器 A の蓋を開ける',
  2: 'ピペットを取り、容器 A から吸う',
  3: '容器 A の蓋を閉じる',
  4: '容器 B の蓋を開ける',
  5: { dispense: '容器 B へ出す', return: 'ピペットを置き場所へ戻す' },
  6: '容器 B の蓋を閉じる',
  error: '蓋が 2 つとも開いています。片方を閉じてください',
};

// 正しい手順で通る状態（蓋 A 開, 蓋 B 開, 液あり, ピペットを持つ）。これ以外は「想定外」として記録する。
// 蓋 A を閉じるのとピペットを置くのは、B を開ける前に済んでいればよく、順序は問わない（1010 → 0010 → 0110 → 0111）。
// どちらの順でも 2 つの容器が同時に開くことはない。置かずに持ったまま進めてもよい。2026-12-25 の試験収録で、
// 実験者は 2 回とも自然に置いていた
const EXPECTED_PATH = new Set(['0000', '1000', '1001', '1011', '0011', '0111', '0101', '0100', '1010', '0010', '0110']);

/**
 * 現在の工程。
 * @param {{ lidAOpen: boolean, lidBOpen: boolean, liquid: boolean, pipetteHeld: boolean }} s
 *   lidXOpen：蓋が容器に載っていない（持っている、または置いてある）。liquid：ピペットに液が入っている
 * @returns {{ step: 1|2|3|4|5|6|'error', phase: 'dispense'|'return'|null, unexpected: boolean }}
 *   unexpected：正しい手順では通らない状態（例：A を開ける前にピペットを取った、液が入ったままピペットを置いた）。
 *   工程はその場合も「次にやるべきこと」に写す
 */
export function deriveStep({ lidAOpen, lidBOpen, liquid, pipetteHeld }) {
  const key = [lidAOpen, lidBOpen, liquid, pipetteHeld].map(b => (b ? '1' : '0')).join('');
  const unexpected = !EXPECTED_PATH.has(key);
  // 順序に意味がある。「両方開」を最初に判定しないと、蓋 B の規則に先に捕まる
  if (lidAOpen && lidBOpen) return { step: 'error', phase: null, unexpected };
  if (lidBOpen && liquid) return { step: 5, phase: 'dispense', unexpected };
  if (lidBOpen && pipetteHeld) return { step: 5, phase: 'return', unexpected };
  if (lidBOpen) return { step: 6, phase: null, unexpected };
  if (lidAOpen && liquid) return { step: 3, phase: null, unexpected };
  if (lidAOpen) return { step: 2, phase: null, unexpected };
  if (liquid) return { step: 4, phase: null, unexpected };
  return { step: 1, phase: null, unexpected };
}

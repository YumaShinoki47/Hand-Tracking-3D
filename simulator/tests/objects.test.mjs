// ui/objects.js・ui/pipette.js：蓋とピペットの把持、液の移動、工程の導出までを通す。
// リポジトリの根で：node simulator/tests/objects.test.mjs

import { readFileSync } from 'node:fs';
import { check, near, finish } from './check.mjs';
import { intrinsicsFromCalib } from '../core/handFrame.js';
import { buildScene } from '../ui/scene.js';
import { Workspace } from '../ui/objects.js';
import { GESTURE, FIST_SUBTYPE } from '../ui/gesture.js';
import { CAPACITY, Plunger, transfer, REFERENCE_HAND_LENGTH_MM, MIN_HAND_LENGTH_SAMPLES } from '../ui/pipette.js';
import { deriveStep } from '../ui/protocol.js';

const K = intrinsicsFromCalib(JSON.parse(readFileSync(new URL('../../calib/webcam_intrinsics.json', import.meta.url))));
const layout = JSON.parse(readFileSync(new URL('../../layout/layout.json', import.meta.url), 'utf-8'));
const sc = buildScene(layout, K, 640, 480);
const A = sc.containers.find(c => c.id === 'A'), B = sc.containers.find(c => c.id === 'B');
const DT = 1 / 30;

const G = {
  // 親指の値は 2026-12-24 の実測の典型（立てる 50〜65 mm、握る 27 mm 以下）
  fist: { type: GESTURE.FIST, raw: GESTURE.FIST, fistSubType: FIST_SUBTYPE.FULL, thumbIndexMm: 20 },
  up: { type: GESTURE.FIST, raw: GESTURE.FIST, fistSubType: FIST_SUBTYPE.THUMB_UP, thumbIndexMm: 60 },
  mid: { type: GESTURE.FIST, raw: GESTURE.FIST, fistSubType: FIST_SUBTYPE.FULL, thumbIndexMm: 38 },
  open: { type: GESTURE.OPEN, raw: GESTURE.OPEN, fistSubType: null, thumbIndexMm: 70 },
  none: { type: GESTURE.NONE, raw: GESTURE.NONE, fistSubType: null, thumbIndexMm: 40 },
  // 手を開きかけたフレーム：ヒステリシスではまだグー、そのフレームの判定はパー、親指は下がっている
  opening: { type: GESTURE.FIST, raw: GESTURE.OPEN, fistSubType: null, thumbIndexMm: 20 },
};
/** 手のひらをどこに置けば、ピペットの先がその点に来るか（右手） */
const palmForTip = (p, label = 'Right') => {
  const s = label === 'Left' ? -1 : 1;
  return [p[0] - s * sc.pipette.tipOffsetPx[0] / 640, p[1] - sc.pipette.tipOffsetPx[1] / 480];
};
/** hands：{ Left: [palm, gesture], Right: [...] }。n フレーム続ける */
function step(ws, hands, n = 1) {
  let ev = [];
  for (let i = 0; i < n; i++) {
    const gestures = new Map(), palms = new Map();
    for (const [label, [palm, g]] of Object.entries(hands)) { gestures.set(label, g); palms.set(label, palm); }
    ev = ev.concat(ws.update(gestures, palms, DT));
  }
  return ev;
}
const stepOf = ws => { const d = deriveStep(ws.protocolInput()); return `${d.step}${d.phase ? '/' + d.phase : ''}${d.unexpected ? '!' : ''}`; };

// ---------------------------------------------------------------- 6 工程を正しくたどる
{
  const ws = new Workspace(sc);
  const trail = [stepOf(ws)];
  const rest = sc.lidRests;
  const total = () => ws.liquid.A + ws.liquid.B + ws.pipette.liquid;

  step(ws, { Left: [A.grab.center, G.fist] });                       // 1 蓋 A を掴む
  step(ws, { Left: [rest.A.grab.center, G.open] });                  //   置き場所に置く
  trail.push(stepOf(ws));
  check('蓋 A は置き場所に置かれた', ws.lids.A.placement === 'placed' && ws.lids.A.atRest);
  step(ws, { Right: [sc.pipette.rest.grab.center, G.fist] });        // 2 ピペットを取る
  trail.push(stepOf(ws));
  step(ws, { Right: [palmForTip(A.tip.center), G.fist] }, 5);         //   握ったまま先を A へ（空なので何も出ない）
  step(ws, { Right: [palmForTip(A.tip.center), G.up] }, 120);        //   親指を立てて A から吸う（4 秒）
  check('A から吸い切った（3 秒で満タン）', near(ws.pipette.liquid, CAPACITY, 1e-9) && near(ws.liquid.A, 0, 1e-9), `ピペット ${ws.pipette.liquid.toFixed(2)}`);
  check('液の総量は保たれる', near(total(), CAPACITY, 1e-9));
  trail.push(stepOf(ws));
  const away = [0.5, 0.3];                                           //   親指を立てたまま A から離れ、そこで握る
  step(ws, { Right: [away, G.up] });
  step(ws, { Right: [away, G.fist] }, 5);
  check('容器の外で親指を下げても液は出ない（こぼさない）', near(ws.pipette.liquid, CAPACITY, 1e-9) && ws.pipette.plunger === 'down');
  step(ws, { Left: [rest.A.grab.center, G.fist], Right: [away, G.fist] });   // 3 蓋 A を取る
  check('蓋 A の置き場所で掴むと蓋 A を取る（容器 B の蓋ではない）', ws.lids.A.placement === 'held' && ws.lids.B.placement === 'on');
  step(ws, { Left: [A.grab.center, G.open], Right: [away, G.fist] });        //   A に載せる
  trail.push(stepOf(ws));
  step(ws, { Left: [B.grab.center, G.fist], Right: [away, G.fist] });        // 4 蓋 B を取る
  step(ws, { Left: [rest.B.grab.center, G.open], Right: [away, G.fist] });
  trail.push(stepOf(ws));
  step(ws, { Right: [palmForTip(B.tip.center), G.fist] }, 120);      // 5 握ったまま B の上へ → 出す
  check('B へ出し切った', near(ws.pipette.liquid, 0, 1e-9) && near(ws.liquid.B, CAPACITY, 1e-9) && ws.pipette.tipOver === 'B');
  check('液の総量は保たれる（出した後）', near(total(), CAPACITY, 1e-9));
  trail.push(stepOf(ws));
  step(ws, { Right: [sc.pipette.rest.grab.center, G.open] });         //   ピペットを戻す
  check('ピペットは置き場所に戻った', ws.pipette.heldBy === null && ws.pipette.atRest);
  trail.push(stepOf(ws));
  step(ws, { Left: [rest.B.grab.center, G.fist] });                  // 6 蓋 B を取って載せる
  step(ws, { Left: [B.grab.center, G.open] });
  trail.push(stepOf(ws));
  const want = ['1', '2', '2', '3', '4', '5/dispense', '5/return', '6', '1'];
  check('工程が 1 → 2 → 3 → 4 → 5 → 6 → 1 と進み、想定外を通らない', trail.join(',') === want.join(','), trail.join(' → '));
}

// ---------------------------------------------------------------- 個々の規則
{
  const ws = new Workspace(sc);
  step(ws, { Right: [sc.pipette.rest.grab.center, G.fist] });
  step(ws, { Right: [palmForTip(A.tip.center), G.up] }, 60);
  check('蓋が載っている容器からは吸えない', ws.pipette.liquid === 0 && ws.liquid.A === CAPACITY && ws.pipette.tipOver === 'A');
  check('A を開ける前にピペットを取ると想定外', deriveStep(ws.protocolInput()).unexpected);
}
{
  const ws = new Workspace(sc);
  step(ws, { Left: [A.grab.center, G.fist] });
  step(ws, { Left: [sc.lidRests.A.grab.center, G.none] }, 10);
  check('NONE（どちらでもない形）では離さない', ws.lids.A.placement === 'held');
  step(ws, {}, 30);
  check('持っている手が消えても蓋は持たれたまま、最後の位置に留まる', ws.lids.A.placement === 'held' && ws.lids.A.heldBy === 'Left'
    && near(ws.lids.A.x, sc.lidRests.A.grab.center[0], 1e-12));
  step(ws, { Right: [sc.lidRests.A.grab.center, G.fist] });
  check('ほかの手が持っている蓋は掴めない', ws.lids.A.heldBy === 'Left' && !ws.held.has('Right'));
  const free = [0.5, 0.3];
  step(ws, { Left: [free, G.open] });
  check('範囲の外で離すと、その場に置かれる（開いたまま）', ws.lids.A.placement === 'placed' && !ws.lids.A.atRest && ws.lids.A.x === 0.5);
  step(ws, { Left: [[0.5, 0.31], G.fist] });
  check('その場に置いた蓋を、その位置で掴み直せる', ws.lids.A.placement === 'held');
}
{
  const ws = new Workspace(sc);
  step(ws, { Right: [sc.pipette.rest.grab.center, G.fist] });
  step(ws, { Right: [sc.pipette.rest.grab.center, G.fist], Left: [sc.pipette.rest.grab.center, G.fist] });
  check('ほかの手が持っているピペットは掴めない', ws.pipette.heldBy === 'Right' && !ws.held.has('Left'));
}
{
  const ws = new Workspace(sc);
  step(ws, { Left: [sc.pipette.rest.grab.center, G.fist] });
  const tip = ws.pipetteTip();
  check('左手で持つとピペットの先は手のひらの左（−x）', tip[0] < ws.pipette.x && tip[1] > ws.pipette.y);
}
{
  const ws = new Workspace(sc);
  step(ws, { Left: [A.grab.center, G.fist] });
  const st = ws.containersState();
  const a = st.find(c => c.id === 'A'), b = st.find(c => c.id === 'B');
  check('state.jsonl の containers：持たれた蓋は heldBy と画像上の位置を持つ', a.lid.placement === 'held' && a.lid.heldBy === 'Left' && a.lid.x === A.grab.center[0]);
  check('state.jsonl の containers：載っている蓋は位置が null', b.lid.placement === 'on' && b.lid.heldBy === null && b.lid.x === null && b.lid.y === null);
  check('state.jsonl の containers：開口部の中心は mm', a.Xc === -40 && a.Yc === 100 && a.Zc === 350);
}

// ---------------------------------------------------------------- 押し子と液
{
  const pl = new Plunger();
  check('押し子：掴んだ直後は押している（グー）', pl.state === 'down');
  check('押し子：親指が 42 mm を超えたら離す', pl.update(43) === 'up');
  check('押し子：35〜42 mm の間は前の状態を保つ（離したまま）', pl.update(38) === 'up' && pl.update(36) === 'up');
  check('押し子：35 mm を下回ったら押す', pl.update(34) === 'down');
  check('押し子：35〜42 mm の間は前の状態を保つ（押したまま）', pl.update(41) === 'down');
  check('押し子：値が無ければ状態を保つ', pl.update(null) === 'down');
  const p = { liquid: 90 }, c = { liquid: 50 };
  check('吸う量は満タンまで', transfer(p, c, 'up', 1.0) === 'suck' && p.liquid === CAPACITY && c.liquid === 40);
  check('満タンなら吸わない', transfer(p, c, 'up', 1.0) === null && c.liquid === 40);
  const p2 = { liquid: 5 }, c2 = { liquid: 0 };
  check('出す量は入っている分まで', transfer(p2, c2, 'down', 1.0) === 'dispense' && p2.liquid === 0 && c2.liquid === 5);
}
{
  // しきい値はセッションごとに 1 回、手振りの区間の L_mp の中央値に合わせる（2026-12-25）
  const n = MIN_HAND_LENGTH_SAMPLES;
  const pl = new Plunger();
  check('手の大きさ：合わせる前は基準の 42 / 35 mm', pl.upAboveMm === 42 && pl.downBelowMm === 35 && pl.handLengthMm === null);
  pl.calibrate(Array(n).fill(REFERENCE_HAND_LENGTH_MM));
  check('手の大きさ：基準と同じ手なら変わらない', near(pl.upAboveMm, 42, 1e-9) && near(pl.downBelowMm, 35, 1e-9));
  // 基準の 0.85 倍の手（手長 約 160 mm）が親指を立てると 41 mm（基準の手の 48 mm にあたる）
  const small = new Plunger();
  check('小さい手：合わせないと、立てても離したとみなせない', small.update(41) === 'down');
  small.calibrate(Array(n).fill(0.85 * REFERENCE_HAND_LENGTH_MM));
  check('小さい手：合わせると 35.7 / 29.75 mm になり、立てれば離す', near(small.upAboveMm, 35.7, 1e-9) && near(small.downBelowMm, 29.75, 1e-9) && small.update(41) === 'up');
  // 基準の 1.15 倍の手が親指を下げても、35 mm を少し上回ることがある
  const big = new Plunger();
  big.calibrate(Array(n).fill(1.15 * REFERENCE_HAND_LENGTH_MM));
  big.update(60);
  check('大きい手：合わせると、下げた 38 mm を押したとみなす', big.state === 'up' && big.update(38) === 'down');
  const noisy = new Plunger();
  noisy.calibrate([...Array(n).fill(170), 400, 10, null, NaN, 500]);
  check('中央値を使う：外れた値や欠けた値に引きずられない', noisy.handLengthMm === 170 && noisy.handLengthSamples === n + 3);
  const few = new Plunger();
  few.calibrate(Array(n - 1).fill(150));
  check('標本が足りなければ合わせない（基準のまま、標本数は残す）', few.scale === 1 && few.handLengthMm === null && few.handLengthSamples === n - 1);
  const ws = new Workspace(sc);
  ws.plunger.calibrate(Array(n).fill(160));
  const up = ws.plunger.upAboveMm;
  ws.reset();
  check('次の試行（reset）でもしきい値は変わらない', ws.plunger.upAboveMm === up && up < 42);
}
{
  // 液は A → B の一方向にだけ動く（2026-12-25）
  const ws = new Workspace(sc);
  step(ws, { Left: [A.grab.center, G.fist] });
  step(ws, { Left: [sc.lidRests.A.grab.center, G.open] });
  step(ws, { Right: [sc.pipette.rest.grab.center, G.fist] });
  step(ws, { Right: [palmForTip(A.tip.center), G.mid] }, 30);
  check('しきい値の間の値では吸わない（押している状態を保つ）', ws.pipette.liquid === 0 && ws.pipette.plunger === 'down');
  step(ws, { Right: [palmForTip(A.tip.center), G.up] }, 30);
  const half = ws.pipette.liquid;
  step(ws, { Right: [palmForTip(A.tip.center), G.fist] }, 60);
  check('吸った容器 A の上で親指を下げても A に戻らない', half > 20 && near(ws.pipette.liquid, half, 1e-9) && ws.pipette.flow === null, `ピペット ${ws.pipette.liquid.toFixed(2)}`);
  step(ws, { Right: [palmForTip(A.tip.center), G.up] }, 90);
  step(ws, { Right: [palmForTip(A.tip.center), G.opening] });
  check('手を開きかけたフレーム（そのフレームの判定がパー）では何も動かない', near(ws.pipette.liquid, CAPACITY, 1e-9) && ws.pipette.flow === null);
  step(ws, { Left: [sc.lidRests.B.grab.center, G.none] });
  ws.lids.B.placement = 'placed'; ws.lids.B.atRest = true;     // B を開けた状態にする
  step(ws, { Right: [palmForTip(B.tip.center), G.up] }, 30);
  check('B の上で親指を上げても B へは出ず、B からも吸わない（満タンのまま）', near(ws.pipette.liquid, CAPACITY, 1e-9) && ws.liquid.B === 0);
  step(ws, { Right: [palmForTip(B.tip.center), G.fist] }, 45);
  const inB = ws.liquid.B;
  step(ws, { Right: [palmForTip(B.tip.center), G.up] }, 30);
  check('出している途中で親指を上げても B から吸い戻さない', inB > 20 && near(ws.liquid.B, inB, 1e-9) && ws.pipette.flow === null);
  step(ws, { Right: [palmForTip(B.tip.center), G.opening] });
  check('B の上でも、手を開きかけたフレームでは出ない', near(ws.liquid.B, inB, 1e-9));
  step(ws, { Right: [palmForTip(B.tip.center), G.fist] }, 120);
  check('B へ出し切れる（液の総量を保つ）', near(ws.liquid.B, CAPACITY, 1e-9) && near(ws.liquid.A + ws.pipette.liquid, 0, 1e-9));
}
{
  // ピペットの置き場所で持つと、先は容器 A の範囲の中（layout.json の配置による）。A が開いていて液が入っていても、
  // 置き場所に戻す動作で A に液が出ない
  const ws = new Workspace(sc);
  step(ws, { Left: [A.grab.center, G.fist] });
  step(ws, { Left: [sc.lidRests.A.grab.center, G.open] });
  step(ws, { Right: [sc.pipette.rest.grab.center, G.fist] });
  check('置き場所で持ったとき、先は A の上', ws.pipette.tipOver === 'A');
  step(ws, { Right: [sc.pipette.rest.grab.center, G.up] }, 120);
  step(ws, { Right: [sc.pipette.rest.grab.center, G.fist] }, 10);
  step(ws, { Right: [sc.pipette.rest.grab.center, G.opening] });
  step(ws, { Right: [sc.pipette.rest.grab.center, G.open] });
  check('液が入ったまま置き場所に戻しても A に出ない', ws.pipette.atRest && near(ws.pipette.liquid, CAPACITY, 1e-9) && ws.liquid.A === 0);
  check('ピペットを置いて蓋 A を閉じる前の状態は想定外ではない', !deriveStep(ws.protocolInput()).unexpected && deriveStep(ws.protocolInput()).step === 3);
}

finish('objects');

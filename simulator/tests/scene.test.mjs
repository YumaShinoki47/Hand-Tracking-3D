// ui/scene.js：配置を画像に写す。リポジトリの根で：node simulator/tests/scene.test.mjs

import { readFileSync } from 'node:fs';
import { webcrypto } from 'node:crypto';
import { check, near, finish } from './check.mjs';
import { intrinsicsFromCalib } from '../core/handFrame.js';
import { undistortPoint } from '../core/modelInput.js';
import { projectPoint, buildScene, layoutHash, inZone } from '../ui/scene.js';

const K = intrinsicsFromCalib(JSON.parse(readFileSync(new URL('../../calib/webcam_intrinsics.json', import.meta.url))));
const layoutBytes = readFileSync(new URL('../../layout/layout.json', import.meta.url));
const layout = JSON.parse(layoutBytes.toString('utf-8'));

// OpenCV の cv2.projectPoints で求めた値（2026-12-24、画素 u → (u + 0.5) / W）
const CV = [
  [[-40, 100, 350], [0.417454797, 0.811485456]],
  [[170, 100, 480], [0.79109636, 0.729687022]],
  [[-150, 75, 400], [0.209007243, 0.707624566]],
  [[-250, -150, 320], [-0.109671492, 0.013251761]],
  [[0, 0, 400], [0.508509136, 0.507590525]],
];
for (const [[X, Y, Z], [ex, ey]] of CV) {
  const [x, y] = projectPoint(X, Y, Z, K, 640, 480);
  check(`OpenCV と一致 (${X}, ${Y}, ${Z})`, near(x, ex, 1e-8) && near(y, ey, 1e-8), `差 ${((x - ex) * 640).toExponential(1)} / ${((y - ey) * 480).toExponential(1)} 画素`);
}

// undistortPoint（core）の逆になっていること：写して戻すと X/Z, Y/Z に戻る
let worst = 0;
for (let X = -200; X <= 200; X += 50) for (let Y = -120; Y <= 160; Y += 40) for (const Z of [300, 400, 500]) {
  const [x, y] = projectPoint(X, Y, Z, K, 640, 480);
  const [xn, yn] = undistortPoint(x, y, K, 640, 480);
  worst = Math.max(worst, Math.abs(xn - X / Z) * K.fx, Math.abs(yn - Y / Z) * K.fy);
}
check('core の undistortPoint で戻すと元の点（作業域の格子 189 点）', worst < 1e-6, `最大 ${worst.toExponential(1)} 画素`);
check('Z ≤ 0 は写さない', projectPoint(0, 0, 0, K, 640, 480) === null && projectPoint(0, 0, -10, K, 640, 480) === null);

// 場面
const sc = buildScene(layout, K, 640, 480);
const A = sc.containers.find(c => c.id === 'A'), B = sc.containers.find(c => c.id === 'B');
check('容器の開口部の高さは仮想の台（tabletopY）', A.Yc === layout.tabletopY && B.Zc === 450);
check('容器の中心はすべて画面内', sc.containers.every(c => c.center[0] > 0 && c.center[0] < 1 && c.center[1] > 0 && c.center[1] < 1));
check('奥の容器 B のほうが開口部が小さく写る', B.tip.rx < A.tip.rx);
check('掴める範囲は開口部より上（グーの手のひら中心は物の少し上）', A.grab.center[1] < A.center[1]);
const lifted = projectPoint(A.Xc, A.Yc - layout.zones.gripLiftMm, A.Zc, K, 640, 480);
check('掴める範囲の中心は開口部の中心を gripLiftMm 上げた点', near(lifted[0], A.grab.center[0], 1e-12) && near(lifted[1], A.grab.center[1], 1e-12));
// 同じ工程で同時に掴める物どうし・離す先どうしの範囲が重ならないこと（make_sheet.py の ZONE_PAIRS と同じ組）。
// こちらは歪みを掛けた位置で確かめる（make_sheet.py は歪みなし）
const Z = { A: A.grab, B: B.grab, rA: sc.lidRests.A.grab, rB: sc.lidRests.B.grab, P: sc.pipette.rest.grab, tA: A.tip, tB: B.tip };
const PAIRS = [['A', 'B'], ['A', 'P'], ['B', 'P'], ['rA', 'B'], ['rA', 'P'], ['A', 'rB'], ['rB', 'P'], ['A', 'rA'], ['B', 'rB'], ['tA', 'tB']];
for (const [a, b] of PAIRS) {
  const za = Z[a], zb = Z[b];
  const k = Math.hypot((za.center[0] - zb.center[0]) * 640 / (za.rx + zb.rx), (za.center[1] - zb.center[1]) * 480 / (za.ry + zb.ry));
  check(`範囲が重ならない：${a} と ${b}`, k >= 1, `離れ具合 ${k.toFixed(2)}`);
}
check('先の範囲：ピペットの先が容器 A の中心にあれば A の上', inZone(A.center, A.tip, 640, 480) && !inZone(A.center, B.tip, 640, 480));
const [dx, dy] = sc.pipette.tipOffsetPx;
check('ピペットの先は手のひらの右（+x、右手で持ったとき）かつ下', dx > 0 && dy > 0, `${dx.toFixed(1)}, ${dy.toFixed(1)} 画素`);

// ハッシュ：シート（make_sheet.py）と同じ値。CRLF にしても変わらない
const h = await layoutHash(layoutBytes, webcrypto.subtle);
// layout.json を変えたら、make_sheet.py でシートを作り直して印刷し直し、ここの値も直す
check('layout.json のハッシュがシートと一致', h === 'bf2a0ce9c6e5', h);
const crlf = Buffer.from(layoutBytes.toString('utf-8').replace(/\r?\n/g, '\r\n'), 'utf-8');
check('改行が CRLF でも同じハッシュ', (await layoutHash(crlf, webcrypto.subtle)) === h);

finish('scene');

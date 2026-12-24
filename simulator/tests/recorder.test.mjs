// ui/recorder.js：書き出し（途中の parts/ と最後のまとめ）、関門、警告の区間、1 行の形式。
// リポジトリの根で：node simulator/tests/recorder.test.mjs
//
// File System Access API の代わりに、メモリ上のフォルダ（FakeDir）を使う。
// 本物と同じく、書いた内容は close() で初めて見えるようにしてある（途中で落ちたときに何が残るかを確かめるため）。

import { readFileSync } from 'node:fs';
import { check, near, finish } from './check.mjs';
import { intrinsicsFromCalib } from '../core/handFrame.js';
import { buildScene } from '../ui/scene.js';
import { Workspace } from '../ui/objects.js';
import { GESTURE, FIST_SUBTYPE } from '../ui/gesture.js';
import { deriveStep } from '../ui/protocol.js';
import {
  FILES, PARTS_DIR, FRAME_TIMES_COLUMNS, SUBJECT_RE, GATE,
  RateMeter, WarningLog, SessionWriter, gateChecks, sessionName, partName, stateRecord, frameTimesRow,
} from '../ui/recorder.js';

// ---------------------------------------------------------------- メモリ上のフォルダ
class FakeFile {
  constructor(dir, name) { this.dir = dir; this.name = name; }
  async createWritable() {
    const dir = this.dir, name = this.name;
    if (dir.failWrites.has(name)) throw new Error(`書けない（${name}）`);
    const parts = [];
    return {
      async write(b) { parts.push(new Uint8Array(await b.arrayBuffer())); },
      async close() {      // 閉じたときに確定する
        const n = parts.reduce((a, p) => a + p.length, 0);
        const out = new Uint8Array(n); let o = 0;
        for (const p of parts) { out.set(p, o); o += p.length; }
        dir.files.set(name, out);
      },
    };
  }
}
class FakeDir {
  constructor(name = '') { this.name = name; this.files = new Map(); this.dirs = new Map(); this.failWrites = new Set(); }
  async getDirectoryHandle(name, { create = false } = {}) {
    if (!this.dirs.has(name)) {
      if (!create) { const e = new Error('NotFound'); e.name = 'NotFoundError'; throw e; }
      this.dirs.set(name, new FakeDir(name));
    }
    return this.dirs.get(name);
  }
  async getFileHandle(name, { create = false } = {}) {
    if (!create && !this.files.has(name)) throw new Error('NotFound');
    return new FakeFile(this, name);
  }
  async removeEntry(name, { recursive = false } = {}) {
    if (this.dirs.has(name)) { if (!recursive && (this.dirs.get(name).files.size)) throw new Error('空でない'); this.dirs.delete(name); }
    else this.files.delete(name);
  }
  text(name) { return new TextDecoder().decode(this.files.get(name)); }
}

// ---------------------------------------------------------------- 名前
console.log('名前');
{
  const d = new Date(2026, 11, 24, 9, 5, 7);
  check('セッションのフォルダ名は D405 の接頭辞に揃え、末尾に _web', sessionName('s01', d) === 's01_20261224_090507_web', sessionName('s01', d));
  let threw = false;
  try { sessionName('S01', d); } catch { threw = true; }
  check('大文字の被験者 ID は使えない', threw);
  check('使える ID / 使えない ID', SUBJECT_RE.test('pilot') && SUBJECT_RE.test('s01_b') && !SUBJECT_RE.test('') && !SUBJECT_RE.test('a/b') && !SUBJECT_RE.test('_x'));
  check('parts のファイル名：番号を拡張子の前に挟む', partName('handframes.jsonl', 3) === 'handframes.00003.jsonl' && partName('session.webm', 12) === 'session.00012.webm');
}

// ---------------------------------------------------------------- 書き出し
console.log('\n書き出し');
{
  const root = new FakeDir('pilot');
  const w = await SessionWriter.create(root, 'x_web');
  const dir = root.dirs.get('x_web');
  check('セッションのフォルダと parts/ を作る', !!dir && dir.dirs.has(PARTS_DIR));

  let threw = false;
  try { await SessionWriter.create(root, 'x_web'); } catch { threw = true; }
  check('同じ名前のフォルダがあれば作らない（上書きしない）', threw);

  w.text(FILES.frameTimes, FRAME_TIMES_COLUMNS.join(','));
  w.text(FILES.handframes, '{"a":1}');
  w.text(FILES.frameTimes, '0,1');
  w.blob(FILES.video, new Blob([new Uint8Array([1, 2, 3])]));
  check('書く前は何も見えない', dir.files.size === 0);
  await w.flush({ status: 'recording', n: 1 });
  const parts = dir.dirs.get(PARTS_DIR);
  check('1 回目の flush：ファイルごとに 1 つの部分', parts.files.has('handframes.00001.jsonl') && parts.files.has('frame_times.00001.csv') && parts.files.has('session.00001.webm'));
  check('meta.json を書く', JSON.parse(dir.text(FILES.meta)).n === 1);

  w.text(FILES.handframes, '{"a":2}');
  w.text(FILES.handframes, '{"a":3}');
  await w.flush({ status: 'recording', n: 2 });
  check('2 回目の flush：増えた分だけを次の番号で書く', parts.text('handframes.00002.jsonl') === '{"a":2}\n{"a":3}\n');
  check('増えていないファイルは書かない', !parts.files.has('frame_times.00002.csv') && !parts.files.has('session.00002.webm'));

  // 途中で落ちた場合：parts を番号順に連結すれば元に戻る
  const joined = [...parts.files.keys()].filter(n => n.startsWith('handframes.')).sort().map(n => parts.text(n)).join('');
  check('parts を番号順に連結すると、それまでの全行になる', joined === '{"a":1}\n{"a":2}\n{"a":3}\n');
  check('frame_times.csv の見出しは最初の部分の 1 行目', parts.text('frame_times.00001.csv').split('\n')[0] === FRAME_TIMES_COLUMNS.join(','));

  // 書き出しの失敗：次の flush でまとめて書き直す
  dir.dirs.get(PARTS_DIR).failWrites.add('handframes.00003.jsonl');
  w.text(FILES.handframes, '{"a":4}');
  await w.flush({ n: 3 });
  check('失敗は errors に残る', w.errors.length === 1 && /handframes/.test(w.errors[0]));
  dir.dirs.get(PARTS_DIR).failWrites.clear();
  w.text(FILES.handframes, '{"a":5}');
  await w.flush({ n: 4 });
  check('失敗した分は次の flush で書き直す（行を失わない）', parts.text('handframes.00003.jsonl') === '{"a":4}\n{"a":5}\n');

  const r = await w.finish(ok => ({ status: ok ? 'complete' : 'incomplete' }));
  check('finish：全体を 1 つのファイルに書く', dir.text(FILES.handframes) === '{"a":1}\n{"a":2}\n{"a":3}\n{"a":4}\n{"a":5}\n');
  check('finish：動画の断片をつなぐ', [...dir.files.get(FILES.video)].join(',') === '1,2,3');
  check('finish：すべて書けたら parts/ を消す', r.ok && !dir.dirs.has(PARTS_DIR));
  check('finish：meta.json の状態を complete に', JSON.parse(dir.text(FILES.meta)).status === 'complete');
  w.text(FILES.handframes, '{"late":1}');
  await w.flush({ n: 9 });
  check('finish のあとは何も足さない', dir.text(FILES.handframes).indexOf('late') < 0 && JSON.parse(dir.text(FILES.meta)).status === 'complete');
}
{
  // finish で 1 つでも失敗したら parts/ を残す
  const root = new FakeDir('pilot');
  const w = await SessionWriter.create(root, 'y_web');
  const dir = root.dirs.get('y_web');
  w.text(FILES.state, '{"s":1}');
  await w.flush({});
  dir.failWrites.add(FILES.state);
  const r = await w.finish(ok => ({ status: ok ? 'complete' : 'incomplete' }));
  check('finish で失敗：parts/ を残し、meta は incomplete', !r.ok && dir.dirs.has(PARTS_DIR) && JSON.parse(dir.text(FILES.meta)).status === 'incomplete');
}
{
  // flush が重ならない（前の flush を待ってから次を書く）
  const root = new FakeDir('p');
  const w = await SessionWriter.create(root, 'z_web');
  w.text(FILES.state, '1');
  const p1 = w.flush({ k: 1 });
  w.text(FILES.state, '2');
  const p2 = w.flush({ k: 2 });
  await Promise.all([p1, p2]);
  const parts = root.dirs.get('z_web').dirs.get(PARTS_DIR);
  check('続けて呼んだ flush は順番に実行される', parts.text('state.00001.jsonl') === '1\n2\n' || (parts.text('state.00001.jsonl') === '1\n' && parts.text('state.00002.jsonl') === '2\n'));
}

// ---------------------------------------------------------------- fps
console.log('\nfps');
{
  const m = new RateMeter(5);
  // カメラは 30 fps、ページは 3 枚に 1 枚を飛ばす
  let presented = 0;
  for (let i = 0; i < 300; i++) {
    presented += 1;
    if (i % 3 === 2) continue;
    m.push(i / 30, presented);
  }
  check('カメラの fps は presentedFrames から（飛ばしても 30）', near(m.cameraFps, 30, 0.2), m.cameraFps.toFixed(2));
  check('処理できた割合は 2/3', near(m.processedRatio, 2 / 3, 0.01), m.processedRatio.toFixed(3));
  check('窓は 5 秒', near(m.spanS, 5, 0.1), m.spanS.toFixed(2));

  const slow = new RateMeter(5);
  for (let i = 0; i < 100; i++) slow.push(i / 18, i);     // 露出で 18 fps に落ちた
  check('カメラが 18 fps に落ちたら 18、処理は 100 %', near(slow.cameraFps, 18, 0.1) && near(slow.processedRatio, 1, 1e-9));
}

// ---------------------------------------------------------------- 関門
console.log('\n関門');
{
  const good = { cameraFps: 29.9, processedRatio: 0.97, luma: 60, spanS: 5, clockFrozen: true };
  check('すべて満たせば開始できる', gateChecks(good).every(c => c.ok));
  const one = (patch, key) => {
    const c = gateChecks({ ...good, ...patch });
    return c.filter(x => !x.ok).map(x => x.key).join(',') === key;
  };
  check('カメラの fps が 29 未満', one({ cameraFps: 28.9 }, 'cameraFps'));
  check('処理できた割合が 90 % 未満', one({ processedRatio: 0.89 }, 'processed'));
  check('明るさが 50 未満', one({ luma: 49 }, 'brightness'));
  check('C が未決定', one({ clockFrozen: false }, 'clock'));
  check('計測が 3 秒に満たなければ fps は不可', one({ spanS: 2 }, 'cameraFps,processed'));
  check('値が無ければ不可', gateChecks({ cameraFps: null, processedRatio: null, luma: null, spanS: 0, clockFrozen: true }).filter(c => !c.ok).length === 3);
  check('境目ちょうどは可（29 fps、90 %、50）', gateChecks({ ...good, cameraFps: GATE.minCameraFps, processedRatio: GATE.minProcessedRatio, luma: GATE.minBrightness }).every(c => c.ok));
}

// ---------------------------------------------------------------- 警告の区間
console.log('\n警告の区間');
{
  const log = new WarningLog();
  log.update('cameraFps', false, 0, 30);
  log.update('cameraFps', true, 100, 28);
  log.update('cameraFps', true, 133, 25);
  log.update('cameraFps', true, 166, 27);
  check('割っている間は 1 件にまとめる', log.list().length === 1 && log.active().join() === 'cameraFps');
  check('最悪の値を残す（小さいほど悪い）', log.list()[0].worst === 25);
  log.update('cameraFps', false, 200, 30);
  check('戻れば区間を閉じる', log.list()[0].endMs === 200 && log.active().length === 0);
  log.update('cameraFps', true, 300, 28);
  log.update('brightness', true, 300, 40);
  check('もう一度割れば別の区間。種類ごとに別', log.list().length === 3 && log.active().length === 2);
  check('終わっていない区間は endMs が null', log.list().filter(e => e.endMs === null).length === 2);
}

// ---------------------------------------------------------------- 1 行の形式
console.log('\n1 行の形式');
{
  const K = intrinsicsFromCalib(JSON.parse(readFileSync(new URL('../../calib/webcam_intrinsics.json', import.meta.url))));
  const layout = JSON.parse(readFileSync(new URL('../../layout/layout.json', import.meta.url), 'utf-8'));
  const sc = buildScene(layout, K, 640, 480);
  const ws = new Workspace(sc);
  const A = sc.containers.find(c => c.id === 'A');
  const lidPalm = A.grab.center;
  const fist = { type: GESTURE.FIST, raw: GESTURE.FIST, fistSubType: FIST_SUBTYPE.FULL, thumbIndexMm: 20 };
  const ev = ws.update(new Map([['Left', fist]]), new Map([['Left', lidPalm]]), 1 / 30);
  const st = deriveStep(ws.protocolInput());
  const rec = stateRecord({
    frame: 7, timestampMs: 1766000000123.5, phase: 'task', trial: 2, ws, step: st, done: false, events: ev,
    hands: [{ label: 'Left', selected: true, palm: lidPalm, gesture: fist }, { label: 'Left', selected: false, palm: [0.1, 0.2], gesture: null }],
  });
  const line = JSON.parse(JSON.stringify(rec));
  check('timestampMs・frame・phase・trial', line.timestampMs === 1766000000123.5 && line.frame === 7 && line.phase === 'task' && line.trial === 2);
  const cA = line.containers.find(c => c.id === 'A');
  check('containers は spec 第 9.4 節の形（持たれた蓋：held・heldBy・画像上の位置）',
    cA.lid.placement === 'held' && cA.lid.heldBy === 'Left' && near(cA.lid.x, lidPalm[0], 1e-12) && ['Xc', 'Yc', 'Zc'].every(k => typeof cA[k] === 'number'));
  check('判定の結果（覆っているか・侵入）は書かない', !JSON.stringify(line).match(/closed|inside|contamin/i));
  check('出来事と持ち物', line.events.length === 1 && line.events[0].action === 'grab' && line.held.Left === 'lidA');
  check('選ばれなかった手も書く（gesture は null）', line.hands.length === 2 && line.hands[1].selected === false && line.hands[1].gesture === null);
  check('工程', line.step === 2 && line.unexpected === false && line.done === false);
  check('ピペット：持たれていなければ先は null', line.pipette.heldBy === null && line.pipette.tip === null && line.pipette.atRest === true);

  const row = frameTimesRow({
    frame: 3, timestampMs: 1766000000123.4567, md: { mediaTime: 12.345678, captureTime: 1000.25, presentedFrames: 99 },
    returnEpochMs: 1766000000150.1, timeOrigin: 1765999990000, nHands: 2,
  });
  const cols = row.split(',');
  check('frame_times.csv：列の数が見出しと同じ', cols.length === FRAME_TIMES_COLUMNS.length, row);
  check('frame_times.csv：mediaTime を ms に、captureTime をエポックに、無い receiveTime は空',
    cols[2] === '12345.678' && cols[4] === '1765999991000.250' && cols[5] === '' && cols[6] === '99' && cols[7] === '2', row);
}

finish('recorder');

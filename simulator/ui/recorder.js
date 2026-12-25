// 層 7：収録モード（simulator/CLAUDE.md「収録モード」）。DOM を触らない。テスト：simulator/tests/recorder.test.mjs
//
// 1 セッションで 5 つのファイルを書く（形式は simulator/CLAUDE.md「記録するもの」）。
//
//   handframes.jsonl   HandFrame（spec/handframe.md 第 9.1 節）。1 行 1 手
//   state.jsonl        シミュレータの生の状態。映像フレーム 1 つにつき 1 行
//   frame_times.csv    時刻の診断列。映像フレーム 1 つにつき 1 行
//   session.webm       確認用の動画
//   meta.json          セッションの情報
//
// 書き方：すべてメモリにも持ち、10 秒ごとに「その 10 秒分」を parts/ に別のファイルとして書く。
// 終了時に全体を 1 つずつのファイルに書き、parts/ を消す。
// - タブが落ちても（誤って閉じた、再読み込みした、ブラウザが落ちた）失うのは最大 10 秒分。被験者を 1 人失わない
// - File System Access API の書き込みは close() で初めて確定する（それまでは一時ファイル）。追記を続ける 1 本の
//   ファイルは、落ちたときに丸ごと失う。10 秒ごとに別のファイルを閉じれば、閉じた分は残る
// - parts/ のファイルは番号順に連結すれば元のファイルになる（frame_times.csv の見出しは最初の部分に入る、
//   session.webm は MediaRecorder の断片をそのまま並べたもの）。復元は pipeline/record/recover_web_session.py
// - 既にあるファイルに追記する方式（keepExistingData）は、閉じるたびにファイル全体を写し直す。D405 の収録と同じ
//   SSD を使っており、書き込みを増やしたくない（pipeline/CLAUDE.md「この PC の SSD は書き続けると詰まる」）

export const FILES = {
  handframes: 'handframes.jsonl',
  state: 'state.jsonl',
  frameTimes: 'frame_times.csv',
  video: 'session.webm',
  meta: 'meta.json',
};
export const PARTS_DIR = 'parts';

/** 冒頭の手振り区間の長さ［秒］（A6。simulator/CLAUDE.md「手順」） */
export const WAVE_S = 10;
/** 途中までをディスクへ書き出す間隔［ms］ */
export const FLUSH_MS = 10000;

/** 被験者 ID：小文字の英数字で始まり、英数字・_・- が続く。フォルダ名とファイル名に使う */
export const SUBJECT_RE = /^[a-z0-9][a-z0-9_-]{0,31}$/;

export const FRAME_TIMES_COLUMNS = [
  'frame',            // セッションの中の映像フレームの番号（0 から）。state.jsonl の frame と同じ
  'timestampMs',      // フレームの時刻（エポックミリ秒、A6 の補正前）。HandFrame・state.jsonl と同じ値
  'mediaTimeMs',      // requestVideoFrameCallback の mediaTime × 1000
  'returnEpochMs',    // コールバックが呼ばれた時刻（timeOrigin + performance.now()）。診断用
  'captureEpochMs',   // metadata.captureTime をエポックに直したもの。無ければ空
  'receiveEpochMs',   // metadata.receiveTime をエポックに直したもの。無ければ空
  'presentedFrames',  // metadata.presentedFrames。飛ばしたフレームはこの差で分かる
  'nHands',           // このフレームで書いた HandFrame の数
];

const pad = (n, w = 2) => String(n).padStart(w, '0');

/** セッションのフォルダ名。D405 の接頭辞（s01_YYYYMMDD_HHMMSS、pipeline/record/SPEC.md）に揃え、末尾に _web */
export function sessionName(subject, date) {
  if (!SUBJECT_RE.test(subject)) throw new Error(`被験者 ID「${subject}」は使えない（小文字の英数字・_・-、32 文字まで）`);
  const d = date;
  return `${subject}_${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}_web`;
}

// ---------------------------------------------------------------- 計測

/**
 * 直近の窓で、カメラが出した fps と、そのうちページが処理できた割合を測る。
 * - カメラの fps：presentedFrames の増分 ÷ mediaTime の増分。露出の異常（自動露出で 6〜18 fps に落ちた）を捕まえる
 * - 処理できた割合：処理したフレームの数 ÷ presentedFrames の増分。MediaPipe が間に合わずに飛ばした分が減る
 * 2 つを分けるのは、同じ「29 fps」でも原因が違い、直し方も違うから（照明か、PC の負荷か）。
 */
export class RateMeter {
  constructor(windowS = 5) { this.windowS = windowS; this.samples = []; }
  reset() { this.samples = []; }
  /** @param {number} mediaTimeS 秒 @param {number} presented presentedFrames */
  push(mediaTimeS, presented) {
    this.samples.push([mediaTimeS, presented]);
    while (this.samples.length > 2 && mediaTimeS - this.samples[0][0] > this.windowS) this.samples.shift();
  }
  get spanS() {
    const n = this.samples.length;
    return n < 2 ? 0 : this.samples[n - 1][0] - this.samples[0][0];
  }
  get cameraFps() {
    const n = this.samples.length;
    if (n < 2 || !(this.spanS > 0)) return null;
    return (this.samples[n - 1][1] - this.samples[0][1]) / this.spanS;
  }
  get processedRatio() {
    const n = this.samples.length;
    if (n < 2) return null;
    const presented = this.samples[n - 1][1] - this.samples[0][1];
    return presented > 0 ? Math.min(1, (n - 1) / presented) : null;
  }
}

/** 収録の基準。開始の関門にも、収録中の警告にも使う */
export const GATE = {
  minCameraFps: 29,
  minProcessedRatio: 0.9,
  minBrightness: 50,
  /** 関門の判定に要る窓の長さ［秒］。これより短い計測では開始させない */
  minSpanS: 3,
};

/**
 * 開始の関門。すべて ok なら開始できる。
 * @returns {{key: string, label: string, value: string, ok: boolean}[]}
 */
export function gateChecks({ cameraFps, processedRatio, luma, spanS, clockFrozen }, g = GATE) {
  const enough = spanS >= g.minSpanS;
  const f1 = v => (v === null || v === undefined ? '—' : v.toFixed(1));
  return [
    { key: 'clock', label: '時刻の定数 C', value: clockFrozen ? '決定済み' : '未決定', ok: !!clockFrozen },
    { key: 'cameraFps', label: `カメラの fps（${g.minCameraFps} 以上）`, value: f1(cameraFps), ok: enough && cameraFps !== null && cameraFps >= g.minCameraFps },
    { key: 'processed', label: `処理できた割合（${Math.round(g.minProcessedRatio * 100)} % 以上）`,
      value: processedRatio === null ? '—' : `${(processedRatio * 100).toFixed(0)} %`, ok: enough && processedRatio !== null && processedRatio >= g.minProcessedRatio },
    { key: 'brightness', label: `明るさ（${g.minBrightness} 以上）`, value: luma === null || luma === undefined ? '—' : luma.toFixed(0), ok: luma !== null && luma !== undefined && luma >= g.minBrightness },
  ];
}

/**
 * 基準を割った区間を記録する。同じ種類が続く間は 1 件にまとめ、最悪の値を残す。
 * kind：'cameraFps' | 'processed' | 'brightness'
 */
export class WarningLog {
  constructor() { this.episodes = []; this.open = new Map(); }
  /**
   * @param {string} kind
   * @param {boolean} bad いま基準を割っているか
   * @param {number} atMs 時刻（timestampMs と同じ時間軸）
   * @param {number|null} value いまの値
   * @param {'min'|'max'} worse 値が小さいほど悪いなら 'min'
   */
  update(kind, bad, atMs, value, worse = 'min') {
    const ep = this.open.get(kind);
    if (bad) {
      if (!ep) {
        const e = { kind, startMs: atMs, endMs: null, worst: value };
        this.episodes.push(e); this.open.set(kind, e);
      } else if (value !== null && (ep.worst === null || (worse === 'min' ? value < ep.worst : value > ep.worst))) ep.worst = value;
    } else if (ep) {
      ep.endMs = atMs; this.open.delete(kind);
    }
  }
  /** いま基準を割っている種類 */
  active() { return [...this.open.keys()]; }
  /** すべての区間。終わっていない区間は endMs が null */
  list() { return this.episodes.map(e => ({ ...e })); }
}

// ---------------------------------------------------------------- 1 行を作る

const r6 = v => (v === null || v === undefined ? null : Math.round(v * 1e6) / 1e6);

/**
 * state.jsonl の 1 行（オブジェクト）。生の状態だけを書き、判定の結果（蓋が覆っているか、侵入の有無）は書かない
 * （spec/handframe.md 第 9.4 節）。containers の形式は spec が定め、それ以外はこの関数が定める。
 *
 * @param {object} a
 *   frame：映像フレームの番号、timestampMs：フレームの時刻、phase：'wave' | 'task'、trial：試行の番号（手振りの間は 0）、
 *   ws：Workspace、step：deriveStep の結果、done：その試行を終えたか、
 *   hands：[{ label, selected, palm: [x, y] | null, gesture: { type, raw, fistSubType, thumbIndexMm } | null }]、
 *   events：Workspace.update の出来事
 */
export function stateRecord({ frame, timestampMs, phase, trial, ws, step, done, hands, events }) {
  const p = ws.pipette;
  const lidAtRest = {};
  for (const [id, lid] of Object.entries(ws.lids)) lidAtRest[id] = lid.placement === 'placed' && !!lid.atRest;
  return {
    timestampMs, frame, phase, trial,
    containers: ws.containersState(),
    lidAtRest,
    liquid: { ...ws.liquid },
    pipette: {
      heldBy: p.heldBy, x: r6(p.x), y: r6(p.y), atRest: p.atRest, liquid: r6(p.liquid),
      plunger: p.plunger, flow: p.flow, tipOver: p.tipOver,
      tip: p.heldBy === null ? null : ws.pipetteTip().map(r6),
    },
    held: Object.fromEntries([...ws.held].map(([label, h]) => [label, h.kind === 'pipette' ? 'pipette' : `lid${h.id}`])),
    hands: hands.map(h => ({
      label: h.label, selected: h.selected,
      palm: h.palm ? h.palm.map(r6) : null,
      gesture: h.gesture ? h.gesture.type : null,
      gestureRaw: h.gesture ? h.gesture.raw : null,
      fistSubType: h.gesture ? h.gesture.fistSubType ?? null : null,
      thumbIndexMm: h.gesture && h.gesture.thumbIndexMm !== null && h.gesture.thumbIndexMm !== undefined ? r6(h.gesture.thumbIndexMm) : null,
    })),
    events,
    step: step.step, stepPhase: step.phase, unexpected: step.unexpected, done,
  };
}

const num = (v, digits = 3) => (v === null || v === undefined || !Number.isFinite(v) ? '' : v.toFixed(digits));

/** frame_times.csv の 1 行（改行なし）。md は requestVideoFrameCallback の metadata */
export function frameTimesRow({ frame, timestampMs, md, returnEpochMs, timeOrigin, nHands }) {
  const ep = v => (v === null || v === undefined ? null : timeOrigin + v);
  return [
    frame, num(timestampMs), num(md.mediaTime * 1000), num(returnEpochMs),
    num(ep(md.captureTime)), num(ep(md.receiveTime)),
    md.presentedFrames ?? '', nHands,
  ].join(',');
}

// ---------------------------------------------------------------- 書き出し

/**
 * 1 つのファイルを書いて閉じる（閉じた時点で確定する）。
 * @param {FileSystemDirectoryHandle} dir
 * @param {string} name
 * @param {(string|Blob)[]} parts
 */
async function writeFile(dir, name, parts) {
  const fh = await dir.getFileHandle(name, { create: true });
  const w = await fh.createWritable();
  try {
    await w.write(new Blob(parts));
  } finally {
    await w.close();
  }
}

/** ファイル名に番号を挟む：handframes.jsonl → handframes.00003.jsonl */
export function partName(name, seq) {
  const i = name.lastIndexOf('.');
  return `${name.slice(0, i)}.${pad(seq, 5)}${name.slice(i)}`;
}

/**
 * セッションのフォルダに書く。
 * text(name, line) と blob(name, b) でメモリに溜め、flush() で前回からの分を parts/ に、
 * finish() で全体を 1 つずつのファイルに書く。flush() と finish() は順番に実行される（重ならない）。
 */
export class SessionWriter {
  /**
   * @param {FileSystemDirectoryHandle} dir セッションのフォルダ
   * @param {FileSystemDirectoryHandle} partsDir dir/parts
   */
  constructor(dir, partsDir) {
    this.dir = dir; this.partsDir = partsDir;
    this.files = new Map();   // name → { chunks: (string|Blob)[], flushed: number, seq: number }
    this.flushes = 0;
    this.errors = [];
    this.finished = false;
    this._chain = Promise.resolve();
  }

  /** フォルダ parent の下にセッションのフォルダを作る。同じ名前が既にあれば投げる（上書きしない） */
  static async create(parent, name) {
    let exists = true;
    try { await parent.getDirectoryHandle(name); } catch { exists = false; }
    if (exists) throw new Error(`フォルダ ${name} は既にある。上書きしない`);
    const dir = await parent.getDirectoryHandle(name, { create: true });
    const partsDir = await dir.getDirectoryHandle(PARTS_DIR, { create: true });
    return new SessionWriter(dir, partsDir);
  }

  _file(name) {
    let f = this.files.get(name);
    if (!f) { f = { chunks: [], flushed: 0, seq: 0, bytes: 0 }; this.files.set(name, f); }
    return f;
  }

  /** 1 行を足す（改行はこちらで付ける） */
  text(name, line) {
    if (this.finished) return;
    const f = this._file(name);
    const s = line + '\n';
    f.chunks.push(s); f.bytes += s.length;
  }

  /** バイナリの断片を足す（MediaRecorder の dataavailable） */
  blob(name, b) {
    if (this.finished || !b || b.size === 0) return;
    const f = this._file(name);
    f.chunks.push(b); f.bytes += b.size;
  }

  /** 書いた量（文字数・バイト数のおよそ） */
  bytes(name) { return this.files.get(name)?.bytes ?? 0; }

  /**
   * 前回からの分を parts/ に書き、meta.json を書き直す。
   * @param {object} meta
   */
  flush(meta) {
    this._chain = this._chain.then(() => this._flush(meta));
    return this._chain;
  }

  async _flush(meta) {
    if (this.finished) return;
    for (const [name, f] of this.files) {
      if (f.flushed >= f.chunks.length) continue;
      const end = f.chunks.length;
      try {
        await writeFile(this.partsDir, partName(name, f.seq + 1), f.chunks.slice(f.flushed, end));
        f.seq += 1; f.flushed = end;
      } catch (e) {
        this.errors.push(`${name} の途中の書き出し：${e.message}`);   // 次の flush でまとめて書き直す
      }
    }
    await this._writeMeta(meta);
    this.flushes += 1;
  }

  async _writeMeta(meta) {
    try {
      await writeFile(this.dir, FILES.meta, [JSON.stringify(meta, null, 1) + '\n']);
    } catch (e) {
      this.errors.push(`meta.json：${e.message}`);
    }
  }

  /**
   * 全体を 1 つずつのファイルに書き、すべて書けたら parts/ を消す。1 つでも失敗すれば parts/ を残す。
   * @param {() => object} metaFn 書く直前に呼ぶ（書き出しの結果を meta に入れるため）
   * @returns {Promise<{ok: boolean, errors: string[]}>}
   */
  finish(metaFn) {
    this._chain = this._chain.then(async () => {
      let ok = true;
      for (const [name, f] of this.files) {
        try {
          await writeFile(this.dir, name, f.chunks);
        } catch (e) {
          ok = false;
          this.errors.push(`${name}：${e.message}`);
        }
      }
      this.finished = true;
      if (ok) {
        try { await this.dir.removeEntry(PARTS_DIR, { recursive: true }); } catch (e) { this.errors.push(`parts の削除：${e.message}`); }
      }
      await this._writeMeta(metaFn(ok));
      return { ok, errors: [...this.errors] };
    });
    return this._chain;
  }
}

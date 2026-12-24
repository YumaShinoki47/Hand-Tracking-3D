// 層 7：収録モードの横の欄（DOM）。収録の流れ（いつ始め、何を書くか）は app.js が持つ。
//
// 開始の条件：被験者 ID が正しい、「D405 の記録を始めた」に印、関門（ui/recorder.js の gateChecks）がすべて ok。
// D405 の印を求めるのは、D405 を回し忘れると、その被験者の収録が丸ごと学習に使えないから
// （ブラウザ側だけでは正解の深度が無い）。しかも気づくのは被験者が帰ったあと。

import { SUBJECT_RE } from './recorder.js';

const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

export class RecordPanel {
  /**
   * @param {Document} doc
   * @param {{ onStart: (subject: string) => void, onStop: () => void, subject?: string }} opts
   */
  constructor(doc, { onStart, onStop, subject = '' }) {
    const $ = id => doc.getElementById(id);
    this.el = {
      root: $('rec'), setup: $('rec-setup'), run: $('rec-run'),
      subject: $('rec-subject'), d405: $('rec-d405'), gates: $('rec-gates'),
      start: $('rec-start'), why: $('rec-why'), state: $('rec-state'), stop: $('rec-stop'),
    };
    this.el.root.hidden = false;
    this.el.subject.value = subject;
    this.gatesOk = false;
    this.busy = false;
    const refresh = () => this._refreshButton();
    this.el.subject.addEventListener('input', refresh);
    this.el.d405.addEventListener('change', refresh);
    this.el.start.addEventListener('click', () => {
      if (this.el.start.disabled || this.busy) return;
      onStart(this.el.subject.value.trim());
    });
    this.el.stop.addEventListener('click', () => { if (!this.busy) onStop(); });
    this._gatesKey = '';
  }

  /** 開始の前：関門の表示を更新する（毎フレーム呼んでよい） */
  showGates(checks) {
    this.gatesOk = checks.every(c => c.ok);
    const key = checks.map(c => `${c.value}|${c.ok}`).join(';');
    if (key !== this._gatesKey) {
      this._gatesKey = key;
      this.el.gates.innerHTML = checks.map(c =>
        `<div class="${c.ok ? 'ok' : 'bad'}"><span>${c.ok ? '✓' : '✗'} ${esc(c.label)}</span><b>${esc(c.value)}</b></div>`).join('');
    }
    this._refreshButton();
  }

  _refreshButton() {
    const subject = this.el.subject.value.trim();
    const why = [];
    if (!SUBJECT_RE.test(subject)) why.push('被験者 ID を入れる（小文字の英数字・_・-。例：pilot、s01）');
    if (!this.el.d405.checked) why.push('D405 の記録を始めてから印を付ける');
    if (!this.gatesOk) why.push('✗ の項目を直す（暗ければ照明を足す。fps が低ければほかのアプリを閉じる）');
    this.el.start.disabled = why.length > 0 || this.busy;
    const text = why.join('\n');
    if (this.el.why.textContent !== text) this.el.why.textContent = text;
  }

  /** 開始の処理中（フォルダを選んでいる間など）はボタンを押せなくする */
  setBusy(b) { this.busy = b; this._refreshButton(); this.el.stop.disabled = b; }

  /** 収録中の表示に切り替える */
  showRunning() {
    this.el.setup.hidden = true;
    this.el.run.hidden = false;
    this.el.subject.disabled = true;
  }

  /** 収録中の状態。lines：[文, 悪いか] の配列 */
  showState(lines) {
    const html = lines.map(([t, bad]) => `<div class="${bad ? 'bad' : ''}">${esc(t)}</div>`).join('');
    if (this.el.state.innerHTML !== html) this.el.state.innerHTML = html;
  }

  /** 終えたあと */
  showFinished(lines) {
    this.el.stop.hidden = true;
    this.showState(lines);
  }
}

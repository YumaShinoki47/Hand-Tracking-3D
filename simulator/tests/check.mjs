// テストの小さな道具。依存なし。
let passed = 0, failed = 0;

export function check(name, ok, detail = '') {
  if (ok) passed += 1; else failed += 1;
  console.log(`  ${ok ? 'ok  ' : 'FAIL'}  ${name}${detail ? `  （${detail}）` : ''}`);
}

export function near(a, b, tol) { return Math.abs(a - b) <= tol; }

export function finish(label) {
  console.log(`\n${label}：${passed} / ${passed + failed} 件が通った`);
  process.exit(failed ? 1 : 0);
}

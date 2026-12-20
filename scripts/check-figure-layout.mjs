#!/usr/bin/env node
/**
 * Layout regression check for lesson figures: things a page-level overflow test cannot see.
 *
 * For every <figure> on a page, at 1440, 834 and 390 px:
 *   1. overlap      — no two matrices / diagrams (tables, SVGs, mini matrices) overlap each other;
 *   2. containment  — every element stays inside its figure, unless it sits in a horizontally
 *                     scrolling region (then the region itself must stay inside the figure);
 *   3. wrapping     — tensor shapes such as “[3 × 8]” never break across lines;
 *   4. SVG text     — text inside SVGs renders between 9 and 20 CSS pixels.
 *
 * Usage (needs a running production server and Chrome started with --remote-debugging-port):
 *   node scripts/check-figure-layout.mjs <page url> [chromePort=9222] [container selector="main figure"]
 * e.g. Learn figures:      node scripts/check-figure-layout.mjs http://localhost:3104/learn/multi-head-attention 9333
 *      Experiment panels:  node scripts/check-figure-layout.mjs "http://localhost:3104/learn/multi-head-attention/experiment#head" 9333 "main section[aria-labelledby]"
 * Exits with 1 and lists every problem when anything fails. Uses only Node's built-in fetch and WebSocket (Node 22+).
 */
const [url, portArg, containerArg] = process.argv.slice(2);
const CONTAINERS = containerArg ?? "main figure";
if (!url) {
  console.error("Usage: node scripts/check-figure-layout.mjs <page url> [chrome debugging port] [container selector]");
  process.exit(2);
}
const port = Number(portArg ?? 9222);
const WIDTHS = [
  [1440, 900],
  [834, 1112],
  [390, 844],
];

const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
const page = targets.find((t) => t.type === "page") ?? (await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json());
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((resolve, reject) => {
  ws.onopen = resolve;
  ws.onerror = reject;
});
let nextId = 0;
const pending = {};
ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  if (msg.id && pending[msg.id]) {
    pending[msg.id](msg);
    delete pending[msg.id];
  }
};
const send = (method, params = {}) =>
  new Promise((resolve) => {
    const id = ++nextId;
    pending[id] = resolve;
    ws.send(JSON.stringify({ id, method, params }));
  });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Runs in the page: returns a list of problems for every figure. */
const AUDIT = `((containers) => {
  const problems = [];
  const boxes = 'table, svg, [role="img"]';
  const rect = (el) => el.getBoundingClientRect();
  // Content of a closed <details> still reports boxes in Chrome, but is not shown: skip it.
  const visible = (el) => { const r = rect(el); const closed = el.closest('details:not([open])'); return r.width > 0 && r.height > 0 && getComputedStyle(el).visibility !== 'hidden' && (!closed || el.closest('summary') !== null); };
  const scroller = (el, stop) => { let p = el.parentElement; while (p && p !== stop) { if (/(auto|scroll)/.test(getComputedStyle(p).overflowX)) return p; p = p.parentElement; } return null; };
  const name = (f) => (f.querySelector('figcaption, h3, h4')?.textContent.trim() || f.getAttribute('aria-label') || '(no caption)').slice(0, 60);
  for (const figure of document.querySelectorAll(containers)) {
    const fr = rect(figure);
    if (fr.width === 0) continue;
    // Leaf boxes: matrices and diagrams that do not contain another box.
    const leaves = [...figure.querySelectorAll(boxes)].filter((el) => visible(el) && !el.querySelector(boxes));
    for (let i = 0; i < leaves.length; i++) {
      for (let j = i + 1; j < leaves.length; j++) {
        const a = leaves[i], b = leaves[j];
        if (a.contains(b) || b.contains(a)) continue;
        const ra = rect(a), rb = rect(b);
        const w = Math.min(ra.right, rb.right) - Math.max(ra.left, rb.left);
        const h = Math.min(ra.bottom, rb.bottom) - Math.max(ra.top, rb.top);
        if (w > 2 && h > 2) problems.push({ check: 'overlap', figure: name(figure), detail: (a.getAttribute('aria-label') || a.tagName).slice(0, 40) + ' ✕ ' + (b.getAttribute('aria-label') || b.tagName).slice(0, 40) + ' (' + Math.round(w) + '×' + Math.round(h) + ' px)' });
      }
    }
    for (const el of figure.querySelectorAll('*')) {
      if (!visible(el)) continue;
      const s = scroller(el, figure);
      const box = s ? rect(s) : fr;
      const r = rect(el);
      if (s && s !== el) continue; // content of a scrolling region may extend; the region itself is checked
      if (r.left < box.left - 1 || r.right > box.right + 1) problems.push({ check: 'containment', figure: name(figure), detail: el.tagName + '.' + String(el.className).slice(0, 50) + ' extends ' + Math.round(Math.max(box.left - r.left, r.right - box.right)) + ' px outside' });
    }
    for (const el of figure.querySelectorAll('span, p, td')) {
      if (!visible(el)) continue;
      const text = el.textContent.trim();
      const tops = [...el.getClientRects()].map((r) => Math.round(r.top));
      // An inline element may report several boxes on ONE line (one per nested span); it wraps only if the boxes sit on different lines.
      if (/^\\[[^\\]]{1,24}\\]$/.test(text) && Math.max(...tops) - Math.min(...tops) > 2) problems.push({ check: 'wrapping', figure: name(figure), detail: 'shape ' + text + ' breaks across lines' });
    }
    for (const svg of figure.querySelectorAll('svg[viewBox]')) {
      const vb = svg.viewBox.baseVal;
      if (!vb || vb.width === 0 || !visible(svg)) continue;
      const scale = rect(svg).width / vb.width;
      for (const t of svg.querySelectorAll('text')) {
        const px = parseFloat(getComputedStyle(t).fontSize) * scale;
        if (px < 9 || px > 20) problems.push({ check: 'svg-text', figure: name(figure), detail: JSON.stringify(t.textContent.slice(0, 30)) + ' renders at ' + px.toFixed(1) + ' px' });
      }
    }
  }
  return problems;
})(${JSON.stringify(CONTAINERS)})`;

let failures = 0;
for (const [width, height] of WIDTHS) {
  await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
  await send("Page.navigate", { url });
  await sleep(3000);
  const result = await send("Runtime.evaluate", { expression: AUDIT, returnByValue: true });
  const problems = result.result?.result?.value ?? [{ check: "error", figure: "", detail: JSON.stringify(result.result?.exceptionDetails ?? result) }];
  const figures = (await send("Runtime.evaluate", { expression: `document.querySelectorAll(${JSON.stringify(CONTAINERS)}).length`, returnByValue: true })).result?.result?.value;
  // A page that failed to render (or a wrong URL) must not pass silently.
  if (!figures) problems.push({ check: "no-figures", figure: "", detail: `nothing matches ${CONTAINERS}` });
  console.log(`${width}px: ${figures} containers (${CONTAINERS}), ${problems.length} problem(s)`);
  for (const p of problems) console.log(`  [${p.check}] ${p.figure} — ${p.detail}`);
  failures += problems.length;
}
ws.close();
process.exit(failures > 0 ? 1 : 0);

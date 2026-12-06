// Explorer B: one square per test image, coloured by how many ground-truth boxes the per-image Hider mode
// misses compared with the fixed blind map. Data: outputs/dynamic_vs_static.json of the repository.
const STRATA = [
  { id: 'easy', label: '0 baseline misses', test: (b) => b === 0 },
  { id: 'med', label: '1 to 2 baseline misses', test: (b) => b >= 1 && b <= 2 },
  { id: 'hard', label: '3 or more baseline misses', test: (b) => b >= 3 },
];
const nf = (n) => n.toLocaleString('en-US');

export async function initRuntime() {
  const canvas = document.getElementById('rtCanvas'); if (!canvas) return;
  const data = await (await fetch('data/perimage.json')).json();
  const tip = document.getElementById('rtTip'), barsEl = document.getElementById('rtBars'), readEl = document.getElementById('rtRead'), noteEl = document.getElementById('rtNote'), legEl = document.getElementById('rtLegend');
  const imgEl = document.createElement('dl'); imgEl.className = 'kv'; imgEl.id = 'rtImg'; readEl.after(imgEl);
  const state = { ds: 'visdrone', st: 'all', cur: -1 };
  let items = [], layout = null, ctx = canvas.getContext('2d');

  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  function hex(c) { const m = /^#?([0-9a-f]{6})$/i.exec(c); const v = parseInt(m ? m[1] : '808080', 16); return [(v >> 16) & 255, (v >> 8) & 255, v & 255]; }
  const mix = (a, b, t) => `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * t)).join(',')})`;

  function build() {
    const d = data[state.ds];
    items = d.name.map((n, i) => ({ i, name: n, gt: d.gt[i], base: d.base[i], st: d.static[i], dy: d.dynamic[i], bmean: d.bmean[i], bmax: d.bmax[i], delta: d.static[i] - d.dynamic[i] }));
    items.forEach((it) => { it.g = STRATA.findIndex((s) => s.test(it.base)); });
    items.sort((a, b) => a.g - b.g || b.delta - a.delta || b.base - a.base || (a.name < b.name ? -1 : 1));
  }
  function doLayout() {
    const W = canvas.clientWidth || 800, pitch = W < 520 ? 9 : 14, s = pitch - 2, cols = Math.max(8, Math.floor((W - 4) / pitch));
    let y = 6; const groups = [];
    STRATA.forEach((st, g) => {
      const idx = items.map((it, k) => (it.g === g ? k : -1)).filter((k) => k >= 0);
      if (!idx.length) { groups.push(null); return; }
      const head = y; y += 20;
      const rows = Math.ceil(idx.length / cols);
      groups.push({ g, idx, head, y0: y, rows, start: idx[0] });
      y += rows * pitch + 14;
    });
    layout = { W, H: y, pitch, s, cols, groups };
    const dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(y * dpr); canvas.style.height = y + 'px';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  function pos(k) {
    const g = layout.groups[items[k].g]; const off = k - g.start;
    return { x: 2 + (off % layout.cols) * layout.pitch, y: g.y0 + Math.floor(off / layout.cols) * layout.pitch };
  }
  const inSel = (it) => state.st === 'all' || STRATA[it.g].id === state.st;

  function colour(it) {
    const blue = hex(css('--dti-z') || '#4D8DFF'), red = hex(css('--dti-x') || '#FF4D5E'), tie = hex(css('--slide-line') || '#222F4B'), mute = hex(css('--slide-mute') || '#93A1BD');
    if (it.delta === 0) return mix(tie, mute, 0.2);
    const a = Math.min(4, Math.abs(it.delta)), t = [0, 0.4, 0.6, 0.8, 1][a];
    return mix(tie, it.delta > 0 ? blue : red, t);
  }
  function draw() {
    const { W, H, pitch, s } = layout;
    ctx.clearRect(0, 0, W, H);
    const inkMute = css('--slide-mute') || '#93A1BD', ink = css('--slide-ink') || '#E9EEF8';
    ctx.font = '600 12.5px Bricolage, ui-sans-serif, sans-serif'; ctx.textBaseline = 'alphabetic';
    layout.groups.forEach((g) => {
      if (!g) return;
      const sel = state.st === 'all' || STRATA[g.g].id === state.st;
      ctx.globalAlpha = sel ? 1 : 0.35; ctx.fillStyle = ink;
      ctx.fillText(`${STRATA[g.g].label}: ${nf(g.idx.length)} images`, 2, g.head + 13);
      ctx.globalAlpha = 1;
    });
    for (let k = 0; k < items.length; k++) {
      const it = items[k], p = pos(k), sel = inSel(it);
      ctx.globalAlpha = sel ? 1 : 0.16; ctx.fillStyle = colour(it);
      ctx.fillRect(p.x, p.y, s, s);
    }
    ctx.globalAlpha = 1;
    if (state.cur >= 0) { const p = pos(state.cur); ctx.strokeStyle = ink; ctx.lineWidth = 2; ctx.strokeRect(p.x - 1.5, p.y - 1.5, s + 3, s + 3); }
  }

  function summary() {
    const sel = items.filter(inSel);
    const sum = (f) => sel.reduce((a, it) => a + f(it), 0);
    const gt = sum((x) => x.gt), base = sum((x) => x.base), st = sum((x) => x.st), dy = sum((x) => x.dy);
    const better = sel.filter((x) => x.delta > 0).length, worse = sel.filter((x) => x.delta < 0).length, tie = sel.length - better - worse;
    const mx = Math.max(base, st, dy, 1);
    const bar = (lab, v, col) => `<div class="bar"><span>${lab}</span><div class="track"><div class="fill" style="width:${(100 * v / mx).toFixed(1)}%;background:${col}"></div></div><b>${nf(v)}</b></div>`;
    barsEl.innerHTML = `<div class="note" style="margin:0">Ground-truth boxes missed at confidence 0.25 or more, of ${nf(gt)} boxes in ${nf(sel.length)} images</div>` +
      bar('First pass only', base, 'var(--slide-mute)') + bar('Fixed map', st, 'var(--slide-ink)') + bar('Per-image map', dy, 'var(--h-cv)');
    readEl.innerHTML = `<dt>Images where the per-image map misses fewer</dt><dd>${nf(better)}</dd><dt>Images where it misses more</dt><dd>${nf(worse)}</dd><dt>Images with the same count</dt><dd>${nf(tie)}</dd><dt>Fewer misses overall, per-image against fixed</dt><dd>${nf(st - dy)}</dd>`;
  }
  function note() {
    if (state.ds === 'visdrone') noteEl.innerHTML = 'VisDrone test set, 1,610 images and 75,102 boxes. The totals for all images reproduce Table 5 of the paper (36,989 and 36,233 misses; 513, 73 and 1,024 images). The squares carry no image content: the dataset is not part of this page.';
    else noteEl.innerHTML = 'The results file holds 871 Poppy images, each with at least one ground-truth box (2,970 boxes); the paper states 1,033 test images and does not say why the file has fewer. The paper&rsquo;s 5 against 3 image-level wins is what the file gives. Neither mode reduces the miss count below the first pass here: 499, then 504 and 502.';
    legEl.innerHTML = `<span><i style="background:${mix(hex(css('--slide-line') || '#222F4B'), hex(css('--dti-z') || '#4D8DFF'), 0.8)}"></i>per-image map misses fewer (darker = by more, up to 4 or more)</span><span><i style="background:${mix(hex(css('--slide-line') || '#222F4B'), hex(css('--slide-mute') || '#93A1BD'), 0.2)}"></i>same count</span><span><i style="background:${mix(hex(css('--slide-line') || '#222F4B'), hex(css('--dti-x') || '#FF4D5E'), 1)}"></i>misses more</span>`;
  }
  function detail(k) {
    if (k < 0) { imgEl.innerHTML = '<dt>Image</dt><dd>Point at a square, or focus the plot and use the arrow keys</dd>'; return; }
    const it = items[k];
    imgEl.innerHTML = `<dt>Image</dt><dd style="word-break:break-all">${it.name.replace(/\.rf\.[0-9a-f]+/, '')}</dd><dt>Ground-truth boxes</dt><dd>${it.gt}</dd><dt>Missed by the first pass</dt><dd>${it.base}</dd><dt>Missed with the fixed map</dt><dd>${it.st}</dd><dt>Missed with the per-image map</dt><dd>${it.dy}</dd><dt>Per-image map B, mean and max</dt><dd>${it.bmean.toFixed(2)} and ${it.bmax.toFixed(2)}</dd>`;
  }

  function hit(ev) {
    const r = canvas.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
    for (const g of layout.groups) {
      if (!g) continue;
      if (y >= g.y0 && y < g.y0 + g.rows * layout.pitch) {
        const col = Math.floor((x - 2) / layout.pitch), row = Math.floor((y - g.y0) / layout.pitch);
        if (col < 0 || col >= layout.cols) return -1;
        const k = g.start + row * layout.cols + col; return k < g.start + g.idx.length ? k : -1;
      }
    }
    return -1;
  }
  function showTip(k, ev) {
    if (k < 0) { tip.hidden = true; return; }
    const it = items[k]; const p = pos(k);
    tip.hidden = false; tip.textContent = `${it.base} first-pass misses, ${it.st} fixed, ${it.dy} per-image`;
    const w = canvas.clientWidth; const left = Math.min(w - 200, Math.max(0, p.x - 70)); tip.style.left = left + 'px'; tip.style.top = Math.max(0, p.y - 34) + 'px';
  }
  canvas.addEventListener('pointermove', (e) => { const k = hit(e); if (k !== state.cur) { state.cur = k; draw(); detail(k); } showTip(k, e); });
  canvas.addEventListener('pointerleave', () => { tip.hidden = true; });
  canvas.addEventListener('click', (e) => { const k = hit(e); state.cur = k; draw(); detail(k); showTip(k, e); });
  canvas.addEventListener('keydown', (e) => {
    const n = items.length; if (!n) return; let k = state.cur < 0 ? 0 : state.cur;
    const g = layout.groups[items[k].g], off = k - g.start;
    if (e.key === 'ArrowRight') k = Math.min(n - 1, k + 1);
    else if (e.key === 'ArrowLeft') k = Math.max(0, k - 1);
    else if (e.key === 'ArrowDown') k = Math.min(g.start + g.idx.length - 1, k + layout.cols);
    else if (e.key === 'ArrowUp') k = Math.max(g.start, k - layout.cols);
    else if (e.key === 'Home') k = 0; else if (e.key === 'End') k = n - 1; else return;
    e.preventDefault(); state.cur = k; draw(); detail(k); showTip(k);
  });

  function seg(id, key) {
    const el = document.getElementById(id);
    el.addEventListener('click', (e) => {
      const b = e.target.closest('button'); if (!b) return; state[key] = b.dataset.v;
      [...el.querySelectorAll('button')].forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
      if (key === 'ds') { state.st = 'all'; [...document.getElementById('rtSt').querySelectorAll('button')].forEach((x) => x.setAttribute('aria-pressed', String(x.dataset.v === 'all'))); state.cur = -1; build(); doLayout(); note(); detail(-1); }
      draw(); summary();
    });
  }
  seg('rtDs', 'ds'); seg('rtSt', 'st');
  new ResizeObserver(() => { if (!items.length) return; doLayout(); draw(); }).observe(canvas.parentElement);
  build(); doLayout(); note(); summary(); detail(-1); draw();
}

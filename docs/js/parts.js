// Explorer A: which component matters, measured against what. Explorer A2: the gate strength over training.
// Explorer C (in the findings band): the paper's comparison with nine baseline detectors.
const NS = 'http://www.w3.org/2000/svg';
export function sv(tag, attrs = {}, kids = []) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) { if (attrs[k] !== null && attrs[k] !== undefined) e.setAttribute(k, attrs[k]); }
  for (const c of kids) e.append(c);
  return e;
}
const fmt = (x, d = 2) => (Math.round(x * 10 ** d) / 10 ** d).toFixed(d);
const sgn = (x, d = 2) => (x >= 0 ? '+' : '−') + fmt(Math.abs(x), d);
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
const popstd = (a) => { const m = mean(a); return Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / a.length); };

async function getJSON(url) { const r = await fetch(url); if (!r.ok) throw new Error(url + ' ' + r.status); return r.json(); }

const ORDER = [
  { id: 'baseline', label: 'YOLOv11m, five runs', sub: 'Table 1 and 3 of the paper', kind: 'baseline' },
  { id: 'host', label: 'Frozen host checkpoint', sub: 'baseline run 1, from the run logs', kind: 'host' },
  { id: 'full', label: 'IACD full', sub: 'T = 2, αmax = 0.10', kind: 'runs' },
  { id: 'wo_env', label: 'w/o Environment Analyzer', sub: 'T = 2, αmax = 0.05', kind: 'runs' },
  { id: 'wo_bp', label: 'w/o Blind Spot Predictor', sub: 'T = 2, αmax = 0.05', kind: 'runs' },
  { id: 't1', label: 'w/o iterative (T = 1)', sub: 'T = 1, αmax = 0.05', kind: 'runs' },
  { id: 'alpha05', label: 'αmax = 0.05, T = 2', sub: 'in Table 3 only; no run files', kind: 'paper' },
];
const DOM = {
  poppy: { lo: 88.1, hi: 89.0, step: 0.2, name: 'Poppy' },
  visdrone: { lo: 38.25, hi: 38.95, step: 0.1, name: 'VisDrone' },
};

export async function initParts() {
  const root = document.getElementById('parts');
  if (!root) return;
  const [abl, rep] = await Promise.all([getJSON('data/ablation.json'), getJSON('data/replay.json')]);
  const state = { ds: 'poppy', ref: 'mean', sel: 'full', seed: 1 };
  const chartEl = document.getElementById('partsChart'), readEl = document.getElementById('partsRead'), noteEl = document.getElementById('partsNote'), listEl = document.getElementById('partsVar');

  const D = () => abl.datasets[state.ds];
  const baseline = () => D().paper.baseline[0];                   // [mean, std] of mAP@0.5, five runs
  const host = () => D().host_map50;
  function vals(id) {
    if (id === 'baseline') return null;
    if (id === 'host') return [host()];
    if (id === 'alpha05') return null;
    return D().variants[id].runs.map((r) => r.map50);
  }
  function meanOf(id) {
    if (id === 'baseline') return baseline()[0];
    if (id === 'host') return host();
    if (id === 'alpha05') return D().paper.alpha05[0][0];
    return mean(vals(id));
  }

  // ---- variant buttons
  ORDER.filter((o) => o.kind === 'runs' || o.kind === 'paper').forEach((o) => {
    const b = document.createElement('button'); b.type = 'button'; b.dataset.id = o.id; if (o.kind === 'paper') b.className = 'paperonly';
    b.innerHTML = `<i></i><span>${o.label}</span><small>${o.sub}</small>`;
    b.addEventListener('click', () => { state.sel = o.id; draw(); });
    listEl.append(b);
  });
  function seg(id, key) {
    const el = document.getElementById(id);
    el.addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; state[key] = b.dataset.v; [...el.querySelectorAll('button')].forEach((x) => x.setAttribute('aria-pressed', String(x === b))); draw(); });
  }
  seg('partsDs', 'ds'); seg('partsRef', 'ref');

  function draw() {
    [...listEl.children].forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.id === state.sel)));
    drawChart(); drawRead(); drawNote(); drawReplay();
  }

  // ---- chart
  function drawChart() {
    const W = Math.max(300, chartEl.clientWidth || 640), narrow = W < 560;
    const dom = DOM[state.ds];
    const labW = narrow ? 14 : 214, padR = 16, top = 34, rowH = narrow ? 56 : 44, H = top + ORDER.length * rowH + 58;
    const x = (v) => labW + (v - dom.lo) / (dom.hi - dom.lo) * (W - labW - padR);
    const svg = sv('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `mAP@0.5 on ${dom.name} for the baseline, the frozen host and the IACD variants, one dot per trained run` });
    // grid and ticks
    const g = sv('g', { class: 'grid' }), ax = sv('g', { class: 'ax' });
    for (let v = Math.ceil(dom.lo / dom.step) * dom.step; v <= dom.hi + 1e-9; v += dom.step) {
      g.append(sv('line', { x1: x(v), x2: x(v), y1: top - 6, y2: H - 48 }));
      const t = sv('text', { x: x(v), y: H - 30, 'text-anchor': 'middle' }); t.textContent = fmt(v, 1); ax.append(t);
    }
    const ttl = sv('text', { x: labW, y: H - 8, 'text-anchor': 'start' }); ttl.textContent = 'mAP@0.5 on the test split, percent';
    svg.append(g, ax, ttl);
    // baseline band
    const [bm, bs] = baseline();
    svg.append(sv('rect', { class: 'band-b', x: x(bm - bs), y: top - 6, width: x(bm + bs) - x(bm - bs), height: H - 48 - top + 6 }));
    const lm = sv('line', { class: 'ref-mean' + (state.ref === 'mean' ? ' ref-on' : ''), x1: x(bm), x2: x(bm), y1: top - 6, y2: H - 48 });
    const lh = sv('line', { class: 'ref-host' + (state.ref === 'host' ? ' ref-on' : ''), x1: x(host()), x2: x(host()), y1: top - 6, y2: H - 48 });
    svg.append(lm, lh);
    const t1 = sv('text', { class: 'reflab', x: x(bm), y: top - 14, 'text-anchor': x(bm) - x(host()) > 0 ? 'start' : 'end' }); t1.textContent = ' baseline mean ± std ';
    const t2 = sv('text', { class: 'reflab', x: x(host()), y: top - 14, 'text-anchor': x(host()) >= x(bm) ? 'start' : 'end' }); t2.textContent = ' frozen host ';
    svg.append(t1, t2);
    // rows
    ORDER.forEach((o, i) => {
      const y0 = top + i * rowH, yc = y0 + (narrow ? 36 : rowH / 2 - 2);
      const sel = o.id === state.sel;
      const hit = sv('rect', { class: 'rowhit' + (sel ? ' rowsel' : ''), x: 0, y: y0, width: W, height: rowH, tabindex: o.kind === 'runs' || o.kind === 'paper' ? 0 : null });
      if (sel) hit.setAttribute('fill', 'var(--paper-2)');
      if (o.kind === 'runs' || o.kind === 'paper') { hit.addEventListener('click', () => { state.sel = o.id; draw(); }); hit.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); state.sel = o.id; draw(); } }); hit.setAttribute('role', 'button'); hit.setAttribute('aria-label', o.label + ', ' + o.sub); }
      svg.append(hit);
      if (narrow) {
        const l = sv('text', { class: 'rowlab', x: 6, y: y0 + 18 }); l.textContent = o.label; const s = sv('text', { class: 'rowsub', x: 6, y: y0 + 33 }); s.textContent = o.sub; svg.append(l, s);
      } else {
        const l = sv('text', { class: 'rowlab', x: 4, y: yc - 3 }); l.textContent = o.label; const s = sv('text', { class: 'rowsub', x: 4, y: yc + 12 }); s.textContent = o.sub; svg.append(l, s);
      }
      const dim = !sel && (o.kind === 'runs' || o.kind === 'paper');
      if (o.kind === 'baseline') {
        svg.append(sv('line', { x1: x(bm - bs), x2: x(bm + bs), y1: yc, y2: yc, stroke: 'var(--ink-mute)', 'stroke-width': 2 }), sv('circle', { cx: x(bm), cy: yc, r: 5.5, class: 'base-pt' }));
      } else if (o.kind === 'host') {
        svg.append(sv('circle', { cx: x(host()), cy: yc, r: 6, fill: 'var(--paper)', stroke: 'var(--ink)', 'stroke-width': 2 }));
      } else if (o.kind === 'runs') {
        const v = D().variants[o.id].runs;
        v.forEach((r, k) => {
          const c = sv('circle', { cx: x(r.map50), cy: yc + (k - 1) * 6, r: 5.5, class: 'dot' + (dim ? ' dim' : '') });
          const t = sv('title'); t.textContent = `seed ${r.seed}: mAP@0.5 ${fmt(r.map50, 3)}, ${r.epochs} epochs trained`; c.append(t); svg.append(c);
        });
        svg.append(sv('line', { x1: x(mean(v.map((r) => r.map50))), x2: x(mean(v.map((r) => r.map50))), y1: yc - 14, y2: yc + 14, class: 'mean' + (dim ? ' dim' : '') }));
      } else {
        const m = D().paper.alpha05[0][0]; const s = 7;
        const p = sv('path', { d: `M${x(m)},${yc - s} L${x(m) + s},${yc} L${x(m)},${yc + s} L${x(m) - s},${yc} Z`, class: 'hollow' });
        const t = sv('title'); t.textContent = `Table 3 of the paper: ${fmt(m)}; no run files in outputs/`; p.append(t); svg.append(p);
      }
    });
    chartEl.replaceChildren(svg, Object.assign(document.createElement('p'), { className: 'note', innerHTML: 'Dots: one trained run each (seeds 42, 123, 456), stacked a few pixels apart. Bar: their mean. Open diamond: a number printed in Table 3 with no run files behind it. Grey band: the baseline’s mean ± one standard deviation over five runs, as printed in the paper.' }));
  }

  // ---- readout
  function drawRead() {
    const id = state.sel, ref = state.ref === 'mean' ? baseline()[0] : host();
    const refName = state.ref === 'mean' ? 'the five-run baseline mean' : 'the frozen host checkpoint';
    const m = meanOf(id);
    let html = '';
    const other = state.ref === 'mean' ? host() : baseline()[0];
    const otherName = state.ref === 'mean' ? 'the frozen host' : 'the five-run mean';
    if (id === 'alpha05') {
      html = `<div><div class="big">${sgn(m - ref)}<small>points</small></div><div class="lab">Table 3 value ${fmt(m)} against ${refName} (${fmt(ref, 3)}). Against ${otherName}: ${sgn(m - other)}.</div></div>
              <div><div class="big">${fmt(m)}</div><div class="lab">as printed; standard deviation printed ${fmt(D().paper.alpha05[0][1])}. The repository has no run files for this row.</div></div>
              <div><div class="big">0.05<small>αmax</small></div><div class="lab">with T = 2: the like-for-like reference for the three component ablations, whose runs also use αmax = 0.05</div></div>`;
    } else {
      const v = D().variants[id], xs = v.runs.map((r) => r.map50), sd = popstd(xs), pr = D().paper[id][0];
      html = `<div><div class="big">${sgn(m - ref)}<small>points</small></div><div class="lab">mean of three seeds (${fmt(m, 3)}) against ${refName} (${fmt(ref, 3)}). Against ${otherName}: ${sgn(m - other)}.</div></div>
              <div><div class="big">${fmt(sd, 3)}<small>std</small></div><div class="lab">spread of the three seeds (population standard deviation). The paper prints ${fmt(pr[0])} ± ${fmt(pr[1])}.</div></div>
              <div><div class="big">${v.runs[0].alpha_max.toFixed(2)}<small>αmax</small></div><div class="lab">T = ${v.runs[0].rounds}, from the <code>args.yaml</code> of each run. All runs wrap the same frozen checkpoint (${v.runs[0].yolo_weights.slice(1).join('/')}).</div></div>`;
    }
    readEl.innerHTML = html;
  }

  function drawNote() {
    const ds = state.ds, dom = DOM[ds];
    const [bm, bs] = baseline(), h = host();
    const means = ['full', 'wo_env', 'wo_bp', 't1'].map((id) => mean(vals(id)));
    const sds = ['full', 'wo_env', 'wo_bp', 't1'].map((id) => popstd(vals(id)));
    const all = ['full', 'wo_env', 'wo_bp', 't1'].flatMap((id) => vals(id));
    const outside = all.every((v) => v > bm + bs), inside = all.every((v) => Math.abs(v - bm) <= bs);
    const span = Math.max(...means) - Math.min(...means);
    const where = outside ? `every IACD run lies above the baseline band (${fmt(bm - bs)} to ${fmt(bm + bs)})` : inside ? `every IACD run lies inside the baseline band (${fmt(bm - bs)} to ${fmt(bm + bs)}), close to its mean` : 'the IACD runs lie partly inside the baseline band';
    noteEl.innerHTML = `
      <p><b>Position.</b> On ${dom.name}, ${where}. Against the frozen host they sit ${sgn(Math.min(...means) - h)} to ${sgn(Math.max(...means) - h)} points away.</p>
      <p><b>What varies.</b> The five baseline runs retrain the whole detector. The three seeds of each IACD variant all start from one frozen checkpoint, the best baseline run (${fmt(h, 2)}), and retrain only the Hider, so their spread (${fmt(Math.min(...sds), 3)} to ${fmt(Math.max(...sds), 3)}) is not the same kind of spread as the baseline&rsquo;s ${fmt(bs)}.</p>
      <p><b>Between variants.</b> The four variants&rsquo; means span ${fmt(span, 3)} points. The paper reads their order as the contribution of each component. In the run files the three component ablations use αmax = 0.05 and the full model 0.10; the row for αmax = 0.05 with T = 2 would be their like-for-like reference, and only its Table 3 value is available.</p>`;
  }

  // ---- replay of the gate strength
  const repEl = document.getElementById('replayChart'), repRead = document.getElementById('replayRead'), epochEl = document.getElementById('replayEpoch');
  const repSeg = document.getElementById('replaySeed');
  repSeg.addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; state.seed = +b.dataset.v; [...repSeg.querySelectorAll('button')].forEach((x) => x.setAttribute('aria-pressed', String(x === b))); drawReplay(true); });
  epochEl.addEventListener('input', () => drawReplay(false));
  let lastKey = '';
  function drawReplay(reset) {
    const vid = state.sel === 'alpha05' ? 'full' : state.sel;
    const run = rep[`${vid}/${state.ds}/${state.seed}`];
    const n = run.alpha_p3.length, key = `${vid}/${state.ds}/${state.seed}`;
    epochEl.max = String(n);
    if (key !== lastKey) { epochEl.value = String(Math.min(n, Math.max(1, +epochEl.value))); lastKey = key; }
    const ep = Math.min(n, +epochEl.value);
    const W = Math.max(280, repEl.clientWidth || 560), H = 248, L = 46, R = 12, T = 22, B = 52;
    const cap = run.alpha_max, ymax = cap * 1.2;
    const X = (e) => L + (e - 1) / Math.max(1, n - 1) * (W - L - R), Y = (a) => T + (1 - a / ymax) * (H - T - B);
    const svg = sv('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Gate strength alpha of the P3 attention gate against training epoch, rising to its cap of ${cap}` });
    const g = sv('g', { class: 'grid' }), ax = sv('g', { class: 'ax' });
    [0, cap / 2, cap].forEach((a) => { g.append(sv('line', { x1: L, x2: W - R, y1: Y(a), y2: Y(a) })); const t = sv('text', { x: L - 6, y: Y(a) + 4, 'text-anchor': 'end' }); t.textContent = fmt(a, 2); ax.append(t); });
    const step = n > 150 ? 50 : 20;
    for (let e = 0; e <= n; e += step) { const ee = Math.max(1, e); const t = sv('text', { x: X(ee), y: H - 32, 'text-anchor': 'middle' }); t.textContent = String(e || 1); ax.append(t); }
    const xt = sv('text', { x: (L + W - R) / 2, y: H - 8, 'text-anchor': 'middle' }); xt.textContent = 'training epoch';
    svg.append(g, ax, xt);
    svg.append(sv('line', { class: 'capline', x1: L, x2: W - R, y1: Y(cap), y2: Y(cap) }));
    const cl = sv('text', { x: W - R, y: Y(cap) - 6, 'text-anchor': 'end' }); cl.textContent = `cap αmax = ${cap.toFixed(2)}`; svg.append(cl);
    svg.append(sv('path', { class: 'curve', d: run.alpha_p3.map((a, i) => `${i ? 'L' : 'M'}${X(i + 1).toFixed(1)},${Y(a).toFixed(1)}`).join('') }));
    const a = run.alpha_p3[ep - 1];
    svg.append(sv('line', { class: 'cursor', x1: X(ep), x2: X(ep), y1: T - 6, y2: H - B }), sv('circle', { class: 'cur-dot', cx: X(ep), cy: Y(a), r: 5.5 }));
    repEl.replaceChildren(svg);
    const e99 = run.alpha_p3.findIndex((v) => v >= 0.99 * cap) + 1;
    repRead.innerHTML = `<dt>Epoch</dt><dd>${ep} of ${n}</dd><dt>α of the P3 gate</dt><dd>${a.toFixed(4)}</dd><dt>Most a feature can grow</dt><dd>×${(1 + a).toFixed(3)}</dd><dt>Reached 99% of the cap</dt><dd>epoch ${e99}</dd><dt>Hider loss</dt><dd>${run.hider[ep - 1].toFixed(4)}</dd><dt>Detection loss</dt><dd>${run.det[ep - 1].toFixed(2)}</dd><dt>Gate loss</dt><dd>${run.gate[ep - 1].toFixed(2)}</dd>`;
    const extra = document.getElementById('replayNote');
    if (extra) extra.textContent = `In all 24 logged runs α reaches 99 percent of its cap within the first 70 epochs (epoch 65 to 67 on Poppy, 26 to 27 on VisDrone) and then stays there, so the cap, not the learning, sets how hard the gates push. Only the P3 gate is logged.`;
  }

  new ResizeObserver(() => { drawChart(); drawReplay(false); }).observe(chartEl);
  draw();
}

// ---------------- comparison with the nine baselines (paper Tables 1 and 2) ----------------
const CMP = {
  poppy: { lo: 85, hi: 89.5, ticks: [85, 86, 87, 88, 89], rows: [
    ['YOLOv8n', 85.95, 0.19], ['YOLOv8s', 86.98, 0.15], ['YOLOv8m', 87.86, 0.21], ['YOLOv10s', 86.82, 0.39], ['YOLOv10m', 87.72, 0.13],
    ['YOLOv11s', 87.21, 0.21], ['YOLOv11m', 88.40, 0.20], ['RT-DETR-L', 86.12, 0.24], ['RT-DETR-X', 86.21, 0.17], ['IACD (frozen YOLOv11m host)', 88.87, 0.02]] },
  visdrone: { lo: 28, hi: 40, ticks: [28, 30, 32, 34, 36, 38, 40], rows: [
    ['YOLOv8n', 29.87, 0.15], ['YOLOv8s', 34.16, 0.43], ['YOLOv8m', 36.99, 0.33], ['YOLOv10s', 34.21, 0.08], ['YOLOv10m', 37.32, 0.36],
    ['YOLOv11s', 34.06, 0.16], ['YOLOv11m', 38.59, 0.27], ['RT-DETR-L', 30.77, 1.06], ['RT-DETR-X', 31.65, 0.78], ['IACD (frozen YOLOv11m host)', 38.65, 0.00]] },
};
export function initCompare() {
  const el = document.getElementById('cmpChart'); if (!el) return;
  let ds = 'poppy';
  const segEl = document.getElementById('cmpDs');
  segEl.addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; ds = b.dataset.v; [...segEl.querySelectorAll('button')].forEach((x) => x.setAttribute('aria-pressed', String(x === b))); draw(); });
  function draw() {
    const c = CMP[ds], W = Math.max(300, el.clientWidth || 640), narrow = W < 560, labW = narrow ? 120 : 210, padR = 14, rowH = 30, top = 8, H = top + c.rows.length * rowH + 52;
    const rows = c.rows.slice().sort((a, b) => b[1] - a[1]);
    const x = (v) => labW + (v - c.lo) / (c.hi - c.lo) * (W - labW - padR);
    const svg = sv('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `mAP@0.5 on ${DOM[ds].name} of nine baseline detectors and IACD, mean with standard deviation` });
    const g = sv('g', { class: 'grid' }), ax = sv('g', { class: 'ax' });
    c.ticks.forEach((v) => { g.append(sv('line', { x1: x(v), x2: x(v), y1: top, y2: H - 46 })); const t = sv('text', { x: x(v), y: H - 30, 'text-anchor': 'middle' }); t.textContent = String(v); ax.append(t); });
    svg.append(g, ax);
    rows.forEach(([n, m, s], i) => {
      const y = top + i * rowH + rowH / 2, iacd = n.startsWith('IACD');
      const l = sv('text', { class: 'rowlab', x: 4, y: y + 4, style: iacd ? 'fill:var(--acc);font-weight:700' : '' }); l.textContent = n; svg.append(l);
      const bar = sv('line', { class: 'errbar', x1: x(m - s), x2: x(m + s), y1: y, y2: y }); svg.append(bar);
      const d = sv('circle', { cx: x(m), cy: y, r: iacd ? 6 : 5, class: iacd ? 'iacd-pt' : 'base-pt' });
      const t = sv('title'); t.textContent = `${n}: ${m.toFixed(2)} ± ${s.toFixed(2)}`; d.append(t); svg.append(d);
      const flip = x(m + s) + 8 + 70 > W; const v = sv('text', { x: flip ? x(m - s) - 8 : x(m + s) + 8, y: y + 4, 'text-anchor': flip ? 'end' : 'start' }); v.textContent = `${m.toFixed(2)} ± ${s.toFixed(2)}`; svg.append(v);
    });
    const tt = sv('text', { x: labW, y: H - 8, 'text-anchor': 'start' }); tt.textContent = 'mAP@0.5, percent';
    svg.append(tt);
    el.replaceChildren(svg);
  }
  new ResizeObserver(draw).observe(el);
  draw();
}

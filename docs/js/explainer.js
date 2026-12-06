// Seeker and Hider on a toy field. Everything here is an invented illustration of the paper's Eq. 2 and Eq. 3;
// none of it is data. The visibility rule and the canopy are made up so that the mechanism can be touched.

export const VIRIDIS = [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]];
export function viridis(t) {
  t = Math.max(0, Math.min(1, t)) * (VIRIDIS.length - 1);
  const i = Math.min(VIRIDIS.length - 2, Math.floor(t)), f = t - i, a = VIRIDIS[i], b = VIRIDIS[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
const rgb = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;

const COLS = 16, ROWS = 10, CELL = 40;
const NS = 'http://www.w3.org/2000/svg';
const SEE_THRESHOLD = 0.55;   // a mark is seen when the local suitability for hiding is below this
const SIGMA_D = 1.25;         // spread of one detection in the coverage map, in cells

function S(x, y) {            // invented suitability field: two canopy patches and a hedge
  const g = (cx, cy, s, a) => a * Math.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s)));
  let v = 0.08 + 0.035 * Math.sin(0.9 * x) * Math.cos(0.7 * y);
  v += g(4.6, 3.3, 1.9, 0.9) + g(11.6, 6.9, 2.1, 0.88);
  v += 0.5 * Math.exp(-(((x - 8.7) / 0.62) ** 2)) * (y > 0.6 && y < 9.4 ? 1 : 0.2);
  return Math.max(0, Math.min(1, v));
}

const STEPS = [
  { t: 'A field with places to hide', k: 'Ground cover', lo: '0', hi: '1',
    p: 'Dark green is canopy and the thin strip is a hedge. Three marks stand for targets. Drag them, or focus one and use the arrow keys.', eq: '' },
  { t: 'The Seeker looks at appearance', k: 'Seeker coverage D', lo: '0', hi: '1',
    p: 'A mark in the open is easy to see, so the Seeker boxes it and the places it has looked at light up. A mark under canopy blends in and goes unseen: the dashed box is a miss.', eq: 'D = Gaussian blur of the Seeker&rsquo;s detections' },
  { t: 'The Hider asks where it would hide', k: 'Suitability S', lo: '0', hi: '1',
    p: 'Ignoring the marks, the Hider scores every place for how well it conceals things. Canopy and hedge score high. In the paper this map is built from texture, edge and context.', eq: 'S = w<sub>t</sub> S<sub>t</sub> + w<sub>e</sub> S<sub>e</sub> + w<sub>c</sub> S<sub>c</sub>' },
  { t: 'Suitable and unseen: a blind spot', k: 'Blind-spot map B', lo: '0', hi: '1',
    p: 'High suitability and low coverage give a blind spot. Where the Seeker already looked, D cancels the suitability. The unseen mark sits in the brightest region.', eq: 'B = S &#8857; (1 &minus; D)  (toy version of Eq. 2, learned term left out)' },
  { t: 'Look again, a little harder', k: 'Largest possible feature gain', lo: '&times;1.00', hi: '&times;1.10',
    p: 'The detector&rsquo;s own features are scaled up where B is high, by at most ten percent, and the frozen head runs a second time. It is a nudge, not a new detector. How much it recovers is measured on real data in the next sections.', eq: 'feature &times; (1 + &alpha; G B) &le; feature &times; 1.10' },
];

export function initExplainer() {
  const svg = document.getElementById('toy');
  if (!svg) return;
  const bar = document.getElementById('toyBar'), keyEl = document.getElementById('toyKey');
  const stepsEl = document.getElementById('toySteps');
  const titleEl = document.getElementById('toyTitle'), textEl = document.getElementById('toyText'), eqEl = document.getElementById('toyEq'), dynEl = document.getElementById('toyDyn');
  const probe = document.getElementById('toyProbe');
  const ink = () => getComputedStyle(document.documentElement).getPropertyValue('--slide-ink').trim() || '#E9EEF8';

  // legend bar
  const bx = bar.getContext('2d');
  for (let i = 0; i < 180; i++) { bx.fillStyle = rgb(viridis(i / 179)); bx.fillRect(i, 0, 1, 10); }

  const marks = [{ x: 2.3, y: 7.6 }, { x: 13.4, y: 2.3 }, { x: 4.7, y: 3.4 }];
  let step = 0, drag = -1;

  // cells
  const cells = [];
  const gCells = document.createElementNS(NS, 'g'); svg.append(gCells);
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    const e = document.createElementNS(NS, 'rect');
    e.setAttribute('x', c * CELL); e.setAttribute('y', r * CELL); e.setAttribute('width', CELL + 0.5); e.setAttribute('height', CELL + 0.5); e.setAttribute('class', 'cell');
    e.dataset.c = c; e.dataset.r = r; gCells.append(e); cells.push(e);
  }
  const gDet = document.createElementNS(NS, 'g'); svg.append(gDet);
  const gMarks = document.createElementNS(NS, 'g'); svg.append(gMarks);
  const markEls = marks.map((m, i) => {
    const g = document.createElementNS(NS, 'g'); g.setAttribute('class', 'mark'); g.setAttribute('tabindex', '0'); g.setAttribute('role', 'slider');
    g.setAttribute('aria-label', `Mark ${i + 1}: drag, or use the arrow keys`); g.setAttribute('aria-valuetext', '');
    const ring = document.createElementNS(NS, 'circle'); ring.setAttribute('r', 15); ring.setAttribute('fill', 'rgba(0,0,0,0)'); ring.setAttribute('class', 'ring'); ring.setAttribute('stroke', 'rgba(255,255,255,0)');
    const dot = document.createElementNS(NS, 'circle'); dot.setAttribute('r', 7.5); dot.setAttribute('fill', 'var(--h-cv)'); dot.setAttribute('stroke', '#fff'); dot.setAttribute('stroke-width', 1.6);
    const tx = document.createElementNS(NS, 'text'); tx.textContent = String(i + 1); tx.setAttribute('x', 12); tx.setAttribute('y', -10); tx.setAttribute('class', 'n');
    g.append(ring, dot, tx); gMarks.append(g);
    g.addEventListener('pointerdown', (e) => { drag = i; g.setPointerCapture(e.pointerId); g.focus(); e.preventDefault(); });
    g.addEventListener('pointermove', (e) => { if (drag === i) moveTo(i, e); });
    g.addEventListener('pointerup', () => { drag = -1; });
    g.addEventListener('keydown', (e) => {
      const d = { ArrowLeft: [-0.25, 0], ArrowRight: [0.25, 0], ArrowUp: [0, -0.25], ArrowDown: [0, 0.25] }[e.key];
      if (!d) return; e.preventDefault(); marks[i].x = Math.max(0.3, Math.min(COLS - 0.3, marks[i].x + d[0])); marks[i].y = Math.max(0.3, Math.min(ROWS - 0.3, marks[i].y + d[1])); render();
    });
    return g;
  });
  function moveTo(i, e) {
    const r = svg.getBoundingClientRect(), k = 640 / r.width;
    marks[i].x = Math.max(0.3, Math.min(COLS - 0.3, (e.clientX - r.left) * k / CELL));
    marks[i].y = Math.max(0.3, Math.min(ROWS - 0.3, (e.clientY - r.top) * k / CELL));
    render();
  }

  function fields() {
    const seen = marks.map((m) => S(m.x, m.y) < SEE_THRESHOLD);
    const Dm = (x, y) => { let d = 0; marks.forEach((m, i) => { if (seen[i]) d = Math.max(d, Math.exp(-(((x - m.x) ** 2 + (y - m.y) ** 2) / (2 * SIGMA_D ** 2)))); }); return d; };
    return { seen, Dm };
  }

  function render() {
    const { seen, Dm } = fields();
    const green = [48, 150, 102], base = [13, 20, 36];
    cells.forEach((e) => {
      const c = +e.dataset.c, r = +e.dataset.r, x = c + 0.5, y = r + 0.5;
      const s = S(x, y), d = Dm(x, y), b = s * (1 - d);
      let col;
      if (step === 0) { const a = Math.min(1, s * 0.95); col = rgb([base[0] + (green[0] - base[0]) * a, base[1] + (green[1] - base[1]) * a, base[2] + (green[2] - base[2]) * a]); }
      else if (step === 1) col = rgb(viridis(d), 0.15 + 0.85 * Math.min(1, d * 1.2));
      else if (step === 2) col = rgb(viridis(s));
      else if (step === 3) col = rgb(viridis(b));
      else col = rgb(viridis(b));      // step 4 uses the same B, read as a gain of 1 + 0.10 B
      e.setAttribute('fill', col);
    });
    // detections
    gDet.textContent = '';
    marks.forEach((m, i) => {
      const w = 34;
      const box = document.createElementNS(NS, 'rect');
      box.setAttribute('x', m.x * CELL - w / 2); box.setAttribute('y', m.y * CELL - w / 2); box.setAttribute('width', w); box.setAttribute('height', w);
      box.setAttribute('rx', 3);
      if (step === 1 || step === 3) { box.setAttribute('class', seen[i] ? 'detbox' : 'missbox'); gDet.append(box); }
      if (step === 4) {
        const bAt = S(m.x, m.y) * (1 - Dm(m.x, m.y));
        const t = document.createElementNS(NS, 'text'); t.setAttribute('x', m.x * CELL + 14); t.setAttribute('y', m.y * CELL + 24);
        t.textContent = `at most ×${(1 + 0.1 * bAt).toFixed(2)}`;
        t.setAttribute('style', 'paint-order:stroke;stroke:#070B14;stroke-width:3px;stroke-linejoin:round');
        gDet.append(t);
        box.setAttribute('class', bAt > 0.4 ? 'foundbox' : 'detbox'); gDet.append(box);
      }
      markEls[i].setAttribute('transform', `translate(${m.x * CELL},${m.y * CELL})`);
      markEls[i].setAttribute('aria-valuetext', `at column ${m.x.toFixed(1)}, row ${m.y.toFixed(1)}; ${seen[i] ? 'seen by the Seeker' : 'not seen by the Seeker'}`);
    });
    // dynamic sentence
    const hidden = marks.map((m, i) => i).filter((i) => !seen[i]);
    const sA = (i) => S(marks[i].x, marks[i].y).toFixed(2);
    if (step === 0) dynEl.textContent = hidden.length ? `Under canopy (suitability above ${SEE_THRESHOLD}), the Seeker would miss ${hidden.map((i) => 'mark ' + (i + 1)).join(' and ')}.` : 'All three marks are in the open, so the Seeker would see them all. Drag one under the canopy.';
    else if (step === 1) dynEl.textContent = marks.map((m, i) => `Mark ${i + 1}: ${seen[i] ? 'seen' : 'missed'} (visibility ${(100 * (1 - S(m.x, m.y))).toFixed(0)} percent)`).join('; ') + '. Toy rule: seen when visibility is above ' + Math.round(100 * (1 - SEE_THRESHOLD)) + ' percent.';
    else if (step === 2) dynEl.textContent = marks.map((m, i) => `Mark ${i + 1}: S = ${sA(i)}`).join('; ') + '.';
    else if (step === 3) dynEl.textContent = marks.map((m, i) => `Mark ${i + 1}: B = ${(S(m.x, m.y) * (1 - fields().Dm(m.x, m.y))).toFixed(2)}`).join('; ') + '. A missed mark keeps its full suitability; a seen one is cancelled.';
    else dynEl.textContent = 'Largest gain at each mark if the gate passes everything (G = 1): ' + marks.map((m, i) => `mark ${i + 1} ×${(1 + 0.1 * S(m.x, m.y) * (1 - Dm(m.x, m.y))).toFixed(3)}`).join(', ') + '.';
  }

  function setStep(k) {
    step = k;
    [...stepsEl.querySelectorAll('button')].forEach((b) => b.setAttribute('aria-pressed', String(+b.dataset.k === k)));
    const s = STEPS[k];
    titleEl.textContent = s.t; textEl.textContent = s.p; eqEl.innerHTML = s.eq; keyEl.textContent = s.k;
    const lg = bar.parentElement.children; lg[0].innerHTML = s.lo; lg[2].innerHTML = s.hi;
    bar.style.opacity = k === 0 ? 0.25 : 1;
    render();
  }
  stepsEl.addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) setStep(+b.dataset.k); });

  svg.addEventListener('pointermove', (e) => {
    if (drag >= 0) return;
    const r = svg.getBoundingClientRect(), k = 640 / r.width;
    const c = Math.floor((e.clientX - r.left) * k / CELL), rr = Math.floor((e.clientY - r.top) * k / CELL);
    if (c < 0 || rr < 0 || c >= COLS || rr >= ROWS) return;
    const { Dm } = fields(); const x = c + 0.5, y = rr + 0.5, s = S(x, y), d = Dm(x, y);
    probe.innerHTML = `<dt>Cell under the pointer</dt><dd>column ${c + 1}, row ${rr + 1}</dd><dt>S</dt><dd>${s.toFixed(2)}</dd><dt>D</dt><dd>${d.toFixed(2)}</dd><dt>B</dt><dd>${(s * (1 - d)).toFixed(2)}</dd>`;
  });
  setStep(0);
}

// Schematic planes. These are drawings of what the paper describes, not data. Each carries the word
// "schematic" on the plane itself so that a screenshot cannot be mistaken for a result.

const W = 462, H = 480;

function rng(seed) { // mulberry32, deterministic
  let a = seed >>> 0;
  return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

function frame(ctx, title, sub, hex) {
  ctx.fillStyle = 'rgba(12,19,35,0.86)';
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = 'rgba(255,255,255,0.055)';
  ctx.lineWidth = 1;
  for (let i = 1; i < 20; i++) {           // coarse lattice that stands in for the 80 by 80 grid
    ctx.beginPath(); ctx.moveTo(i * W / 20, 0); ctx.lineTo(i * W / 20, H); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, i * H / 20); ctx.lineTo(W, i * H / 20); ctx.stroke();
  }
  ctx.setLineDash([9, 7]);
  ctx.strokeStyle = hex; ctx.globalAlpha = 0.85; ctx.lineWidth = 2.5;
  ctx.strokeRect(4, 4, W - 8, H - 8);
  ctx.setLineDash([]); ctx.globalAlpha = 1;
  ctx.font = '640 22px Bricolage, ui-sans-serif, system-ui, sans-serif';
  ctx.fillStyle = '#E9EEF8'; ctx.textBaseline = 'top';
  ctx.fillText(title, 20, 18);
  ctx.font = '500 15px Bricolage, ui-sans-serif, system-ui, sans-serif';
  ctx.fillStyle = '#93A1BD';
  ctx.fillText(sub, 20, 48);
  ctx.textBaseline = 'alphabetic';
  ctx.font = '600 15px Bricolage, ui-sans-serif, system-ui, sans-serif';
  ctx.fillStyle = hex;
  ctx.fillText('schematic, not data', 20, H - 18);
}

function texture(ctx, hex) {
  const r = rng(11);
  ctx.fillStyle = hex;
  // background: a fine lattice of dots
  ctx.globalAlpha = 0.14;
  for (let y = 84; y < H - 40; y += 12) for (let x = 14; x < W - 10; x += 12) { ctx.beginPath(); ctx.arc(x, y, 1.6, 0, 7); ctx.fill(); }
  // three 3x3 kernels with dilation 1, 2, 4
  const spots = [[110, 190, 1], [260, 250, 2], [150, 370, 4]];
  for (const [cx, cy, d] of spots) {
    const s = 9 * d;
    ctx.globalAlpha = 0.18; ctx.fillRect(cx - s * 1.5, cy - s * 1.5, s * 3, s * 3);
    ctx.globalAlpha = 0.95;
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) { ctx.beginPath(); ctx.arc(cx + i * s, cy + j * s, 4.2, 0, 7); ctx.fill(); }
    ctx.font = '600 14px Bricolage, sans-serif'; ctx.globalAlpha = 1;
    ctx.fillText('dilation ' + d, cx - s * 1.5, cy + s * 1.5 + 18);
  }
  // irregular texture cloud
  ctx.globalAlpha = 0.5;
  for (let k = 0; k < 140; k++) { const x = 280 + (r() - 0.3) * 150, y = 140 + (r() - 0.5) * 120; ctx.beginPath(); ctx.arc(x, y, 1.5 + r() * 2.2, 0, 7); ctx.fill(); }
  ctx.globalAlpha = 1;
}

function edge(ctx, hex) {
  const r = rng(23);
  ctx.strokeStyle = hex; ctx.lineCap = 'round';
  for (let k = 0; k < 230; k++) {
    const x = 20 + r() * (W - 40), y = 80 + r() * (H - 130);
    const dens = Math.exp(-(((x - 300) / 120) ** 2 + ((y - 290) / 110) ** 2));   // a patch of high clutter
    if (r() > 0.18 + 0.82 * dens) continue;
    const a = (r() - 0.5) * 1.6 + (r() > 0.5 ? 0.9 : -0.9);
    const l = 8 + r() * 16;
    ctx.globalAlpha = 0.25 + 0.7 * dens; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(x - Math.cos(a) * l / 2, y - Math.sin(a) * l / 2); ctx.lineTo(x + Math.cos(a) * l / 2, y + Math.sin(a) * l / 2); ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = hex; ctx.font = '600 14px Bricolage, sans-serif';
  ctx.fillText('3 x 3 kernels, dense where edges clutter', 20, 78);
}

function context(ctx, hex) {
  const g = ctx.createRadialGradient(150, 250, 10, 150, 250, 190);
  g.addColorStop(0, 'rgba(77,141,255,0.62)'); g.addColorStop(0.55, 'rgba(77,141,255,0.22)'); g.addColorStop(1, 'rgba(77,141,255,0)');
  ctx.fillStyle = g; ctx.fillRect(0, 70, W, H - 110);
  const g2 = ctx.createRadialGradient(340, 330, 6, 340, 330, 110);
  g2.addColorStop(0, 'rgba(77,141,255,0.5)'); g2.addColorStop(1, 'rgba(77,141,255,0)');
  ctx.fillStyle = g2; ctx.fillRect(0, 70, W, H - 110);
  ctx.fillStyle = hex; ctx.globalAlpha = 0.9;
  ctx.font = '600 14px Bricolage, sans-serif';
  // global pooled vector
  for (let i = 0; i < 12; i++) ctx.fillRect(300 + i * 12, 96, 8, 10 + 26 * Math.abs(Math.sin(i * 1.7)));
  ctx.fillText('global vector', 300, 78);
  ctx.globalAlpha = 1;
  ctx.fillText('local 3 x 3 plus global context', 20, 78);
}

function cover(ctx) {
  const blobs = [[120, 190, 46], [300, 230, 40], [250, 370, 52]];
  for (const [x, y, s] of blobs) {
    const g = ctx.createRadialGradient(x, y, 2, x, y, s * 1.9);
    g.addColorStop(0, 'rgba(233,238,248,0.95)'); g.addColorStop(0.4, 'rgba(120,170,255,0.5)'); g.addColorStop(1, 'rgba(77,141,255,0)');
    ctx.fillStyle = g; ctx.fillRect(x - s * 2, y - s * 2, s * 4, s * 4);
    ctx.strokeStyle = 'rgba(233,238,248,0.9)'; ctx.lineWidth = 2; ctx.strokeRect(x - s * 0.55, y - s * 0.45, s * 1.1, s * 0.9);
  }
  ctx.fillStyle = '#93A1BD'; ctx.font = '500 14px Bricolage, sans-serif';
  ctx.fillText('boxes of the first pass, blurred', 20, 78);
}

function amp(ctx, hex) {
  // three neck feature maps (P3, P4, P5) drawn as slightly offset tiles
  const tiles = [['P3', 70, 150, 190], ['P4', 150, 200, 150], ['P5', 230, 250, 110]];
  tiles.forEach(([n, x, y, s], i) => {
    ctx.fillStyle = `rgba(233,238,248,${0.10 + i * 0.04})`; ctx.fillRect(x, y, s, s);
    ctx.strokeStyle = 'rgba(233,238,248,0.55)'; ctx.lineWidth = 1.5; ctx.strokeRect(x, y, s, s);
    ctx.strokeStyle = 'rgba(233,238,248,0.18)';
    for (let k = 1; k < 8; k++) { ctx.beginPath(); ctx.moveTo(x + k * s / 8, y); ctx.lineTo(x + k * s / 8, y + s); ctx.stroke(); ctx.beginPath(); ctx.moveTo(x, y + k * s / 8); ctx.lineTo(x + s, y + k * s / 8); ctx.stroke(); }
    ctx.fillStyle = '#E9EEF8'; ctx.font = '600 14px Bricolage, sans-serif'; ctx.fillText(n, x + 6, y + 18);
  });
  // a glow where B is high
  const g = ctx.createRadialGradient(130, 250, 2, 130, 250, 62);
  g.addColorStop(0, 'rgba(255,100,119,0.85)'); g.addColorStop(1, 'rgba(255,100,119,0)');
  ctx.fillStyle = g; ctx.fillRect(60, 180, 140, 140);
  ctx.fillStyle = '#E9EEF8'; ctx.font = '620 19px Bricolage, sans-serif';
  ctx.fillText('feature × (1 + α · G · B)', 20, 78 + 4);
  ctx.fillStyle = '#93A1BD'; ctx.font = '500 15px Bricolage, sans-serif';
  ctx.fillText('α ≤ 0.10: at most \u00d71.10, none where B is near 0', 20, 404);
}

const SPEC = {
  cover:   { title: 'Seeker coverage D', sub: 'where the first pass already looked', hex: '#9fb4d8', draw: cover },
  texture: { title: 'Texture branch', sub: 'S_t from dilated convolutions', hex: '#FF4D5E', draw: texture },
  edge:    { title: 'Edge branch', sub: 'S_e from edge density', hex: '#3DDC84', draw: edge },
  context: { title: 'Semantic branch', sub: 'S_c from local and global context', hex: '#4D8DFF', draw: context },
  amp:     { title: 'Amplified features', sub: 'neck features after the gates', hex: '#e8aab4', draw: amp },
};

export function makeGhost(id) {
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const ctx = c.getContext('2d');
  const s = SPEC[id];
  frame(ctx, s.title, s.sub, s.hex);
  ctx.save(); ctx.beginPath(); ctx.rect(8, 70, W - 16, H - 90); ctx.clip();
  s.draw(ctx, s.hex);
  ctx.restore();
  return c;
}

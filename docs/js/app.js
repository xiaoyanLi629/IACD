import { initStack } from './stack.js';

initStack();

// everything below loads when its section comes near the screen, so the first paint never waits for data
const lazy = (id, load) => {
  const el = document.getElementById(id); if (!el) return;
  const run = () => load().catch((e) => { console.error(e); });
  if (!('IntersectionObserver' in window)) { run(); return; }
  const io = new IntersectionObserver((es) => { if (es.some((x) => x.isIntersecting)) { io.disconnect(); run(); } }, { rootMargin: '600px 0px' });
  io.observe(el);
};
lazy('duo', async () => (await import('./explainer.js')).initExplainer());
lazy('parts', async () => (await import('./parts.js')).initParts());
lazy('runtime', async () => (await import('./runtime.js')).initRuntime());
lazy('found', async () => (await import('./parts.js')).initCompare());

// copy BibTeX
const btn = document.getElementById('btnCopy'), msg = document.getElementById('copyMsg');
if (btn) btn.addEventListener('click', async () => {
  const text = document.getElementById('bib').textContent;
  try { await navigator.clipboard.writeText(text); msg.textContent = 'Copied.'; }
  catch (e) { const r = document.createRange(); r.selectNodeContents(document.getElementById('bib')); const s = getSelection(); s.removeAllRanges(); s.addRange(r); msg.textContent = 'Select and copy the text above.'; }
});

// The live object: an exploded stack of the layers IACD computes for one real scene.
import * as THREE from 'three';
import { OrbitControls } from '../vendor/OrbitControls.js';
import { LAYERS, SCENES, DEFAULT_SCENE } from './data.js';
import { makeGhost } from './ghost.js';

const PW = 3.0, PH = PW * 240 / 231;       // plane size, same aspect as the paper's panels
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
const THUMB = document.documentElement.classList.contains('thumb');
const TAU = Math.PI * 2;
const ease = (x) => x * x * (3 - 2 * x);
const clamp01 = (x) => Math.max(0, Math.min(1, x));

function css(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return new THREE.Color(v || fallback);
}

function webglOK() {
  try { const c = document.createElement('canvas'); return !!(c.getContext('webgl2') || c.getContext('webgl')); } catch (e) { return false; }
}

export function initStack() {
  const viewer = document.getElementById('viewer');
  const canvas = document.getElementById('gl');
  const rail = document.getElementById('rail');
  const flat = document.getElementById('flat');
  const loading = document.getElementById('loading');
  const vcap = document.getElementById('vcap');
  const pick = document.getElementById('pick');
  const spreadEl = document.getElementById('spread');
  const btnCollapse = document.getElementById('btnCollapse');
  const btnPin = document.getElementById('btnPin');
  const btnFlat = document.getElementById('btnFlat');
  const el = { name: document.getElementById('lname'), src: document.getElementById('lsrc'), desc: document.getElementById('ldesc'), eq: document.getElementById('leq'), key: document.getElementById('lkey') };
  const introDesc = el.desc.innerHTML;
  const introFlat = 'Four of the nine layers are crops of the paper\u2019s own Fig. 3; the other five are not shown as images in the paper, so they are drawn as schematic planes. Read left to right and top to bottom, from the input image to the second pass, and pick one to read about it.';

  const state = { scene: DEFAULT_SCENE, sel: -1, pin: 0, spread: 1, spreadTarget: 1, flat: false, interacted: false, manual: false, t: 0 };
  const gl = webglOK();
  if (!gl) state.flat = true;

  // ---------------- DOM that does not depend on WebGL ----------------
  const tileURL = (sceneIdx, row) => `data/scenes/${SCENES[sceneIdx].id}_${row}.jpg`;
  const ghostURLs = {};
  const ghostCanvas = {};

  // scene picker
  const groups = [['Poppy', 0, 4], ['VisDrone', 4, 8]];
  for (const [g, a, b] of groups) {
    const wrap = document.createElement('div'); wrap.className = 'grp'; wrap.append(g);
    for (let i = a; i < b; i++) {
      const bt = document.createElement('button'); bt.type = 'button';
      bt.setAttribute('aria-pressed', 'false'); bt.title = SCENES[i].label; bt.setAttribute('aria-label', SCENES[i].label + ', column ' + SCENES[i].col + ' of Fig. 3');
      const im = document.createElement('img'); im.src = tileURL(i, 'a'); im.alt = ''; im.width = 44; im.height = 46; im.decoding = 'async';
      bt.append(im); bt.addEventListener('click', () => { state.interacted = true; setScene(i); });
      wrap.append(bt);
    }
    pick.append(wrap);
  }

  // rail labels
  const labels = LAYERS.map((L, i) => {
    const b = document.createElement('button'); b.type = 'button';
    b.className = 'lyr ' + (L.kind === 'real' ? 'real' : 'sch');
    if (L.hue) b.style.setProperty('--c', `var(${L.hue})`);
    b.innerHTML = `<i></i><span class="role">${L.role}</span><b>${L.short}</b>`;
    b.setAttribute('aria-pressed', 'false');
    b.setAttribute('aria-label', `${L.role}: ${L.name}. ${L.kind === 'real' ? 'From the paper' : 'Schematic'}`);
    b.addEventListener('click', () => { state.interacted = true; select(state.sel === i ? -1 : i); });
    b.addEventListener('pointerenter', () => { hover = i; dirty = true; });
    b.addEventListener('pointerleave', () => { if (hover === i) hover = -1; dirty = true; });
    b.addEventListener('focus', () => { hover = i; dirty = true; });
    b.addEventListener('blur', () => { if (hover === i) hover = -1; dirty = true; });
    rail.append(b);
    return b;
  });

  // flat view figures
  const flatFigs = LAYERS.map((L, i) => {
    const f = document.createElement('figure'); f.className = L.kind === 'real' ? 'real' : '';
    let img;
    if (L.kind === 'real') { img = document.createElement('img'); img.alt = `${L.name}, from ${L.src} of the paper`; img.loading = 'lazy'; }
    else { img = document.createElement('img'); img.alt = `Schematic of ${L.name.toLowerCase()}; a drawing, not data`; }
    const c = document.createElement('figcaption'); c.innerHTML = `<b>${L.name}</b>${L.role}, ${L.kind === 'real' ? L.src : 'schematic'}`;
    f.append(img, c); f.tabIndex = 0;
    f.addEventListener('click', () => { state.interacted = true; select(state.sel === i ? -1 : i); });
    f.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); select(state.sel === i ? -1 : i); } });
    flat.append(f);
    return { f, img };
  });

  function ensureGhostURL(id) {
    if (!ghostURLs[id]) { ghostCanvas[id] = makeGhost(id); ghostURLs[id] = ghostCanvas[id].toDataURL('image/png'); }
    return ghostURLs[id];
  }
  function paintFlat() {
    LAYERS.forEach((L, i) => {
      const im = flatFigs[i].img;
      im.src = L.kind === 'real' ? tileURL(state.scene, L.row) : ensureGhostURL(L.id);
    });
  }

  // ---------------- 3D ----------------
  let renderer, scene, camera, controls, planes = [], pinRings = [], pinLine, pulseDot, shadow, texCache = {}, hover = -1, dirty = true;
  const cam = { az: 0.55, polar: 1.12, dist: 14, fitDist: 14, userZoom: false };
  const target = new THREE.Vector3(0, 3.1, 0);
  const col = {};

  function build() {
    col.ink = css('--slide-ink', '#E9EEF8'); col.mute = css('--slide-mute', '#93A1BD'); col.cv = css('--h-cv', '#FF6477');
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
    renderer.setClearColor(0x000000, 0);
    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(30, 1, 1, 80);
    controls = new OrbitControls(camera, canvas);
    controls.target.copy(target);
    controls.enableDamping = !REDUCED; controls.dampingFactor = 0.09;
    controls.enableZoom = false; controls.enablePan = false;
    controls.minPolarAngle = 0.28; controls.maxPolarAngle = 1.5;
    controls.rotateSpeed = 0.7;
    controls.addEventListener('change', () => { dirty = true; });
    controls.addEventListener('start', () => { state.interacted = true; });
    canvas.addEventListener('wheel', (e) => {            // plain wheel scrolls the page; pinch or ctrl+wheel zooms
      if (!e.ctrlKey) return;
      e.preventDefault(); state.interacted = true; cam.userZoom = true;
      const d = camera.position.distanceTo(target) * Math.exp(e.deltaY * 0.01);
      setDist(d);
    }, { passive: false });

    // soft shadow under the stack
    const sc = document.createElement('canvas'); sc.width = sc.height = 128;
    const sx = sc.getContext('2d'); const sg = sx.createRadialGradient(64, 64, 4, 64, 64, 62);
    sg.addColorStop(0, 'rgba(0,0,0,0.55)'); sg.addColorStop(1, 'rgba(0,0,0,0)'); sx.fillStyle = sg; sx.fillRect(0, 0, 128, 128);
    shadow = new THREE.Mesh(new THREE.PlaneGeometry(PW * 1.9, PW * 1.9), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(sc), transparent: true, depthWrite: false }));
    shadow.rotation.x = -Math.PI / 2; shadow.position.y = -0.55; shadow.renderOrder = -1;
    scene.add(shadow);

    const pg = new THREE.PlaneGeometry(PW, PH);
    const eg = new THREE.EdgesGeometry(pg);
    LAYERS.forEach((L, i) => {
      const mat = new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide, transparent: L.kind !== 'real', depthWrite: L.kind === 'real' });
      const mesh = new THREE.Mesh(pg, mat);
      const group = new THREE.Group();
      group.add(mesh);
      const lineMat = L.kind === 'real'
        ? new THREE.LineBasicMaterial({ color: col.ink, transparent: true, opacity: 0.5 })
        : new THREE.LineDashedMaterial({ color: L.hue ? css(L.hue, '#fff') : col.mute, dashSize: 0.1, gapSize: 0.07, transparent: true, opacity: 0.9 });
      const baseLine = L.kind === 'real' ? col.ink.clone() : (L.hue ? css(L.hue, '#fff') : col.mute.clone());
      const line = new THREE.LineSegments(eg, lineMat);
      if (L.kind !== 'real') line.computeLineDistances();
      line.position.z = 0.004;
      group.add(line);
      // ring at the followed missed target; a child of the plane so it travels with it
      const ring = new THREE.Mesh(new THREE.RingGeometry(0.1, 0.145, 40), new THREE.MeshBasicMaterial({ color: col.cv, transparent: true, opacity: 0.95, side: THREE.DoubleSide, depthTest: true }));
      ring.position.z = 0.012; group.add(ring);
      scene.add(group);
      const p = { L, group, mesh, line, ring, mat, lineMat, baseLine, pull: 0, bright: 1, flash: 0, tex: null, pulseGlow: 0 };
      planes.push(p); pinRings.push(ring);
      if (L.kind !== 'real') {
        const t = new THREE.CanvasTexture(ghostCanvasFor(L.id)); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4;
        mat.map = t; mat.opacity = 0.93; mat.needsUpdate = true; p.tex = t;
      }
    });
    // the sight line through the stack and the dot that travels along it
    const lg = new THREE.BufferGeometry(); lg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(LAYERS.length * 3), 3));
    pinLine = new THREE.Line(lg, new THREE.LineBasicMaterial({ color: col.cv, transparent: true, opacity: 0.85 }));
    pinLine.frustumCulled = false; scene.add(pinLine);
    pulseDot = new THREE.Mesh(new THREE.SphereGeometry(0.075, 20, 14), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0 }));
    scene.add(pulseDot);
    applyPin();
    resize();
  }
  function ghostCanvasFor(id) { if (!ghostCanvas[id]) { ghostCanvas[id] = makeGhost(id); } return ghostCanvas[id]; }

  const loader = new THREE.TextureLoader();
  function loadTile(sceneIdx, row) {
    const key = SCENES[sceneIdx].id + row;
    if (texCache[key]) return texCache[key];
    texCache[key] = new Promise((res, rej) => {
      loader.load(tileURL(sceneIdx, row), (t) => {
        t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = renderer ? Math.min(8, renderer.capabilities.getMaxAnisotropy()) : 1;
        res(t);
      }, undefined, rej);
    });
    return texCache[key];
  }

  function applyPin() {
    const sc = SCENES[state.scene];
    const [u, v] = sc.pins[state.pin % sc.pins.length];
    pinRings.forEach((r) => r.position.set((u - 0.5) * PW, (0.5 - v) * PH, 0.012));
    pinPos.set((u - 0.5) * PW, 0, (v - 0.5) * PH);
    btnPin.hidden = sc.pins.length < 2;
    dirty = true;
  }
  const pinPos = new THREE.Vector3();

  async function setScene(i, first) {
    state.scene = i; state.pin = 0;
    [...pick.querySelectorAll('button')].forEach((b, k) => b.setAttribute('aria-pressed', String(k === i)));
    const sc = SCENES[i];
    vcap.innerHTML = `<b>${sc.label}</b>, column ${sc.col} of the paper&rsquo;s Fig. 3.` + (state.flat ? '' : ' The line follows one target the first pass missed.');
    paintFlat();
    if (!renderer) { return; }
    applyPin();
    const jobs = planes.map(async (p, k) => {
      if (p.L.kind !== 'real') return;
      const t = await loadTile(i, p.L.row);
      if (state.scene !== i) return;
      p.mat.map = t; p.mat.needsUpdate = true; p.tex = t; p.flash = first ? 0 : 1; dirty = true;
    });
    await Promise.all(jobs);
    loading.hidden = true;
    if (el.src.dataset.sel) fillCard();     // keep the card current
  }

  // ---------------- selection ----------------
  function select(i) {
    state.sel = i;
    labels.forEach((b, k) => { b.classList.toggle('sel', k === i); b.setAttribute('aria-pressed', String(k === i)); });
    flatFigs.forEach((f, k) => f.f.classList.toggle('sel', k === i));
    viewer.classList.toggle('has-sel', i >= 0);
    fillCard();
    dirty = true;
  }
  function fillCard() {
    const i = state.sel;
    if (i < 0) { el.name.textContent = state.flat ? 'The nine layers, side by side' : 'Drag the stack, then pick a layer'; el.src.innerHTML = ''; el.src.dataset.sel = ''; el.desc.innerHTML = state.flat ? introFlat : introDesc; el.eq.innerHTML = ''; el.key.innerHTML = ''; return; }
    const L = LAYERS[i];
    el.src.dataset.sel = '1';
    el.name.textContent = L.name;
    el.src.innerHTML = L.kind === 'real'
      ? `<span class="tag real">Crop of ${L.src}, ${SCENES[state.scene].label}</span><span>${L.role}</span>`
      : `<span class="tag">Schematic, not data</span><span>${L.role}</span><span>${L.src}</span>`;
    el.desc.innerHTML = L.desc;
    el.eq.innerHTML = L.eq || '';
    let k = L.key.map(([c, t]) => `<span><i style="background:${c}"></i>${t}</span>`).join('');
    if (L.ramp) k += '<span><span class="ramp"></span> <span>low to high; the paper gives no scale</span></span>';
    el.key.innerHTML = k;
  }

  // ---------------- camera helpers ----------------
  function setDist(d) {
    cam.dist = Math.max(cam.fitDist * 0.55, Math.min(cam.fitDist * 1.6, d));
    const dir = camera.position.clone().sub(target).normalize();
    camera.position.copy(target).addScaledVector(dir, cam.dist); controls.update(); dirty = true;
  }
  function applyCamera() {
    const sp = new THREE.Spherical(cam.dist, cam.polar, cam.az);
    camera.position.setFromSpherical(sp).add(target);
    camera.lookAt(target); camReady = true;
  }
  let camReady = false;
  function placeCamera() {
    let az = cam.az, polar = cam.polar;
    if (camReady) { const sp0 = new THREE.Spherical().setFromVector3(camera.position.clone().sub(target)); az = sp0.theta; polar = sp0.phi; }
    camera.position.setFromSpherical(new THREE.Spherical(cam.dist, polar, az)).add(target);
    camera.lookAt(target); camReady = true;
  }
  function resize() {
    if (!renderer) return;
    const w = viewer.clientWidth, h = viewer.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    const narrowView = camera.aspect < 0.9;
    camera.setViewOffset(w, h, narrowView ? Math.round(w * 0.13) : THUMB ? -Math.round(w * 0.07) : 0, Math.round(h * (THUMB ? 0.02 : 0.05)), w, h);   // lift the stack above the controls; on a phone also leave room for the labels
    camera.updateProjectionMatrix();
    // distance that fits the spread stack
    const vf = THREE.MathUtils.degToRad(camera.fov);
    const stackH = 6.2 * Math.cos(0.45) + PH * Math.sin(0.45) + 1.1, stackW = PW * 1.25 + 1.4;
    const dH = (stackH / 2) / Math.tan(vf / 2) / (THUMB ? 0.93 : 0.84), dW = (stackW / 2) / (Math.tan(vf / 2) * camera.aspect) / (narrowView ? 0.6 : 0.66);
    cam.fitDist = Math.max(dH, dW);
    controls.minDistance = cam.fitDist * 0.55; controls.maxDistance = cam.fitDist * 1.6;
    if (!cam.userZoom) cam.dist = cam.fitDist;
    placeCamera(); controls.update(); dirty = true;
  }
  new ResizeObserver(resize).observe(viewer);

  // ---------------- per-frame layout ----------------
  const vTmp = new THREE.Vector3(), qSlot = new THREE.Quaternion().setFromEuler(new THREE.Euler(-Math.PI / 2, 0, 0));
  const qTmp = new THREE.Quaternion(), pTmp = new THREE.Vector3(), fwd = new THREE.Vector3(), rgt = new THREE.Vector3(), upv = new THREE.Vector3();
  function layout(dt) {
    const S = 0.07 + 0.93 * ease(clamp01(state.spread));
    camera.updateMatrixWorld();
    const tanH = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
    const d = cam.dist * 0.62;
    camera.getWorldDirection(fwd); rgt.setFromMatrixColumn(camera.matrixWorld, 0); upv.setFromMatrixColumn(camera.matrixWorld, 1);
    const narrow = camera.aspect < 1.05;
    const nx = narrow ? -0.24 : -0.6, ny = narrow ? 0.6 : 0.04, frac = narrow ? 0.23 : 0.44;
    const hudScale = (frac * 2 * d * tanH) / PH;
    const anySel = state.sel >= 0;
    planes.forEach((p, i) => {
      if (!state.manual) {
        const k = REDUCED ? 1 : Math.min(1, dt * 7);
        const goal = i === state.sel ? 1 : 0;
        p.pull += (goal - p.pull) * k; if (Math.abs(goal - p.pull) < 0.002) p.pull = goal;
        const bGoal = anySel && i !== state.sel ? 0.5 : 1;
        p.bright += (bGoal - p.bright) * k;
        p.flash = Math.max(0, p.flash - dt * 3);
      }
      const e = ease(p.pull);
      pTmp.set(0, p.L.y * S, 0);
      if (e > 0) {
        vTmp.copy(camera.position).addScaledVector(fwd, d).addScaledVector(rgt, nx * d * tanH * camera.aspect).addScaledVector(upv, ny * d * tanH);
        p.group.position.lerpVectors(pTmp, vTmp, e);
        p.group.quaternion.slerpQuaternions(qSlot, camera.quaternion, e);
        p.group.scale.setScalar(1 + (hudScale - 1) * e);
      } else { p.group.position.copy(pTmp); p.group.quaternion.copy(qSlot); p.group.scale.setScalar(1); }
      const hot = i === hover || i === state.sel || p.pull > 0.5;
      p.mat.color.setScalar(p.bright * (1 - 0.55 * p.flash));
      p.lineMat.opacity = Math.min(1, (p.L.kind === 'real' ? 0.5 : 0.9) + (hot ? 0.5 : 0) + (p.pulseGlow || 0));
      p.lineMat.color.copy(hot ? col.cv : p.baseLine);
    });
    shadow.position.y = -0.55 * Math.max(0.2, S);
    shadow.material.opacity = 0.35 + 0.5 * S;
    // sight line through the same slot of every plane
    const pos = pinLine.geometry.attributes.position;
    planes.forEach((p, i) => pos.setXYZ(i, pinPos.x, p.L.y * S, pinPos.z));
    pos.needsUpdate = true;
    pulseDot.position.x = pinPos.x; pulseDot.position.z = pinPos.z;
  }

  const lblPos = LAYERS.map(() => ({ x: 0, y: 0 }));
  function placeLabels() {
    const w = viewer.clientWidth, h = viewer.clientHeight;
    const S = 0.07 + 0.93 * ease(clamp01(state.spread));
    const v = new THREE.Vector3();
    const items = planes.map((p, i) => {
      let best = -1e9, by = 0;
      for (const [sx, sz] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
        v.set(sx * PW / 2, p.L.y * S, sz * PH / 2).project(camera);
        const x = (v.x * 0.5 + 0.5) * w, y = (-v.y * 0.5 + 0.5) * h;
        if (x > best) { best = x; by = y; }
      }
      return { i, x: best + 6, y: by };
    });
    if (w / h < 0.9) {            // phone: one column of labels, so none lands on another plane
      const wmax = Math.max(...labels.map((l) => l.offsetWidth));
      const col = Math.min(Math.max(...items.map((t) => t.x)), w - wmax - 6);
      items.forEach((t) => { t.x = col; });
    }
    items.sort((a, b) => a.y - b.y);
    for (let k = 1; k < items.length; k++) if (items[k].y - items[k - 1].y < 22) items[k].y = items[k - 1].y + 22;
    items.forEach(({ i, x, y }) => { labels[i].style.transform = `translate(${Math.min(x, w - (labels[i].offsetWidth + 6)).toFixed(1)}px, ${(y - 11).toFixed(1)}px)`; });
  }

  // ---------------- raycasting: hover and click ----------------
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  function pickAt(ev) {
    const r = canvas.getBoundingClientRect();
    ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const hits = ray.intersectObjects(planes.map((p) => p.mesh), false);
    if (!hits.length) return -1;
    return planes.findIndex((p) => p.mesh === hits[0].object);
  }
  let downX = 0, downY = 0;
  function bindPointer() {
    canvas.addEventListener('pointerdown', (e) => { downX = e.clientX; downY = e.clientY; });
    canvas.addEventListener('pointerup', (e) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 5) return;
      const i = pickAt(e); state.interacted = true;
      select(i < 0 || i === state.sel ? -1 : i);
    });
    canvas.addEventListener('pointermove', (e) => {
      if (e.buttons) return;
      const i = pickAt(e); if (i !== hover) { hover = i; canvas.style.cursor = i >= 0 ? 'pointer' : ''; dirty = true; }
    });
    canvas.addEventListener('pointerleave', () => { hover = -1; dirty = true; });
    canvas.tabIndex = 0;
    canvas.addEventListener('keydown', (e) => {
      const step = 0.12;
      const sp = new THREE.Spherical().setFromVector3(camera.position.clone().sub(target));
      if (e.key === 'ArrowLeft') { sp.theta -= step; }
      else if (e.key === 'ArrowRight') { sp.theta += step; }
      else if (e.key === 'ArrowUp') { sp.phi = Math.max(0.3, sp.phi - step); }
      else if (e.key === 'ArrowDown') { sp.phi = Math.min(1.5, sp.phi + step); }
      else if (e.key === 'Escape') { select(-1); return; }
      else return;
      e.preventDefault(); state.interacted = true;
      camera.position.setFromSpherical(sp).add(target); camera.lookAt(target); controls.update(); dirty = true;
    });
  }

  // ---------------- controls ----------------
  function setSpread(v, animate) {
    state.spreadTarget = v;
    if (!animate || REDUCED) { state.spread = v; }
    spreadEl.value = String(v);
    btnCollapse.textContent = v < 0.5 ? 'Expand' : 'Collapse';
    dirty = true;
  }
  spreadEl.addEventListener('input', () => { state.interacted = true; intro = 1; state.spread = state.spreadTarget = Number(spreadEl.value); btnCollapse.textContent = state.spread < 0.5 ? 'Expand' : 'Collapse'; dirty = true; });
  btnCollapse.addEventListener('click', () => { state.interacted = true; intro = 1; setSpread(state.spreadTarget > 0.5 ? 0 : 1, true); });
  btnPin.addEventListener('click', () => { state.interacted = true; state.pin += 1; applyPin(); });
  btnFlat.addEventListener('click', () => { state.interacted = true; setFlat(!state.flat); });
  function setFlat(on) {
    state.flat = on; btnFlat.setAttribute('aria-pressed', String(on)); flat.hidden = !on; viewer.classList.toggle('is-flat', on);
    if (state.sel < 0) fillCard();
    vcap.innerHTML = vcap.innerHTML.replace(' The line follows one target the first pass missed.', '') + (on ? '' : (vcap.innerHTML.includes('The line follows') ? '' : ' The line follows one target the first pass missed.'));
    if (on) paintFlat(); dirty = true;
  }
  if (!gl) { btnFlat.hidden = true; btnCollapse.hidden = true; spreadEl.closest('label').hidden = true; btnPin.hidden = true; }
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && state.sel >= 0 && !e.defaultPrevented && document.activeElement && viewer.contains(document.activeElement)) select(-1); });

  // ---------------- time: ambient motion and deterministic capture ----------------
  const PERIOD = 10;
  const env = (x) => ease(clamp01(x / 0.25)) * (1 - ease(clamp01((x - 0.75) / 0.25)));
  function timeline(t) {
    // everything is periodic in PERIOD seconds so that a capture loops without a seam
    const ph = ((t % PERIOD) + PERIOD) % PERIOD;
    const az = 0.55 + 0.5 * Math.sin(ph / PERIOD * TAU);
    const dip = ((ph - 8.2 + PERIOD) % PERIOD) / 2.6;
    const spread = dip < 1 ? 1 - 0.65 * Math.sin(Math.PI * dip) ** 2 : 1;
    let sel = -1, pull = 0;
    const slots = [[1.0, 5], [3.5, 6], [6.0, 8]];
    for (const [t0, idx] of slots) { const x = (ph - t0) / 2.0; if (x >= 0 && x <= 1) { sel = idx; pull = env(x); } }
    const pp = clamp01((ph - 0.5) / 9.0);
    const pa = clamp01((ph - 0.5) / 0.5) * clamp01((9.5 - ph) / 0.5);   // fades in and out, so the dot restarts without a jump
    return { az, spread, sel, pull, pulse: pp, pa };
  }
  function setPulse(p, active) {
    // dot travelling up the sight line; layers it passes through light up
    const S = 0.07 + 0.93 * ease(clamp01(state.spread));
    const ys = LAYERS.map((L) => L.y * S);
    const y = p * ys[ys.length - 1];
    pulseDot.position.set(pinPos.x, y, pinPos.z);
    const on = active === true ? 1 : active === false ? 0 : active;
    pulseDot.material.opacity = on;
    pulseDot.material.color.copy(col.cv);
    planes.forEach((pl, i) => { const g = Math.max(0, 1 - Math.abs(ys[i] - y) / 0.55); pl.pulseGlow = g * 0.5 * on; });
  }

  let t0 = performance.now(), last = t0, ambientT = 0, intro = REDUCED || THUMB ? 1 : 0, visible = true;
  function frame(now) {
    requestAnimationFrame(frame);
    if (!renderer || state.flat || !visible || document.hidden) { last = now; return; }
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    if (!state.manual) {
      // intro: the stack opens once
      if (intro < 1) { intro = Math.min(1, intro + dt / 1.7); state.spread = Math.min(state.spreadTarget, ease(intro)); dirty = true; spreadEl.value = String(state.spread); }
      else if (Math.abs(state.spread - state.spreadTarget) > 0.001) { state.spread += (state.spreadTarget - state.spread) * Math.min(1, dt * 6); spreadEl.value = String(state.spread); dirty = true; }
      const ambient = !state.interacted && !REDUCED && intro >= 1;
      if (ambient) {
        ambientT += dt;
        cam.az0 = cam.az0 ?? cam.az; const a = cam.az0 + 0.32 * Math.sin(ambientT / 18 * TAU);
        const sp = new THREE.Spherical().setFromVector3(camera.position.clone().sub(target)); sp.theta = a; camera.position.setFromSpherical(sp).add(target); camera.lookAt(target);
        const pp = clamp01(((ambientT % 14) - 1) / 9);
        setPulse(pp, (ambientT % 14) > 1 && (ambientT % 14) < 10);
        dirty = true;
      } else if (state.interacted) { setPulse(0, false); }
      if (controls.enableDamping) controls.update();
    }
    if (dirty || controls.enableDamping) {
      layout(dt); placeLabels(); renderer.render(scene, camera); dirty = false;
    }
  }

  // deterministic frame for thumbnails and tests
  window.__setTime = (t) => {
    state.manual = true; state.interacted = true;
    if (!renderer) return;
    const f = timeline(t);
    camera.position.setFromSpherical(new THREE.Spherical(cam.fitDist, 1.14, f.az)).add(target); camera.lookAt(target);
    state.spread = f.spread; spreadEl.value = String(f.spread);
    planes.forEach((p, i) => { p.pull = i === f.sel ? f.pull : 0; p.bright = f.sel >= 0 && i !== f.sel ? 1 - 0.5 * f.pull : 1; p.flash = 0; });
    state.sel = f.sel;
    labels.forEach((b, k) => b.classList.toggle('sel', k === f.sel && f.pull > 0.3));
    layout(0); setPulse(f.pulse, f.pa); layout(0); placeLabels(); renderer.render(scene, camera);
  };
  window.__stack = { state, select, setScene, setSpread, setFlat, get camera() { return camera; }, LAYERS };

  // ---------------- boot ----------------
  const io = new IntersectionObserver((es) => { visible = es[0].isIntersecting; if (visible) dirty = true; });
  io.observe(viewer);
  const bootFonts = (document.fonts && document.fonts.load) ? Promise.all([document.fonts.load('640 20px Bricolage'), document.fonts.load('500 14px Bricolage')]).catch(() => {}) : Promise.resolve();
  if (state.flat) {
    loading.hidden = true; setFlat(true); setScene(DEFAULT_SCENE, true);
    if (!gl) viewer.classList.add('no-webgl');
  } else {
    bootFonts.then(async () => {
      build(); bindPointer();
      if (!REDUCED && !THUMB) { state.spread = 0.07; spreadEl.value = '1'; }
      await setScene(DEFAULT_SCENE, true);
      requestAnimationFrame(frame);
      dirty = true;
      if (THUMB) window.__setTime(0);
    });
  }
  return { select, setScene };
}

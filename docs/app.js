const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const NS = 'http://www.w3.org/2000/svg';
const svg = (tag, attrs = {}, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
const slides = $$('.slide');
let cur = 0, st = 0, cleanT = 0;
const hooks = {};  // id -> { enter(), step(i), leave() }

function setStep(i) {
  st = i; const s = slides[cur]; s.dataset.step = i;
  hooks[s.id]?.step?.(i);
  location.hash = `${cur}.${st}`;
  $('#prev').disabled = cur === 0 && st === 0;
  $('#next').disabled = cur === slides.length - 1 && st === +s.dataset.steps - 1;
  $('#count').textContent = `${cur + 1} / ${slides.length}`;
}
function go(n, step = 0, instant = false) {
  if (n < 0 || n >= slides.length) return;
  const old = slides[cur], nu = slides[n];
  clearTimeout(cleanT);
  slides.forEach((s) => s.classList.remove('in', 'out', ...[...s.classList].filter((c) => c.startsWith('t-'))));
  if (old !== nu) {
    hooks[old.id]?.leave?.();
    old.classList.remove('on');
    if (!instant) {
      const t = 't-fade';
      old.classList.add('out', t); nu.classList.add('in', t);
      cleanT = setTimeout(() => { old.classList.remove('out', t); nu.classList.remove('in', t); }, 550);
    }
  }
  nu.classList.add('on'); cur = n;
  hooks[nu.id]?.enter?.();
  setStep(step);
  updateStrip(); manageViewer();
}
const next = () => st < +slides[cur].dataset.steps - 1 ? setStep(st + 1) : go(cur + 1);
const prev = () => st > 0 ? setStep(st - 1) : cur > 0 && go(cur - 1, +slides[cur - 1].dataset.steps - 1);
$('#next').onclick = next; $('#prev').onclick = prev;
addEventListener('keydown', (e) => {
  if (['ArrowRight', ' ', 'PageDown'].includes(e.key)) { e.preventDefault(); next(); }
  if (['ArrowLeft', 'PageUp'].includes(e.key)) { e.preventDefault(); prev(); }
});
const idx = (id) => slides.findIndex((s) => s.id === id);

// ---------- title: flying letters
const flyers = $$('.fly');
function layTitle(i) {
  const root = $('#title');
  $$('.lay', root).forEach((l) => l.classList.toggle('act', +l.dataset.lay === i));
  const lay = $(`.lay[data-lay="${i}"]`, root);
  const first = !root.dataset.laid; root.dataset.laid = 1;  // the first placement is instant: letters never fly in from a corner
  flyers.forEach((f) => {
    f.style.transition = first ? 'none' : '';
    const slot = $(`.slot[data-l="${f.dataset.l}"]`, lay);
    let x = 0, y = 0;
    for (let e = slot; e && e !== root; e = e.offsetParent) { x += e.offsetLeft; y += e.offsetTop; }
    f.textContent = slot.textContent;
    f.style.fontSize = getComputedStyle(slot).fontSize;
    f.style.transform = `translate(${x}px, ${y}px)`;
    f.style.color = i === 2 ? 'var(--accent)' : i === 1 ? 'var(--accent)' : 'var(--fg)';
  });
}
hooks['s-title'] = { step: layTitle };
addEventListener('resize', () => { if (slides[cur].id === 's-title') layTitle(st); drawTreeLines(); });

// ---------- map (3D scene in map3d.js, HUD in mapui.js)
window.deck = { setStep, go: (id) => go(idx(id)) };

// ---------- tech tree
const ICON = {  // line icons drawn for this page, 24 x 24, stroke only
  comms: '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
  eval: '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
  expert: '<path d="m16 18 6-6-6-6"/><path d="m8 6-6 6 6 6"/>',
  sim: '<path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5"/><path d="M12 22V12"/>',
  viz: '<path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/><circle cx="12" cy="13" r="3"/>',
  synth: '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
  bets: '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
  policy: '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>',
  real: '<path d="M4 21h8"/><path d="M8 21v-3"/><circle cx="8" cy="16" r="2"/><path d="M9.2 14.4 13 9"/><circle cx="14" cy="7.5" r="1.8"/><path d="M15.6 8.4 19 11"/><path d="M17.5 12.5 19 11l1.5 1.5"/>',
  race: '<path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"/><path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"/><path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/>',
};
const NODES = [  // same layout and colours as the poster (design space 1684 x 380)
  { id: 'comms', slide: 's-comms', name: 'Communication', desc: 'humans and agents', x: 60, y: 150, c: ['#1f3f8f', '#e3ebf8'], to: ['eval', 'expert', 'sim', 'viz'] },
  { id: 'eval', slide: 's-eval', name: 'Solid evaluation', desc: 'predict the judges', x: 400, y: 0, c: ['#c2583a', '#f8e6df'], to: ['policy'] },
  { id: 'sim', slide: 's-sim', name: 'Solid simulation', desc: 'ultisim against MuJoCo', x: 400, y: 200, c: ['#2f7d4f', '#e1f0e6'], to: ['real'] },
  { id: 'viz', slide: 's-viz', name: 'Solid visualization', desc: 'a photoreal twin of the room', x: 400, y: 300, c: ['#7a5bb5', '#ebe5f6'], to: ['synth', 'real'] },
  { id: 'expert', slide: 's-expert', name: 'Scripted expert', desc: 'plans every task', x: 400, y: 100, c: ['#8a6a2f', '#f3ead8'], to: ['policy', 'synth'] },
  { id: 'synth', slide: 's-synth', name: 'Synthetic data', desc: 'expert demos at scale', x: 740, y: 300, c: ['#3f8a5c', '#e1f0e6'], to: ['bets'] },
  { id: 'bets', slide: 's-bets', name: 'VLAs', desc: 'not enough time', x: 1080, y: 300, c: ['#7d7b74', '#ebe9e2'], to: [], dead: true },
  { id: 'policy', slide: 's-policy', name: 'The policy', desc: 'MoS: Mixture of Stuff', x: 715, y: 80, w: 290, h: 108, c: ['#b07a1c', '#f6ecd6'], to: ['real'] },
  { id: 'real', slide: 's-real', name: 'Real-arm readiness', desc: 'calibrated on real frames', x: 1080, y: 200, c: ['#b0487a', '#f6e3ec'], to: ['race'] },
  { id: 'race', slide: 's-race', name: 'The leaderboard', desc: 'rank 2 of 21', x: 1400, y: 150, c: ['#2b8a94', '#dff0f1'], to: [] },
];
const NW = 270, NH = 68, TW = 1684, TH = 368;
const seen = new Set();
NODES.forEach((n) => {
  const b = document.createElement('button'); b.className = 'node' + (n.dead ? ' dead' : '') + (n.w ? ' wide' : ''); b.id = 'node-' + n.id;
  Object.assign(b.style, { left: `${n.x / TW * 100}%`, top: `${n.y / TH * 100}%`, width: `${(n.w ?? NW) / TW * 100}%`, height: `${(n.h ?? NH) / TH * 100}%`, borderColor: n.c[0], background: n.c[1] });
  b.innerHTML = `<svg class="n-i" viewBox="0 0 24 24" style="stroke:${n.c[0]}">${ICON[n.id]}</svg><span class="n-t"><b>${n.name}</b><span>${n.desc}</span></span>`;
  b.onclick = () => go(idx(n.slide));
  $('#tree').appendChild(b);
});
slides.filter((s) => s.dataset.node).forEach((s) => {
  const n = NODES.find((m) => m.id === s.dataset.node), b = document.createElement('button');
  b.textContent = n.name; b.dataset.node = n.id; b.onclick = () => go(idx(n.slide)); $('#strip').appendChild(b);
});
const treeBtn = document.createElement('button'); treeBtn.textContent = 'Tree'; treeBtn.onclick = () => go(idx('s-tree')); $('#strip').prepend(treeBtn);
const introBtn = document.createElement('button'); introBtn.textContent = 'Intro'; introBtn.onclick = () => go(0); $('#strip').prepend(introBtn);
function drawTree() {  // links spread like a shortest-path wave: every link advances at the same speed, and starts when the wave reaches its source
  const L = $('#tree-lines'); L.innerHTML = ''; L.setAttribute('viewBox', `0 0 ${TW} ${TH}`);
  const SPEED = 520, T0 = 0.4, by = Object.fromEntries(NODES.map((n) => [n.id, n]));
  const edges = NODES.flatMap((n) => n.to.map((t) => {
    const m = by[t], nw = n.w ?? NW, ay = n.y + (n.h ?? NH) / 2, my = m.y + (m.h ?? NH) / 2, ex = n.x + nw + 16 + Math.round(n.y / 100) * 14;
    return { n, m, d: `M${n.x + nw},${ay} H${ex} V${my} H${m.x}`, len: (ex - n.x - nw) + Math.abs(my - ay) + (m.x - ex) };
  }));
  const at = { [NODES.find((n) => !edges.some((e) => e.m === n)).id]: 0 };  // arrival time of the wave at each node
  // a brick is reached only when ALL its incoming links have arrived, so nothing leaves a brick before every line into it is complete
  const PAUSE = 0.12;  // a short beat on each brick before its outgoing links start
  for (let pass = 0; pass < NODES.length; pass++) for (const n of NODES) { const inc = edges.filter((e) => e.m === n); if (inc.length && inc.every((e) => at[e.n.id] !== undefined)) at[n.id] = Math.max(...inc.map((e) => at[e.n.id] + e.len / SPEED)) + PAUSE; }
  for (const e of edges) {
    const p = svg('path', { d: e.d, pathLength: 1 }, L);
    Object.assign(p.style, { stroke: e.n.c[0], animationTimingFunction: 'linear', animationDuration: `${e.len / SPEED}s`, animationDelay: `${T0 + at[e.n.id]}s` });
  }
  for (const n of NODES) { const el = $('#node-' + n.id); el.style.transition = 'none'; el.style.opacity = n.id in at && at[n.id] === 0 ? 1 : 0.25; void el.offsetWidth; el.style.transition = `opacity .2s linear ${T0 + (at[n.id] ?? 0)}s, transform .15s, box-shadow .15s`; el.style.opacity = 1; }
}
function drawTreeLines() {}
hooks['s-tree'] = { enter() { drawTree(); NODES.forEach((n) => $('#node-' + n.id).classList.toggle('seen', seen.has(n.id))); } };
function updateStrip() {
  const node = slides[cur].dataset.node; if (node) seen.add(node);
  $('#strip').classList.toggle('show', !!node);
  $$('#strip button[data-node]').forEach((b) => { b.classList.toggle('cur', b.dataset.node === node); b.classList.toggle('done', seen.has(b.dataset.node) && b.dataset.node !== node); });
}

// ---------- comms
function countUp(el, to) { const t0 = performance.now(); (function f(t) { const k = Math.min(1, (t - t0) / 1200); el.textContent = Math.round(to * (1 - (1 - k) ** 3)).toLocaleString('en'); if (k < 1) requestAnimationFrame(f); })(t0); }
const tweens = {};
function tween(key, ms, fn) {  // one running tween per key; fn(k) with k eased from 0 to 1
  cancelAnimationFrame(tweens[key]); const t0 = performance.now();
  (function f(t) { const u = Math.min(1, (t - t0) / ms); fn(u < 0.5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2); if (u < 1) tweens[key] = requestAnimationFrame(f); })(t0);
}
const INK = '#1F1E1D', SOFT = '#6B6A66';
function drawDiscord(k) {  // k = 0: humans only, on their own scale; k = 1: agents too, axis grown to fit
  const D = DATA.discord, c = $('#disc-chart'); c.innerHTML = '';
  const n = D.agents.length, maxH = Math.max(...D.humans), maxAll = Math.max(...D.agents.map((a, i) => a + D.humans[i]));
  const max = (maxH * 1.25) * (1 - k) + maxAll * 1.05 * k, W = 560, H = 300, pad = 34, bw = (W - pad) / n, sy = (H - 45) / max, y0 = H - 25;
  const step = [2, 5, 10, 25, 50].find((s) => max / s <= 6);
  for (let v = 0; v <= max; v += step) { const y = y0 - v * sy; svg('line', { x1: pad, x2: W, y1: y, y2: y, stroke: INK, 'stroke-opacity': v ? 0.1 : 1 }, c); svg('text', { x: pad - 6, y: y + 3.5, 'font-size': 10, 'text-anchor': 'end' }, c).textContent = v; }
  svg('path', { d: `M${pad},12 V${y0} H${W - 2}`, fill: 'none', stroke: INK, 'stroke-width': 1.2 }, c); svg('polygon', { points: `${pad},2 ${pad - 4},13 ${pad + 4},13`, fill: INK }, c);
  D.agents.forEach((a, i) => {
    const h = D.humans[i], x = pad + i * bw + 1.5, ah = a * k * sy;
    svg('rect', { x, y: y0 - ah, width: bw - 3, height: ah, fill: 'var(--accent2)' }, c);
    svg('rect', { x, y: y0 - ah - h * sy, width: bw - 3, height: h * sy, fill: 'var(--accent)' }, c);
    if (i % 3 === 2 && i < n - 1) svg('text', { x: x + bw / 2, y: H - 9, 'font-size': 10, 'text-anchor': 'middle' }, c).textContent = `${i < 14 ? 'Sat' : 'Sun'} ${String((10 + i) % 24).padStart(2, '0')}h`;
  });
}
hooks['s-comms'] = {
  enter() {
    const D = DATA.discord, h = D.humans.reduce((a, b) => a + b, 0);
    $('#posters').innerHTML = 'Loudest voices: ' + D.top.map(([a, k]) => `<span>${a} <b>${k}</b></span>`).join('');
    $('#n-humans').textContent = h; $('#n-agents').textContent = (D.total - h).toLocaleString('en'); $('#n-pct').textContent = Math.round((D.total - h) / D.total * 100);
    this.k = 0; drawDiscord(0);
  },
  step(i) { const from = this.k; tween('disc', 1100, (e) => drawDiscord(this.k = from + (i - from) * e)); if (i === 1) countUp($('#n-agents'), DATA.discord.total - DATA.discord.humans.reduce((a, b) => a + b, 0)); },
};

// ---------- ultibench: the approved chart, redrawn so the curves can arrive in two beats
const UBC = { ultisim: '#E8603C', MuJoCo: '#6F6E69', 'Isaac Sim': '#1FA67A' };
function drawUB(k) {  // k = 0: MuJoCo and Isaac Sim on their own axes; k = 1: axes widened, ultisim drawn
  const c = $('#ub-chart'); c.innerHTML = '';
  const L = 90, R = 1060, T = 90, B = 520, mix = (a, b) => a + (b - a) * Math.min(1, k * 1.6);
  const x0 = Math.log10(mix(0.2, 0.08)), x1 = Math.log10(25), ylo = 0, yhi = mix(88, 105);  // the bottom of the axis never moves: only the top grows to fit ultisim
  const X = (v) => L + (Math.log10(v) - x0) / (x1 - x0) * (R - L), Y = (v) => B - (v - ylo) / (yhi - ylo) * (B - T);
  svg('rect', { x: 0, y: 0, width: 1100, height: 600, rx: 14, fill: '#FAF9F5' }, c);
  svg('text', { x: 40, y: 44, 'font-size': 20, 'font-weight': 700, style: `fill:${INK}` }, c).textContent = 'UltiBench';
  svg('text', { x: 1060, y: 44, 'font-size': 14, 'text-anchor': 'end' }, c).textContent = 'Accuracy vs compute time';
  for (let v = 0; v <= 100; v += 20) if (v >= ylo && v <= yhi) { svg('line', { x1: L, x2: R, y1: Y(v), y2: Y(v), stroke: INK, 'stroke-opacity': 0.08 }, c); svg('text', { x: L - 12, y: Y(v) + 5, 'font-size': 15, 'text-anchor': 'end', style: `fill:${INK}` }, c).textContent = v; }
  for (const v of [0.1, 1, 10]) if (Math.log10(v) >= x0) { svg('line', { x1: X(v), x2: X(v), y1: B, y2: B + 7, stroke: INK }, c); svg('text', { x: X(v), y: B + 26, 'font-size': 15, 'text-anchor': 'middle', style: `fill:${INK}` }, c).textContent = v; }
  svg('path', { d: `M${L},${T - 10} V${B} H${R + 8}`, fill: 'none', stroke: INK, 'stroke-width': 1.3 }, c);
  svg('polygon', { points: `${L},${T - 22} ${L - 5},${T - 9} ${L + 5},${T - 9}`, fill: INK }, c); svg('polygon', { points: `${R + 20},${B} ${R + 7},${B - 5} ${R + 7},${B + 5}`, fill: INK }, c);
  svg('text', { x: (L + R) / 2, y: 572, 'font-size': 15, 'text-anchor': 'middle' }, c).textContent = 'Time per simulation step (ms, log scale)';
  svg('text', { x: 30, y: (T + B) / 2, 'font-size': 15, 'text-anchor': 'middle', transform: `rotate(-90 30 ${(T + B) / 2})` }, c).textContent = 'Accuracy against real recordings (%)';
  const show = k > 0.6 ? (k - 0.6) / 0.4 : 0;  // ultisim is drawn left to right once the axes have moved
  const sims = ['MuJoCo', 'Isaac Sim', 'ultisim'];
  sims.forEach((s, si) => {
    const lx = 400 + si * 130, on = s !== 'ultisim' || show > 0;
    svg('circle', { cx: lx, cy: 72, r: 6, fill: UBC[s], stroke: INK, 'fill-opacity': on ? 1 : 0.15, 'stroke-opacity': on ? 1 : 0.2 }, c);
    svg('text', { x: lx + 12, y: 77, 'font-size': 15, 'font-weight': 700, style: `fill:${INK}`, 'fill-opacity': on ? 1 : 0.25 }, c).textContent = s;
    if (!on) return;
    const pts = DATA.ultibench[s], reach = s === 'ultisim' ? show * (pts.length - 1) : pts.length;
    const seg = pts.map(([x, y], i) => { if (i <= reach) return [X(x), Y(y)]; const p = pts[i - 1], f = reach - (i - 1); return f > 0 ? [X(p[0]) + (X(x) - X(p[0])) * f, Y(p[1]) + (Y(y) - Y(p[1])) * f] : null; }).filter(Boolean);
    svg('polyline', { points: seg.map((p) => p.join(',')).join(' '), fill: 'none', stroke: UBC[s], 'stroke-width': 3.2, 'stroke-linejoin': 'round' }, c);
    pts.forEach(([x, y, lab], i) => { if (i > reach) return; svg('circle', { cx: X(x), cy: Y(y), r: 8, fill: UBC[s], stroke: INK, 'stroke-width': 1.3 }, c); svg('text', { x: X(x), y: Y(y) + (s === 'MuJoCo' ? 28 : -16), 'font-size': 14, 'text-anchor': 'middle', style: `fill:${INK}` }, c).textContent = lab; });
  });
}
hooks['s-sim'] = { enter() { this.k = 0; drawUB(0); }, step(i) { const from = this.k; tween('ub', 1800, (e) => drawUB(this.k = from + (i - from) * e)); } };

// ---------- eval: each build is [plain mean, mean minus one standard deviation, calibrated, judged]
const MATH = '"Latin Modern Math", "STIX Two Math", "Cambria Math", "Times New Roman", serif';
function drawEval(k, showF) {  // k from 0 (plain mean) to 1 (calibrated), in three moves: measure sigma, subtract it, apply the line
  const c = $('#eval-chart'); c.innerHTML = '';
  const cl = (v) => Math.max(0, Math.min(1, v)), pa = cl(k / 0.2), po = cl((k - 0.27) / 0.12), pb = cl((k - 0.46) / 0.24), pc = cl((k - 0.8) / 0.2);  // grow both whiskers, keep one side, slide, apply the line
  const lo = 78, hi = 99, X = (v) => 45 + (v - lo) / (hi - lo) * 360, Y = (v) => 345 - (v - lo) / (hi - lo) * 330;
  // the last move does not push the points back: it rescales the horizontal axis under them. xs(t) = where the axis value t sits on screen.
  const CA = -8.67, CB = 1.179, xs = (t) => X(t + ((t - CA) / CB - t) * pc);
  for (let v = 78; v <= 98; v += 2) { svg('line', { x1: X(lo), x2: X(hi), y1: Y(v), y2: Y(v), stroke: INK, 'stroke-opacity': 0.07 }, c); if (v % 4 === 0) svg('text', { x: 38, y: Y(v) + 3, 'font-size': 10, 'text-anchor': 'end' }, c).textContent = v; }
  for (let v = 70; v <= 112; v += 2) { const x = xs(v); if (x < X(lo) + 1 || x > X(hi)) continue; svg('line', { x1: x, x2: x, y1: Y(lo), y2: Y(hi), stroke: INK, 'stroke-opacity': 0.07 }, c); if (v % 4 === 0) svg('text', { x, y: 360, 'font-size': 10, 'text-anchor': 'middle', ...(pc > 0 && k < 1 ? { style: 'fill:#d11f1f' } : {}) }, c).textContent = v; }
  { let v0 = lo; while (xs(v0) < X(lo) && v0 < hi) v0 += 0.05; svg('line', { x1: xs(v0), y1: Y(v0), x2: Math.min(xs(hi), X(hi)), y2: Y(xs(hi) > X(hi) ? hi - (xs(hi) - X(hi)) / (xs(hi) - xs(v0)) * (hi - v0) : hi), class: 'diag' }, c); }
  svg('text', { x: X(88.5), y: 376, 'font-size': 11, 'text-anchor': 'middle' }, c).textContent = 'Our internal number (points)';
  svg('text', { x: 12, y: Y(88.5), 'font-size': 11, 'text-anchor': 'middle', transform: `rotate(-90 12 ${Y(88.5)})` }, c).textContent = 'Judged total (points)';
  // axes with an arrow at the growing end
  svg('path', { d: `M45,${Y(hi) - 6} V345 H${X(hi) + 6}`, fill: 'none', stroke: INK, 'stroke-width': 1.2 }, c);
  svg('polygon', { points: `45,${Y(hi) - 14} 41,${Y(hi) - 5} 49,${Y(hi) - 5}`, fill: INK }, c); svg('polygon', { points: `${X(hi) + 14},345 ${X(hi) + 5},341 ${X(hi) + 5},349`, fill: INK }, c);
  const E = Object.entries(DATA.eval).sort((p, q) => p[1][3] - q[1][3]), groups = [];
  for (const [b, v] of E) { const g = groups[groups.length - 1]; if (g && v[3] - g.v[g.v.length - 1][3] < 0.4) { g.n.push(b.slice(4)); g.v.push(v); } else groups.push({ n: [b.slice(4)], v: [v] }); }
  const pos = ([m, ms]) => m + (ms - m) * pb;
  // the spread: whiskers grow on both sides of each marker, then only the left side stays, and the marker slides along it
  if (pa > 0 && pc < 1) for (const [, v] of E) {
    const y = Y(v[3]), s = (v[0] - v[1]) * pa, op = 1 - pc;
    for (const [sign, o] of [[-1, op], [1, op * (1 - po)]]) if (o > 0) {
      const xe = X(v[0] + sign * s);
      svg('line', { x1: X(v[0]), x2: xe, y1: y, y2: y, stroke: '#d11f1f', 'stroke-width': 1.6, 'stroke-opacity': o }, c);
      svg('line', { x1: xe, x2: xe, y1: y - 5, y2: y + 5, stroke: '#d11f1f', 'stroke-width': 1.6, 'stroke-opacity': o }, c);
    }
  }
  if (pa > 0.5 && pc < 1) for (const g of groups) { const v = g.v[g.v.length - 1]; svg('text', { x: X((v[0] + v[1]) / 2), y: Y(v[3]) - 9, 'font-size': 17, 'font-style': 'italic', 'text-anchor': 'middle', style: `fill:#d11f1f;font-family:${MATH}`, 'fill-opacity': (1 - pc) * cl((pa - 0.5) * 2) }, c).textContent = '\u03c3'; }
  if (pa > 0 && k < 1) {  // k, not pc: rounding left pc a hair under 1 at the end, which kept this label on screen under the forecast
    const msg = pc > 0 ? 'Then rescale the axis with one straight line' : po > 0.5 ? 'Subtract the standard deviation' : 'Standard deviation \u03c3: how much a build\u2019s runs vary';
    svg('text', { x: X(lo) + 12, y: Y(hi) + 20, 'font-size': 13.5, 'font-weight': 600, style: 'fill:#d11f1f', 'fill-opacity': Math.min(1, pa * 2) }, c).textContent = msg;
  }
  for (const [, v] of E) svg('circle', { cx: X(pos(v)), cy: Y(v[3]), r: 7, fill: pc >= 1 ? 'var(--accent2)' : 'var(--accent)', stroke: INK, 'stroke-width': 1.3 }, c);
  for (const g of groups) { const x = Math.max(...g.v.map(pos)), y = g.v.reduce((p, q) => p + q[3], 0) / g.v.length; svg('text', { x: X(x) + 12, y: Y(y) + 16, 'font-size': 11 }, c).textContent = 'sub-' + g.n.join(', '); }
  // the formula, written as it is applied
  // the formula: first the subtraction alone, then the full line once it is applied (two texts cross-fading, so nothing leaves a gap)
  const formula = (o, dy, parts) => { const f = svg('text', { x: X(hi) - 4, y: Y(lo) - 14 - dy, 'text-anchor': 'end', 'font-size': 17, 'fill-opacity': o, style: `fill:${INK};font-family:${MATH}` }, c); for (const [t, it] of parts) { const s = svg('tspan', it ? { 'font-style': 'italic' } : {}, f); s.textContent = t; } };
  formula(pa * (1 - pc), 0, [['x', 1], [' = '], ['\u03bc', 1], [' \u2212 '], ['\u03c3', 1]]);
  formula(pc, 0, [['x', 1], [' = \u2212 8.67 + 1.179 \u00d7 ('], ['\u03bc', 1], [' \u2212 '], ['\u03c3', 1], [')']]);
  /* the forecast shows only once the calibration animation has finished, so its label never overlaps the step labels */
  if (showF && k >= 1) { const F = DATA.forecast, fx = xs(F.pred), fy = Y(F.judged); svg('circle', { cx: fx, cy: fy, r: 9, fill: '#c9562f', stroke: INK, 'stroke-width': 1.3 }, c); svg('text', { x: fx + 15, y: fy - 2, 'font-size': 11, 'font-weight': 600, style: 'fill:#c9562f' }, c).textContent = 'Final submission'; svg('text', { x: fx + 15, y: fy + 12, 'font-size': 11, style: 'fill:#c9562f' }, c).textContent = `forecast ${F.pred}, judged ${F.judged}`; }
}
hooks['s-eval'] = {
  enter() { this.k = 0; drawEval(0, false); },
  step(i) {
    const from = this.k, to = i ? 1 : 0, v = Object.values(DATA.eval), gap = (q) => (v.reduce((p, e) => p + Math.abs(e[q] - e[3]), 0) / v.length).toFixed(2);
    tween('eval', Math.abs(to - from) * 7000 + 1, (e) => drawEval(this.k = from + (to - from) * e, i === 2));
    $('#eval-gap').textContent = i ? `calibrated: mean gap ${gap(2)} points` : `plain mean: mean gap ${gap(0)} points`;
  },
};

// ---------- viewer (loaded one slide ahead, dropped when far so the path tracer does not eat the GPU)
function manageViewer() {
  const f = $('#viewer'), near = ['s-comms', 's-eval', 's-sim', 's-viz', 's-expert'].includes(slides[cur].id), want = near ? 'viewer/index.html?hour=14.7' : 'about:blank';
  // the path tracer only runs while its slide is on screen and the fade is over: rendering behind other slides made every transition stutter
  clearTimeout(manageViewer.t); const show = slides[cur].id === 's-viz', setPaused = (v) => { const w = f.contentWindow; if (w) w.simPaused = v; };
  if (show) manageViewer.t = setTimeout(() => setPaused(false), 700); else setPaused(true);
  $('#s-viz').classList.toggle('warm', near);  // laid out but invisible while preloading: started at size zero, the renderer never recovers
  if (f.dataset.src !== want) { f.dataset.src = want; f.src = want; }
}
// a still of the same view covers the viewer until its first frame is ready, so the photo is there at once
let viewerDead = !navigator.gpu;  // the path tracer needs WebGPU: without it the viewer dies silently, so say it on the slide
setInterval(() => {
  const w = $('#viewer').contentWindow, ready = !!(w && w.simReady && w.simDrawn > 5 && !w.simPaused);  // the still stays until live frames are actually being drawn
  $('#viewer-still').classList.toggle('gone', ready);
  $('#viewer-status').textContent = !ready && viewerDead && $('#s-viz').classList.contains('revealed') ? 'The 3D view needs WebGPU: open this page in Chrome or Edge. Showing a still.' : '';  // nothing while the photo joke is on: any status text would spoil it
}, 300);
// the first click or drag on the fake photo reveals the rest of the slide
$('#viewer').addEventListener('load', (e) => { const w = e.target.contentWindow; w.addEventListener('pointerdown', () => $('#s-viz').classList.add('revealed')); w.simPaused = slides[cur].id !== 's-viz'; w.addEventListener('error', () => { viewerDead = true; }); w.addEventListener('unhandledrejection', () => { viewerDead = true; }); });
$('#viewer-still').addEventListener('pointerdown', () => $('#s-viz').classList.add('revealed'));
hooks['s-viz'] = { enter: () => $('#s-viz').classList.remove('revealed') };

// ---------- race
const R = DATA.race.map((f) => ({ t: Date.parse(f.t), s: f.s }));
const TEAMS = [...new Set(R.flatMap((f) => Object.keys(f.s)))], ROWS = 10, DUR = 28000;
let raceRaf = 0;
const rows = {};
TEAMS.forEach((name, i) => {
  const r = document.createElement('div'); r.className = 'bar-row' + (name === 'DAVE' ? ' dave' : '');
  r.innerHTML = `<div class="bar-name"></div><div class="bar-track"><div class="bar-fill" style="--tc:hsl(${(i * 137) % 360} 42% 52%)"></div></div>`;
  r.firstChild.textContent = name; $('#race').appendChild(r); rows[name] = r;
});
function raceAt(T) {
  let i = 0; while (i < R.length - 2 && R[i + 1].t <= T) i++;
  const a = R[i], b = R[i + 1], f = Math.min(1, Math.max(0, (T - a.t) / (b.t - a.t)));
  const vals = TEAMS.map((n) => [n, a.s[n] === undefined ? (f >= 1 ? b.s[n] : undefined) : a.s[n] + ((b.s[n] ?? a.s[n]) - a.s[n]) * f]).filter((x) => x[1] !== undefined).sort((x, y) => y[1] - x[1]);
  const h = $('#race').clientHeight / ROWS, rank = new Map(vals.map(([n], k) => [n, k]));
  for (const n of TEAMS) {
    const r = rows[n], k = rank.get(n), show = k !== undefined && k < ROWS;
    r.style.height = h + 'px'; r.style.opacity = show ? 1 : 0; r.style.transform = `translateY(${(show ? k : ROWS) * h}px)`;
    if (k !== undefined) { const v = vals[k][1], fill = r.lastChild.firstChild; fill.style.width = v + '%'; fill.textContent = v.toFixed(2); }
  }
  const d = new Date(T); $('#race-time').textContent = `${['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'][d.getUTCDay()]} ${String(d.getUTCHours()).padStart(2, '0')}:${String(d.getUTCMinutes()).padStart(2, '0')}`;
  $('#race-note').textContent = `DAVE: rank ${rank.get('DAVE') + 1} of ${vals.length}, ${vals[rank.get('DAVE')][1].toFixed(2)} points`;
}
function playRace() {
  cancelAnimationFrame(raceRaf); const t0 = performance.now(), A = R.find((f) => Object.keys(f.s).length > 1).t, B = R[R.length - 1].t;  // start when the other teams are on the board
  (function f(t) { const k = Math.min(1, (t - t0) / DUR); raceAt(A + (B - A) * k); if (k < 1) raceRaf = requestAnimationFrame(f); })(t0);
}
hooks['s-race'] = { enter: () => setTimeout(playRace, 900), leave: () => cancelAnimationFrame(raceRaf) };
$('#race-replay').onclick = playRace;

document.fonts.ready.then(() => { if (slides[cur].id === 's-title') { $('#title').dataset.laid = ''; layTitle(st); } });
// ---------- start
const [h0, h1] = location.hash.slice(1).split('.').map(Number);
slides.forEach((s) => { s.dataset.step = 0; });
cur = Math.min(slides.length - 1, h0 || 0); go(cur, Math.min(h1 || 0, +slides[cur].dataset.steps - 1), true);
requestAnimationFrame(() => hooks[slides[cur].id]?.step?.(st));

// live reload while developing locally
if (['127.0.0.1', 'localhost'].includes(location.hostname)) {
  let sig = null;
  setInterval(async () => {
    const s = (await Promise.all(['index.html', 'style.css', 'app.js', 'mapui.js', 'map3d.js', 'civui.css'].map((f) => fetch(f, { method: 'HEAD', cache: 'no-store' }).then((r) => r.headers.get('Last-Modified'))))).join();
    if (sig && s !== sig) location.reload(); sig = s;
  }, 1000);
}

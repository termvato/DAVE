// HUD of the map slide (resource bar, unit panel, dial, production menu). Talks to the deck through window.deck.
const $m = (s) => document.querySelector(s);
const MAP = $m('#s-map');
const ICONS = {
  science: '<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.8 3h10.4a2 2 0 0 0 1.8-3l-5-9V3"/><path d="M7.3 15h9.4l1.6 3.4a1 1 0 0 1-.9 1.4H6.6a1 1 0 0 1-.9-1.4z" fill="currentColor" fill-opacity=".35"/>',
  caffeine: '<path d="M7 6h10v13a2 2 0 0 1-2 2H9a2 2 0 0 1-2-2zM8.5 3h7L17 6H7z" fill="currentColor" fill-opacity=".2"/><path d="M13 9l-3 4h4l-3 4"/>',
  moon: '<path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.500 10.5z" fill="currentColor" fill-opacity=".3"/>',
  agent: '<rect x="4" y="9" width="16" height="10" rx="2.5" fill="currentColor" fill-opacity=".25"/><path d="M12 9V5M9 13v2M15 13v2M2 13v3M22 13v3"/><circle cx="12" cy="4" r="1"/>',
  agentplus: '<rect x="3" y="11" width="13" height="9" rx="2.2" fill="currentColor" fill-opacity=".25"/><path d="M9.5 11V8M7 14.500v2M12 14.500v2M19 3v6M16 6h6"/><circle cx="9.5" cy="7" r=".8"/>',
  humans: '<circle cx="9" cy="8" r="3" fill="currentColor" fill-opacity=".3"/><path d="M3 20c0-3.500 2.700-6 6-6s6 2.500 6 6M16 5.200a3 3 0 0 1 0 5.600M17.500 14.300c2.100.8 3.500 2.900 3.500 5.700"/>',
  turn: '<path d="M7 3h10M7 21h10M8 3v3.500c0 2 4 3.500 4 5.500s-4 3.500-4 5.500V21M16 3v3.500c0 2-4 3.500-4 5.500s4 3.500 4 5.500V21"/><path d="M9.500 20c.3-1.800 2.500-2.500 2.500-4 0 1.500 2.200 2.200 2.500 4z" fill="currentColor"/>',
  tree: '<path d="M6 12h4M10 6v12M10 6h4M10 12h4M10 18h4"/><circle cx="4" cy="12" r="2" fill="currentColor"/><circle cx="16" cy="6" r="2" fill="currentColor" fill-opacity=".4"/><circle cx="16" cy="12" r="2" fill="currentColor" fill-opacity=".4"/><circle cx="16" cy="18" r="2" fill="currentColor" fill-opacity=".4"/><path d="M18 12h3"/>',
  beer: '<path d="M6 8h10v11a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2z" fill="currentColor" fill-opacity=".25"/><path d="M16 11h2a2 2 0 0 1 2 2v2a2 2 0 0 1-2 2h-2M6 8a3 3 0 0 1 2.500-4.500 3.500 3.500 0 0 1 5.500 0A2.500 2.500 0 0 1 16 8M9.500 12v6M12.500 12v6"/>',
  net: '<path d="M5 7l7-2M5 7l7 7M5 17l7-3M5 17l7 2M12 5l7 7M12 14l7-2M12 19l7-7M5 7l7 12M5 17l7-12" stroke-width="1"/><circle cx="5" cy="7" r="2" fill="currentColor"/><circle cx="5" cy="17" r="2" fill="currentColor"/><circle cx="12" cy="5" r="1.800" fill="currentColor"/><circle cx="12" cy="14" r="1.800" fill="currentColor"/><circle cx="12" cy="19" r="1.800" fill="currentColor"/><circle cx="19" cy="12" r="2.200" fill="currentColor"/>',
  bed: '<path d="M3 19V6M3 15h18v4M21 15v-2a3 3 0 0 0-3-3h-7v5"/><circle cx="7" cy="11" r="1.800" fill="currentColor"/>',
  scroll: '<path d="M8 4h10a2 2 0 0 1 2 2v1h-4V6a2 2 0 0 0-2-2H8a2 2 0 0 0-2 2v11H3v1a2 2 0 0 0 2 2h9a2 2 0 0 0 2-2V7" fill="currentColor" fill-opacity=".15"/><path d="M9 9h4M9 12h4M9 15h2"/>',
  stones: '<path d="M4 20V10h3.500v10M16.500 20V10H20v10M3 10V6.500h18V10z" fill="currentColor" fill-opacity=".25"/><path d="M10.500 20v-6h3v6M2 20h20"/>',
  talk: '<path d="M4 5h11a1 1 0 0 1 1 1v6a1 1 0 0 1-1 1H9l-3 3v-3H4a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1z" fill="currentColor" fill-opacity=".25"/><path d="M19 10h1a1 1 0 0 1 1 1v6a1 1 0 0 1-1 1h-1v3l-3-3h-4"/>',
  eye: '<path d="M2 12s3.600-6.500 10-6.500S22 12 22 12s-3.600 6.500-10 6.500S2 12 2 12z" fill="currentColor" fill-opacity=".2"/><circle cx="12" cy="12" r="3"/>',
  lock: '<rect x="6" y="11" width="12" height="9" rx="1.500" fill="currentColor" fill-opacity=".35"/><path d="M8.500 11V8a3.500 3.500 0 0 1 7 0v3"/>',
  move: '<path d="M12 3l6 17-6-4.500L6 20z" fill="currentColor" fill-opacity=".3"/>',
  shield: '<path d="M12 3l7 3v5c0 5-3.500 8.500-7 10-3.500-1.500-7-5-7-10V6z" fill="currentColor" fill-opacity=".25"/><path d="M12 7v9M8.500 11h7"/>',
  zz: '<path d="M4 6h6l-6 7h6M13 11h7l-7 8h7"/>',
  skip: '<path d="M5 5l9 7-9 7z" fill="currentColor" fill-opacity=".3"/><path d="M18 5v14"/>',
  cross: '<circle cx="12" cy="12" r="8.500"/><path d="M9 9l6 6M15 9l-6 6"/>',
  flag: '<path d="M6 21V4"/><path d="M6 5h12l-3 3.500 3 3.500H6z" fill="currentColor" fill-opacity=".45"/>',
  laptop: '<rect x="5" y="5" width="14" height="10" rx="1.500" fill="currentColor" fill-opacity=".25"/><path d="M2 18.500h20"/>',
  castle: '<path d="M5 21V10L4 9V4h3v2h2V4h2v2h2V4h2v2h2V4h3v5l-1 1v11z" fill="currentColor" fill-opacity=".25"/><path d="M10 21v-5a2 2 0 0 1 4 0v5"/>',
};
const icon = (n) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">${ICONS[n]}</svg>`;
const fillIcons = (root) => root.querySelectorAll('[data-ico]').forEach((e) => { e.innerHTML = icon(e.dataset.ico); });
const replay = (el, cls) => { el.classList.remove(cls); void el.offsetWidth; el.classList.add(cls); };

// brass corner ornaments on every framed panel
const CORNER = '<svg viewBox="0 0 44 44"><path d="M3 42V15A12 12 0 0 1 15 3h27" fill="none" stroke="#120c04" stroke-width="7" stroke-linecap="round"/><path d="M3 42V15A12 12 0 0 1 15 3h27" fill="none" stroke="url(#cv-g-brass)" stroke-width="4.500" stroke-linecap="round"/><path d="M11 34V19a8 8 0 0 1 8-8h15" fill="none" stroke="#e2c273" stroke-width="1" stroke-linecap="round" opacity=".7"/><path d="M13 5.500l7.500 7.500-7.500 7.500L5.500 13z" fill="url(#cv-g-brass)" stroke="#120c04" stroke-width="1.200"/><path d="M13 9l4 4-4 4-4-4z" fill="url(#cv-g-gem)" stroke="#06222e" stroke-width=".6"/><circle cx="3" cy="42" r="2.200" fill="#fbeeb8" stroke="#120c04"/><circle cx="42" cy="3" r="2.200" fill="#fbeeb8" stroke="#120c04"/></svg>';
MAP.querySelectorAll('.cv-frame').forEach((f) => { for (let k = 1; k <= 4; k++) f.insertAdjacentHTML('beforeend', `<span class="cv-corner cv-c${k}">${CORNER}</span>`); });
fillIcons(MAP);

// ---------- resources shown in the top bar
const S = { science: 0, caffeine: 100, agents: 12, turn: 1 };
const DAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'], MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
function bump(id, value, delta) {
  const y = $m('#cv-y-' + id); y.querySelector('b').textContent = value; y.querySelector('em').textContent = delta; replay(y, 'cv-bump');
}
function addTurns(n) {
  S.turn += n; const d = new Date(2026, 10, 28, 11 + S.turn);
  $m('#cv-turn').textContent = S.turn;
  $m('#cv-date').textContent = `${DAYS[d.getDay()]} ${d.getDate()} ${MONTHS[d.getMonth()]} ${String(d.getHours()).padStart(2, '0')}:00`;
  replay($m('.cv-clock'), 'cv-bump');
}
const D = DATA.discord;
$m('#cv-msgs').textContent = '+' + Math.round(D.agents.reduce((a, v, i) => a + v + D.humans[i], 0) / D.agents.length);

// ---------- production list. type: go (leaves for the research tree), ok (does something), no (locked)
const PROD = [
  { type: 'go', ico: 'tree', name: 'Open the Research Tree', desc: 'What we actually built, brick by brick.', turns: 1, kind: 'Research', fx: ['+6 technologies', '+1 reason to keep listening'], quote: 'A wise ruler reads the tree before barking up it.' },
  { type: 'ok', ico: 'caffeine', name: 'Drink more Red Bull', desc: 'Caffeinate level 250%. You won\'t sleep. You also still feel tired.', turns: 0, kind: 'Consumable', fx: ['+150% caffeine', '+0 productivity', '-1 steady hands'], quote: 'Wings were promised. A twitch was delivered.', pop: '+150% caffeine',
    res: 'Caffeine: 250%. Productivity: unchanged. Hands: shaking. The robot is now the steadier one.', act() { S.caffeine += 150; bump('caffeine', S.caffeine + '%', '+150'); } },
  { type: 'no', ico: 'beer', name: 'Give up and go to the bar', desc: 'You cannot do this: you have no friends.', kind: 'Retreat', fx: ['Requires: friends (0 of 1)'], quote: 'The droids offered to come. The droids do not count.', pop: 'No friends',
    res: 'You cannot do this. You have no friends. (The droids do not count.)' },
  { type: 'ok', ico: 'net', name: 'Train an end-to-end VLA', desc: 'The future of robotics. Surely it converges in 24 hours.', turns: 40, kind: 'Great Project', fx: ['-40 turns', '+0 points', '+1 slide of excuses'], quote: 'It will generalise, they said.', pop: '+0 points',
    res: '40 turns later: built! Yield: 0 points. (True story. Our FLUX policy scored 0.)', act() { addTurns(40); bump('science', S.science, '+0'); } },
  { type: 'no', ico: 'bed', name: 'Sleep', desc: 'Requires technology: Time Management.', kind: 'Luxury', fx: ['Requires: Time Management'], quote: 'A technology this civilisation never researched.', pop: 'Not researched',
    res: 'Technology "Time Management" has not been researched. It never will be.' },
  { type: 'ok', ico: 'agentplus', name: 'Spawn another agent', desc: '+1 agent. +50 Discord messages per hour. -1 human sanity.', turns: 1, kind: 'Unit', fx: ['+1 agent', '+50 messages per hour', '-1 human sanity'], quote: 'It read the whole channel and has questions.', pop: '+1 agent',
    res: 'A new agent joins the channel. It immediately asks what the other agents are doing.', act() { S.agents += 1; bump('agents', S.agents, '+1'); addTurns(1); } },
  { type: 'ok', ico: 'scroll', name: 'Read the rules again', desc: 'Reveals hidden tiles: hidden tasks are 75% of the score.', turns: 1, kind: 'Scouting', fx: ['+1 science', 'Reveals: hidden tasks', '-1 false hope'], quote: 'Finish first. Then be precise. Then be fast.', pop: 'Eureka!',
    res: 'Eureka! Hidden tasks are 75% of the score. Finish every task first, then precision, then speed.', act() { S.science += 1; bump('science', S.science, '+1'); addTurns(1); } },
];
const list = $m('#cv-list'), card = $m('#cv-card'), toast = $m('#cv-toast'), advisor = $m('#cv-advisor');
const cardBody = document.createElement('div'); card.prepend(cardBody);
const cost = (p) => p.turns === undefined ? `${icon('lock')}<b>Locked</b>` : `${icon('turn')}<b>${p.turns}</b><small>${p.turns === 1 ? 'turn' : 'turns'}</small>`;
function say(text, bad) { toast.textContent = text; advisor.classList.toggle('cv-no', bad); replay(advisor, 'cv-flash'); }
function floatText(el, text, bad) {
  const f = document.createElement('div'), r = el.getBoundingClientRect(), m = MAP.getBoundingClientRect();
  f.className = 'cv-float' + (bad ? ' cv-no' : ''); f.textContent = text;
  f.style.left = `${r.left - m.left}px`; f.style.top = `${r.top - m.top + r.height / 2}px`;
  f.onanimationend = () => f.remove(); MAP.appendChild(f);
}
PROD.forEach((p, i) => {
  const b = document.createElement('button'); b.className = `cv-item cv-${p.type}`; b.style.setProperty('--i', i);
  b.innerHTML = `<span class="cv-item-ico">${icon(p.ico)}</span><span class="cv-item-t"><b>${p.name}</b><span>${p.desc}</span></span><span class="cv-item-c">${cost(p)}</span>`;
  b.onmouseenter = () => {
    cardBody.innerHTML = `<div class="cv-card-h"><span class="cv-item-ico">${icon(p.ico)}</span><div><b>${p.name}</b><small>${p.kind}${p.type === 'no' ? ' (locked)' : ''}</small></div></div><div class="cv-rule"></div><ul>${p.fx.map((f) => `<li class="${f[0] === '-' || f.startsWith('Requires') || f.startsWith('+0') ? 'cv-bad' : ''}">${f}</li>`).join('')}</ul><blockquote>${p.quote}</blockquote><div class="cv-card-c">${cost(p)}</div>`;
    const r = b.getBoundingClientRect(), m = MAP.getBoundingClientRect(), h = card.offsetHeight;
    const top = Math.min(Math.max(r.top - m.top + r.height / 2 - h / 2, m.height * 0.09), m.height - h - m.height * 0.03);
    card.style.top = `${top}px`; card.style.setProperty('--arrow', `${r.top - m.top + r.height / 2 - top}px`);
    card.classList.add('cv-show');
  };
  b.onmouseleave = () => card.classList.remove('cv-show');
  b.onclick = () => {
    if (p.type === 'go') return deck.go('s-tree');
    card.classList.remove('cv-show'); say(p.res, p.type === 'no'); floatText(b, p.pop, p.type === 'no');
    if (p.type === 'no') return replay(b, 'cv-shake');
    p.act(); replay(b, 'cv-built');
  };
  list.appendChild(b);
});

// ---------- unit panel and dial
$m('#found-btn').onclick = () => deck.setStep(2);
MAP.querySelectorAll('.cv-act, .cv-mini .cv-rb').forEach((b) => { b.onclick = () => replay(b, 'cv-shake'); });
$m('#cv-dial').onclick = (e) => {
  const step = +MAP.dataset.step;
  if (step < 2) return deck.setStep(step + 1);
  replay(e.currentTarget, 'cv-shake'); say('You must choose production before the turn can end.', true);
};

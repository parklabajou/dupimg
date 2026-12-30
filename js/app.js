import { ACCESS_HASH } from './config.js';
import { extractImages } from './extract.js';
import { Detector, sameField } from './detector.js';

const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

/* ---------- 접근 링크 ---------- */
async function gate() {
  const key = decodeURIComponent(location.hash.slice(1));
  const hash = [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(key)))]
    .map(b => b.toString(16).padStart(2, '0')).join('');
  const open = hash === ACCESS_HASH;
  $('locked').hidden = open; $('app').hidden = !open;
}
addEventListener('hashchange', gate);
gate();

/* ---------- 파일 받기 ---------- */
let run = null;       // 진행 중이거나 화면에 떠 있는 검사
const drop = $('drop'), input = $('file');
input.addEventListener('change', () => { if (input.files[0]) start(input.files[0]); input.value = ''; });
for (const t of ['dragover', 'dragenter']) addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); });
addEventListener('dragleave', e => { if (!e.relatedTarget) drop.classList.remove('over'); });
addEventListener('drop', e => {
  e.preventDefault(); drop.classList.remove('over');
  if (!$('app').hidden && !drop.hidden && e.dataTransfer.files[0]) start(e.dataTransfer.files[0]);
});
$('cancel').onclick = $('again').onclick = reset;
$('print').onclick = async () => { await Promise.all(run.cards.map(c => c.draw())); print(); };
addEventListener('beforeunload', e => { if (run && !$('result').hidden && run.findings?.length) e.preventDefault(); });

function reset() {
  if (run) { run.stopped = true; run.detector.destroy(); for (const i of run.images.values()) URL.revokeObjectURL(i.url); }
  run = null;
  $('cards').replaceChildren(); $('thumbs').replaceChildren(); $('excluded').replaceChildren();
  $('result').hidden = $('progress').hidden = $('error').hidden = true; drop.hidden = false;
}

function show(stage, value, detail) { $('stage').textContent = stage; $('bar').value = value; $('detail').textContent = detail; }

async function start(file) {
  reset();
  const me = run = { file, images: new Map(), panels: [], skipped: [], cards: [], detector: new Detector(), stopped: false };
  drop.hidden = true; $('progress').hidden = false;
  show('파일에서 이미지를 꺼내는 중', 0, file.name);
  try {
    const preps = [], active = new Set();
    for await (const x of extractImages(file)) {
      if (me.stopped) return;
      if (x.type === 'progress') show('파일에서 이미지를 꺼내는 중', x.done / x.total * 0.5, `${x.done} / ${x.total} · 그림 ${me.images.size}개`);
      else if (x.type === 'skipped') me.skipped.push(x);
      else {
        const id = me.images.size + 1, c = x.canvas;
        const label = x.chartsOnly ? `${x.page}쪽 · 그래프` : x.unit === '쪽' ? `${x.page}쪽 · 이미지 ${x.index}` : `슬라이드 ${x.page} · 이미지 ${x.index}`;
        const data = c.getContext('2d').getImageData(0, 0, c.width, c.height);
        const blob = await new Promise(r => (x.shown ?? c).toBlob(r, 'image/jpeg', 0.93));
        me.images.set(id, { id, label, page: `${x.unit}${x.page}`, w: c.width, h: c.height, url: URL.createObjectURL(blob) });
        c.width = c.height = 0; if (x.shown) x.shown.width = x.shown.height = 0;
        const job = me.detector.prep(id, data, x.chartsOnly).then(ps => me.panels.push(...ps));
        preps.push(job); active.add(job);
        job.catch(() => {}).finally(() => active.delete(job));
        while (active.size > 6) await Promise.race(active); // 메모리가 넘치지 않게 밀린 일을 기다린다
      }
    }
    await Promise.all(preps);
    if (me.stopped) return;
    me.panels.sort((a, b) => a.imageId - b.imageId || Number(a.id.split(':')[1]) - Number(b.id.split(':')[1]));
    const count = new Map();
    for (const p of me.panels) { p.no = (count.get(p.imageId) ?? 0) + 1; count.set(p.imageId, p.no); }
    for (const p of me.panels) p.label = me.images.get(p.imageId).label + (count.get(p.imageId) > 1 ? ` · 패널 ${p.no}` : '');
    me.findings = await me.detector.compare(me.panels.filter(p => !p.graphic || p.chart), (d, t) => show('패널끼리 비교하는 중', 0.5 + d / t * 0.5, `${d.toLocaleString()} / ${t.toLocaleString()}쌍`));
    if (me.stopped) return;
    me.detector.destroy();
    render(me);
  } catch (e) {
    if (me.stopped) return;
    console.error(e); reset();
    $('error').textContent = '검사를 마치지 못했습니다. ' + (e?.message ?? e); $('error').hidden = false;
  }
}

/* ---------- 결과 ---------- */
function render(r) {
  const nPhoto = r.panels.filter(p => !p.graphic).length, nChart = r.panels.filter(p => p.chart).length;
  const byId = new Map(r.panels.map(p => [p.id, p]));
  for (const f of r.findings) {
    const A = byId.get(f.a), B = byId.get(f.b), same = r.images.get(A.imageId).page === r.images.get(B.imageId).page;
    f.field = same ? sameField(f, A, B) : null;
  }
  const rank = f => f.field ? 2 : f.strong ? 0 : 1;
  r.findings.sort((a, b) => rank(a) - rank(b) || b.area - a.area);
  $('progress').hidden = true; $('result').hidden = false;
  $('fname').textContent = `${r.file.name} · ${new Date().toLocaleString('ko-KR', { dateStyle: 'medium', timeStyle: 'short' })} 검사`;
  const n = r.findings.length, field = r.findings.filter(f => f.field).length, sure = r.findings.filter(f => f.strong && !f.field).length, weak = n - field - sure;
  $('headline').textContent = n ? [sure && `거의 확실 ${sure}건`, weak && `의심 ${weak}건`, field && `같은 시야 ${field}건`].filter(Boolean).join(', ') : nPhoto + nChart > 1 ? '겹치는 그림을 찾지 못했습니다' : '비교할 그림이 없습니다';
  $('counts').textContent = `사진·젤 ${nPhoto}개와 그래프 ${nChart}개를 비교했습니다. 글자·모식도 등 ${r.panels.length - nPhoto - nChart}개는 제외했습니다.`;
  const bad = r.skipped.filter(s => s.problem);
  const none = nPhoto + nChart < 2;
  $('warn').hidden = !bad.length && !none;
  $('warn').textContent = (none ? '이 파일에는 비교할 그림이 거의 들어 있지 않습니다. 일부 학술지 PDF는 그림을 빼고 링크만 넣습니다. 그림이 들어 있는 원고나 PPTX로 검사해 주세요.\n' : '') + (bad.length ? `검사하지 못한 이미지가 ${bad.length}개 있습니다. 직접 확인해 주세요.\n` + bad.map(s => `${s.where}: ${s.reason}`).join('\n') : '');
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { io.unobserve(e.target); e.target.draw(); } }), { rootMargin: '600px' });
  r.findings.forEach((f, i) => {
    const c = card(r, f, i + 1, byId.get(f.a), byId.get(f.b));
    if (f.field && !r.findings[i - 1]?.field) $('cards').append(el('h3', 'group', '같은 시야로 보이는 겹침'));
    r.cards.push(c); $('cards').append(c.node); c.node.draw = c.draw; io.observe(c.node);
  });
  for (const p of r.panels) {
    const fig = el('figure'), st = el('div', 'stage'), cv = el('canvas'); st.append(cv);
    fig.append(st, el('figcaption', '', p.label));
    fig.draw = async () => paint(cv, await image(r, p), p.rect, 240);
    $(p.graphic && !p.chart ? 'excluded' : 'thumbs').append(fig); io.observe(fig);
  }
  for (const s of r.skipped.filter(s => !s.problem)) $('excluded').append(el('p', '', `${s.where}: ${s.reason}`));
  $('exbox').hidden = !$('excluded').childElementCount;
}

function describe(f) {
  const t = [];
  if (f.negative) t.push('흑백 반전');
  if (f.mirrored) t.push('좌우 반전');
  const a = Math.round(f.angle); if (Math.abs(a) >= 2) t.push(`${Math.abs(a)}° 회전`);
  if (f.scale > 1.08 || f.scale < 0.93) t.push(`크기 ${f.scale.toFixed(2)}배`);
  return t.length ? t.join(', ') + ' 후 일치' : '같은 방향, 같은 크기로 일치';
}

async function image(r, p) {
  const i = r.images.get(p.imageId);
  if (!i.img) { i.img = new Image(); i.img.src = i.url; }
  await i.img.decode(); return i.img;
}

function paint(cv, img, rect, max, quad) {
  const k = Math.min(max / Math.max(rect.w, rect.h), 4);
  cv.width = Math.max(1, rect.w * k); cv.height = Math.max(1, rect.h * k);
  const g = cv.getContext('2d'); g.imageSmoothingQuality = 'high';
  g.drawImage(img, rect.x, rect.y, rect.w, rect.h, 0, 0, cv.width, cv.height);
  if (!quad) return;
  const path = () => { g.beginPath(); quad.forEach(([x, y], i) => g[i ? 'lineTo' : 'moveTo']((x - rect.x) * k, (y - rect.y) * k)); g.closePath(); };
  const u = Math.max(cv.width, cv.height) / 160;
  path(); g.lineWidth = u * 2.4; g.strokeStyle = '#fff'; g.stroke();
  path(); g.lineWidth = u * 1.3; g.strokeStyle = '#d81b60'; g.stroke();
}
const quadOf = b => [[b.x, b.y], [b.x + b.w, b.y], [b.x + b.w, b.y + b.h], [b.x, b.y + b.h]];

function card(r, f, no, A, B) {
  const node = el('article', 'card'), head = el('header'), title = el('div');
  title.append(el('h3', '', `${no}. ${A === B ? A.label + ' 안에서 반복' : `${A.label} ↔ ${B.label}`}`));
  const how = el('p', 'how'); how.append(el('span', f.strong && !f.field ? 'level' : 'level weak', f.field ? '같은 시야' : f.strong ? '거의 확실' : '의심'),
    ` · ${f.chart ? '같은 그래프 · ' : ''}${describe(f)} · 표시 영역의 ${Math.round(f.agree * 100)}%가 같은 무늬`);
  title.append(how); head.append(title); node.append(head);
  const hint = f.field === 'zoom' ? '한 그림이 다른 그림의 일부를 확대한 것으로 보입니다. 확대 삽입 그림이라면 정상입니다.'
    : f.field ? '같은 자리를 찍은 두 그림으로 보입니다. 다른 채널, merge, 시간 경과라면 정상이고, 서로 다른 시료라면 중복입니다.'
    : f.chart ? '그래프 모양이 전체적으로 겹칩니다. 서로 다른 데이터라면 확인해 주세요.'
    : f.negative ? '한쪽의 밝고 어두움을 뒤집으면 겹칩니다.'
    : f.colorDiff > 0.12 ? '두 그림의 색이 다릅니다. 같은 시야의 다른 채널이나 merge라면 정상일 수 있습니다.' : '';
  if (hint) node.append(el('p', 'hint', hint));

  const pair = el('div', 'pair'), views = [[A, quadOf(f.boxA)], [B, f.quadB]].map(([p, q]) => {
    const fig = el('figure'), cap = el('figcaption'), loc = el('canvas', 'loc'), st = el('div', 'stage'), cv = el('canvas');
    cap.append(el('span', '', p.label), loc); st.append(cv); fig.append(cap, st); pair.append(fig);
    return { p, q, cv, loc };
  });
  const tools = el('div', 'tools'), btn = el('button', 'show', '맞춰 겹쳐 보기'), over = el('div', 'overlay');
  btn.type = 'button'; btn.setAttribute('aria-expanded', 'false'); over.hidden = true;
  btn.onclick = async () => {
    over.hidden = !over.hidden; btn.setAttribute('aria-expanded', String(!over.hidden)); btn.textContent = over.hidden ? '맞춰 겹쳐 보기' : '겹쳐 보기 닫기';
    if (!over.hidden && !over.childElementCount) overlay(over, f, await image(r, A), await image(r, B), A, B);
  };
  tools.append(btn, el('span', 'gap'));
  const marks = ['수정 필요', '문제 없음'].map(t => {
    const b = el('button', '', t); b.type = 'button'; b.setAttribute('aria-pressed', 'false');
    b.onclick = () => {
      const on = b.getAttribute('aria-pressed') !== 'true';
      marks.forEach(m => m.setAttribute('aria-pressed', 'false')); b.setAttribute('aria-pressed', String(on));
      node.classList.toggle('done', on && t === '문제 없음');
    };
    return b;
  });
  tools.append(...marks); node.append(pair, tools, over);

  let drawn;
  const draw = () => drawn ??= Promise.all(views.map(async v => {
    const img = await image(r, v.p), full = r.images.get(v.p.imageId);
    paint(v.cv, img, v.p.rect, 900, v.q);
    paint(v.loc, img, { x: 0, y: 0, w: full.w, h: full.h }, 160, quadOf(v.p.rect));
  }));
  return { node, draw };
}

/** B 를 A 의 좌표에 맞춰 돌려 놓고 나란히, 그리고 겹쳐서 보여 준다. */
function overlay(root, f, ia, ib, A, B) {
  const b = f.boxA, k = Math.min(4, 480 / Math.max(b.w, b.h)), m = f.M;
  const toB = new DOMMatrix([m[0], m[3], m[1], m[4], m[2], m[5]]);
  const view = new DOMMatrix([k, 0, 0, k, -b.x * k, -b.y * k]);
  const drawOn = (cv, alpha) => {
    cv.width = b.w * k; cv.height = b.h * k; const g = cv.getContext('2d'); g.imageSmoothingQuality = 'high';
    if (alpha < 1) { g.setTransform(view); g.drawImage(ia, 0, 0); }
    if (alpha > 0) {
      g.globalAlpha = alpha; g.setTransform(view.multiply(toB.inverse()));
      const r = B.rect; g.drawImage(ib, r.x, r.y, r.w, r.h, r.x, r.y, r.w, r.h);
    }
  };
  const add = (t, extra) => { const fig = el('figure'), cap = el('figcaption', '', t), st = el('div', 'stage'), cv = el('canvas'); st.append(cv); fig.append(cap, st); if (extra) fig.append(extra); root.append(fig); return cv; };
  drawOn(add(A === B ? '첫 번째 영역' : A.label), 0);
  drawOn(add((A === B ? '두 번째 영역' : B.label) + ' (방향·크기 맞춤)'), 1);
  const s = el('input'); s.type = 'range'; s.min = 0; s.max = 1; s.step = 0.01; s.value = 0.5; s.setAttribute('aria-label', '겹친 두 이미지의 투명도');
  const cv = add('겹쳐 보기: 막대를 좌우로 움직이세요', s); s.oninput = () => drawOn(cv, Number(s.value)); drawOn(cv, 0.5);
}

// 중복 탐지 워커. OpenCV 는 특징점(AKAZE) 추출과 비교에만 쓰고, 정렬·검증은 직접 계산한다.
/* global cv, importScripts, OPENCV_URL */
'use strict';
importScripts(OPENCV_URL);

const ready = new Promise(ok => {
  const done = () => { delete cv.then; ok(); };
  if (cv.Mat) done(); else cv.onRuntimeInitialized = done;
});

const N_FEAT = 700;
const WORK = 620;          // 패널을 √면적 ≈ 620px 로 맞춰 비교
const panels = new Map();
let akaze, bf, clahe;

const post = (id, result, transfer) => self.postMessage({ id, result }, transfer ?? []);
self.onmessage = async ({ data }) => {
  try {
    await ready;
    if (data.op === 'prep') post(data.id, prep(data));
    else if (data.op === 'load') { for (const p of data.panels) panels.set(p.id, p); post(data.id, true); }
    else if (data.op === 'pairs') post(data.id, data.pairs.flatMap(([a, b]) => {
      const A = panels.get(a), B = panels.get(b);
      return data.quick && !promising(A, B) ? [] : comparePanels(A, B);
    }));
    else if (data.op === 'ping') post(data.id, true);
  } catch (e) {
    self.postMessage({ id: data.id, error: typeof e === 'number' && cv.exceptionFromPtr ? cv.exceptionFromPtr(e).msg : (e?.message ?? String(e)) });
  }
};

/* ---------- 1. 패널 분리와 특징점 ---------- */

function prep({ imageId, rgba, w, h, chartsOnly }) {
  const px = new Uint8ClampedArray(rgba);
  const gray = toGray(px, w, 0, 0, w, h, false);
  // 검은 테두리로 둘러싼 블롯은 테두리 안쪽만 따로 떼어, 옆의 글자·눈금과 섞이지 않게 한다.
  const frames = chartsOnly ? [] : findFrames(gray, w, h), rest = frames.length ? px.slice() : px;
  for (const f of frames) for (let y = f.y0; y < f.y1; y++) {
    gray.fill(255, y * w + f.x0, y * w + f.x1); rest.fill(255, (y * w + f.x0) * 4, (y * w + f.x1) * 4);
  }
  const rects = [...frames.map(f => ({ ...f.inner, src: px })), ...splitPanels(gray, w, h)].sort((a, b) => a.y - b.y || a.x - b.x);
  const out = rects.map((r, i) => makePanel(r.src ?? rest, w, { x: r.x, y: r.y, w: r.w, h: r.h }, `${imageId}:${i}`, imageId, chartsOnly));
  return chartsOnly ? out.filter(p => p.chart) : out;
}

function toGray(px, W, x, y, w, h, useMax) {
  const g = new Uint8Array(w * h);
  for (let j = 0, o = 0; j < h; j++) for (let i = 0, p = ((y + j) * W + x) * 4; i < w; i++, p += 4)
    g[o++] = useMax ? Math.max(px[p], px[p + 1], px[p + 2]) : 0.299 * px[p] + 0.587 * px[p + 1] + 0.114 * px[p + 2];
  return g;
}

/** 가는 검은 선으로 둘러싼 네모(블롯 테두리)를 찾는다. */
function findFrames(g, W, H) {
  const DARK = 130, open = [], lines = [];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (g[y * W + x] >= DARK) continue;
      const a = x; while (x < W && g[y * W + x] < DARK) x++;
      if (x - a < 40) continue;
      const l = open.find(l => l.y1 === y && Math.abs(l.x0 - a) <= 4 && Math.abs(l.x1 - x) <= 4);
      if (l) l.y1 = y + 1; else { const n = { x0: a, x1: x, y0: y, y1: y + 1 }; open.push(n); lines.push(n); }
    }
    for (let i = open.length - 1; i >= 0; i--) if (open[i].y1 < y) open.splice(i, 1);
    if (lines.length > 4000) return [];
  }
  const thin = lines.filter(l => l.y1 - l.y0 <= 9), out = [];
  const col = (x, y0, y1) => { let n = 0; for (let y = y0; y < y1; y++) if (g[y * W + x] < DARK) n++; return n / (y1 - y0); };
  for (const t of thin) for (const b of thin) {
    if (b.y0 - t.y1 < 18 || Math.abs(b.x0 - t.x0) > 4 || Math.abs(b.x1 - t.x1) > 4) continue;
    const x0 = Math.min(t.x0, b.x0), x1 = Math.max(t.x1, b.x1);
    if ((x1 - x0) * (b.y1 - t.y0) > 0.5 * W * H) break;
    let l = -1, q = -1;
    for (let i = 0; i < 8; i++) { if (col(x0 + i, t.y1, b.y0) > 0.9) l = x0 + i; if (col(x1 - 1 - i, t.y1, b.y0) > 0.9) q = x1 - 1 - i; }
    if (l < 0 || q < 0) continue;
    while (l + 1 < q && col(l + 1, t.y1, b.y0) > 0.6) l++;
    while (q - 1 > l && col(q - 1, t.y1, b.y0) > 0.6) q--;
    const inner = { x: l + 2, y: t.y1 + 1, w: q - l - 3, h: b.y0 - t.y1 - 2 };
    if (inner.w >= 48 && inner.h >= 14 && inner.w > 0.8 * inner.h && bandLike(g, W, inner))
      out.push({ x0, x1, y0: t.y0, y1: b.y1, inner });
    break;
  }
  // 같은 틀이 두 번 잡히거나 겹쳐 있으면 가장 안쪽 것만 쓴다.
  const area = r => r.w * r.h, keep = [];
  for (const f of out.sort((a, b) => area(a.inner) - area(b.inner))) {
    const p = f.inner, hit = keep.some(({ inner: q }) => {
      const w = Math.min(p.x + p.w, q.x + q.w) - Math.max(p.x, q.x), h = Math.min(p.y + p.h, q.y + q.h) - Math.max(p.y, q.y);
      return w > 0 && h > 0 && w * h > 0.3 * area(q);
    });
    if (!hit) keep.push(f);
  }
  return keep;
}

/** 네모 안에 번지는 밴드나 사진이 있는지. 그래프의 빈 막대나 빗금 막대는 아니다. */
function bandLike(g, W, r) {
  let ramp = 0, sharp = 0, n = 0; const hist = new Uint32Array(256);
  for (let y = r.y + 1; y < r.y + r.h - 1; y++) for (let x = r.x + 1; x < r.x + r.w - 1; x++) {
    const o = y * W + x, d = Math.max(Math.abs(g[o] - g[o - 1]), Math.abs(g[o] - g[o + 1]), Math.abs(g[o] - g[o - W]), Math.abs(g[o] - g[o + W]));
    n++; hist[g[o]]++; if (d >= 3 && d < 30) ramp++; else if (d >= 30) sharp++;
  }
  let lo = 0, hi = 255; for (let k = 0; (k += hist[lo]) < 0.02 * n;) lo++; for (let k = 0; (k += hist[hi]) < 0.02 * n;) hi--;
  let mid = 0; for (let k = 0; (k += hist[mid]) < 0.5 * n;) mid++;
  return mid >= 120 && hi - lo > 40 && ramp > 0.06 * n && sharp < 0.6 * ramp;
}

/** 왼쪽 세로축과 아래 가로축이 모서리에서 만나는지. */
function hasAxes(g, w, h) {
  if (w < 80 || h < 80) return false;
  const DARK = 150, V = [], U = [];
  // 축의 바깥쪽(왼쪽, 아래쪽)은 비어 있다. 색을 채운 도형의 가장자리와 구별한다.
  const light = (x, y, dx, dy, n) => { let k = 0; for (let i = 0; i < n; i++, x += dx, y += dy) if (x >= 0 && y < h && g[y * w + x] < DARK) k++; return k < 0.3 * n; };
  for (let x = 0; x < w * 0.6; x++) { let n = 0; for (let y = 0; y <= h; y++) { if (y < h && g[y * w + x] < DARK) n++; else { if (n >= 0.45 * h && light(x - 8, y - n, 0, 1, n)) V.push({ x, end: y }); n = 0; } } }
  for (let y = h * 0.4 | 0; y < h; y++) { let n = 0; for (let x = 0; x <= w; x++) { if (x < w && g[y * w + x] < DARK) n++; else { if (n >= 0.45 * w && light(x - n, y + 8, 1, 0, n)) U.push({ y, start: x - n }); n = 0; } } }
  return V.some(v => U.some(u => Math.abs(v.end - u.y) < 0.12 * h && Math.abs(v.x - u.start) < 0.12 * w));
}

/** 흰 여백을 따라 그림을 패널로 나눈다(재귀 XY-cut). */
function splitPanels(g, W, H) {
  const INK = 244, MIN = 40;
  const S = new Uint32Array((W + 1) * (H + 1)); // 잉크 픽셀 적분 영상
  for (let y = 0; y < H; y++) for (let x = 0, row = 0; x < W; x++) {
    row += g[y * W + x] < INK ? 1 : 0;
    S[(y + 1) * (W + 1) + x + 1] = S[y * (W + 1) + x + 1] + row;
  }
  const ink = (x0, y0, x1, y1) => S[y1 * (W + 1) + x1] - S[y0 * (W + 1) + x1] - S[y1 * (W + 1) + x0] + S[y0 * (W + 1) + x0];
  const out = [];

  function runs(r, horizontal) {
    const [a, b] = horizontal ? [r.y0, r.y1] : [r.x0, r.x1];
    const span = horizontal ? r.x1 - r.x0 : r.y1 - r.y0, tol = Math.floor(span * 0.003);
    const segs = []; let start = -1, blank = 0;
    for (let i = a; i <= b; i++) {
      const isInk = i < b && (horizontal ? ink(r.x0, i, r.x1, i + 1) : ink(i, r.y0, i + 1, r.y1)) > tol;
      if (isInk) { if (start < 0) start = i; blank = 0; }
      else if (start >= 0 && (++blank >= 2 || i === b)) { segs.push([start, i === b ? b - blank + 1 : i - blank + 1]); start = -1; blank = 0; }
    }
    return segs;
  }
  function visit(r, depth) {
    const v = runs(r, false), hz = runs(r, true);
    if (!v.length || !hz.length) return [];
    const t = { x0: v[0][0], x1: v.at(-1)[1], y0: hz[0][0], y1: hz.at(-1)[1] };
    if (t.x1 - t.x0 < MIN || t.y1 - t.y0 < MIN) {
      // 배경이 하얗게 날아간 얇은 블롯은 여백을 되돌려 살린다.
      if (Math.min(t.x1 - t.x0, t.y1 - t.y0) < 12 || Math.max(t.x1 - t.x0, t.y1 - t.y0) < 80) return [];
      const px = Math.max(0, Math.ceil((MIN + 4 - (t.x1 - t.x0)) / 2)), py = Math.max(0, Math.ceil((MIN + 4 - (t.y1 - t.y0)) / 2));
      const p = { x0: Math.max(0, t.x0 - px), x1: Math.min(W, t.x1 + px), y0: Math.max(0, t.y0 - py), y1: Math.min(H, t.y1 + py) };
      return p.x1 - p.x0 >= MIN && p.y1 - p.y0 >= MIN && !isGraphic(g, W, p.x0, p.y0, p.x1, p.y1) ? [p] : [];
    }
    if (depth < 8) for (const [segs, horizontal] of hz.length >= v.length ? [[hz, true], [v, false]] : [[v, false], [hz, true]]) {
      if (segs.length < 2) continue;
      const kids = segs.flatMap(([a, b]) => visit(horizontal ? { ...t, y0: a, y1: b } : { ...t, x0: a, x1: b }, depth + 1));
      // 나눴을 때 내용이 많이 사라지면(글자, 밴드 등) 나누지 않는다.
      const kept = kids.reduce((s, k) => s + ink(k.x0, k.y0, k.x1, k.y1), 0);
      if (!kids.length || kept < 0.7 * ink(t.x0, t.y0, t.x1, t.y1)) continue;
      // 그래프 본체와 축 제목은 한 덩어리로 둔다.
      const big = kids.reduce((m, k) => Math.max(m, (k.x1 - k.x0) * (k.y1 - k.y0)), 0);
      if (big > 0.6 * (t.x1 - t.x0) * (t.y1 - t.y0) && isGraphic(g, W, t.x0, t.y0, t.x1, t.y1)) return [t];
      return kids;
    }
    return [t];
  }
  out.push(...visit({ x0: 0, y0: 0, x1: W, y1: H }, 0));
  return out.map(r => ({ x: r.x0, y: r.y0, w: r.x1 - r.x0, h: r.y1 - r.y0 }));
}

/**
 * 그래프·글자·모식도인지. 이런 그림은 평평한 면과 가는 선으로만 이뤄지고,
 * 사진·젤·블롯에는 부드럽게 이어지는 명암(soft)이 넓게 있다.
 */
function isGraphic(g, W, x0, y0, x1, y1) {
  if (!looksGraphic(g, W, x0, y0, x1, y1, 0.52)) return false;
  // 크게 늘린 사진은 명암이 완만해져 그림처럼 보일 수 있어 절반 크기로 한 번 더 확인한다.
  const w = (x1 - x0) >> 1, h = (y1 - y0) >> 1;
  if (Math.min(w, h) < 40) return true;
  const s = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0, o = (y0 + 2 * y) * W + x0; x < w; x++, o += 2)
    s[y * w + x] = (g[o] + g[o + 1] + g[o + W] + g[o + W + 1]) >> 2;
  return looksGraphic(s, w, 0, 0, w, h, 0.38);
}

function looksGraphic(g, W, x0, y0, x1, y1, plain) {
  x0 = Math.max(1, x0); y0 = Math.max(1, y0); x1 = Math.min(W - 1, x1); y1 = Math.min(g.length / W - 1, y1);
  const w = x1 - x0, h = y1 - y0;
  if (w < 8 || h < 8) return true;
  const S = new Uint32Array((w + 1) * (h + 1)); // 명암이 없거나 너무 날카로운 픽셀 수의 적분 영상
  let flat = 0, sharp = 0, white = 0, soft = 0, dark = 0, faint = 0, edge = 0, ramp = 0; const n = w * h;
  for (let y = 0; y < h; y++) for (let x = 0, row = 0; x < w; x++) {
    let lo = 255, hi = 0;
    for (let j = -1; j <= 1; j++) for (let i = -1, o = (y0 + y + j) * W + x0 + x; i <= 1; i++) {
      const v = g[o + i]; if (v < lo) lo = v; if (v > hi) hi = v;
    }
    const d = hi - lo;
    if (d <= 6) flat++; else if (d >= 70) sharp++;
    if (lo >= 244) white++; else if (hi < 70) dark++;
    if (d > 3) faint++;
    if (d >= 40) edge++; else if (d > 6 && d < 20) ramp++;
    row += d <= 6 || d >= 70 ? 1 : 0;
    S[(y + 1) * (w + 1) + x + 1] = S[y * (w + 1) + x + 1] + row;
  }
  for (let y = 7; y <= h; y++) for (let x = 7, o = y * (w + 1), p = (y - 7) * (w + 1); x <= w; x++)
    if (S[o + x] - S[p + x] - S[o + x - 7] + S[p + x - 7] === 0) soft++;
  const rough = n - flat;
  // 어두운 배경은 형광 사진이다. 글씨, 화살표, 눈금 막대가 얹혀 있어도 빼지 않는다.
  if (dark > 0.3 * n) return faint < 0.002 * n;
  // 칸마다 색을 칠한 표(히트맵)와 색 띠: 고른 면과 또렷한 선뿐이고 은은한 명암(ramp)이 적다.
  if (white < 0.3 * n && flat > plain * n && faint - rough < 0.06 * n && edge > 0.2 * rough && ramp < 0.26 * rough) return true;
  if (white < 0.3 * n) return rough < 0.004 * n || (soft < 0.003 * n &&
    ((flat > 0.55 * n && sharp > 0.24 * rough) || (white > 0.15 * n && (sharp > 0.3 * rough || flat > 0.6 * n))));
  return rough < 0.004 * n || (flat > 0.55 * n && sharp > 0.24 * rough && soft < 0.015 * n) ||
    (white > 0.3 * n && flat > 0.6 * n && soft < 0.012 * n) ||
    (soft < 0.003 * n && (sharp > 0.3 * rough || flat > 0.6 * n));
}

function makePanel(px, W, r, id, imageId, chartsOnly) {
  const G = 24, tiles = new Float32Array(G * G * 3); // 부분별 색(채널 사진 구별용)
  const hues = new Uint32Array(6); // 빨강 노랑 초록 청록 파랑 자홍
  let tint = 0, sum = 0, cr = 0, cg = 0, cb = 0; const col = [1, 1, 1]; // col: 어두운 배경을 뺀 대표 색
  for (let y = r.y; y < r.y + r.h; y += 2) for (let x = r.x, p = (y * W + r.x) * 4; x < r.x + r.w; x += 2, p += 8) {
    cr += px[p]; cg += px[p + 1]; cb += px[p + 2]; sum += 1;
    const R = px[p], g = px[p + 1], B = px[p + 2], hi = Math.max(R, g, B), d = hi - Math.min(R, g, B);
    if (d > 24) tint++;
    if (d > 50) hues[Math.round((hi === R ? (g - B) / d + 6 : hi === g ? (B - R) / d + 2 : (R - g) / d + 4)) % 6]++;
    if (Math.max(px[p], px[p + 1], px[p + 2]) > 60) {
      const o = (((y - r.y) * G / r.h | 0) * G + ((x - r.x) * G / r.w | 0)) * 3;
      tiles[o] += px[p]; tiles[o + 1] += px[p + 1]; tiles[o + 2] += px[p + 2]; col[0] += px[p]; col[1] += px[p + 1]; col[2] += px[p + 2]; }
  }
  const mean = (cr + cg + cb) / (3 * sum), tot = col[0] + col[1] + col[2];
  // 어두운 형광 사진은 밝기 가중 평균 대신 최댓값을 써서 파란색(DAPI)이 묻히지 않게 한다.
  const native = toGray(px, W, r.x, r.y, r.w, r.h, mean < 90);
  const p = { id, imageId, rect: r, chroma: col.map(c => c / tot), tiles, graphic: chartsOnly || isGraphic(native, r.w, 0, 0, r.w, r.h), mono: tint < 0.02 * sum };
  // 흰 바탕의 색 글씨 한 줄
  if (!p.mono && r.h < 70 && native.reduce((k, v) => k + (v >= 240 ? 1 : 0), 0) > 0.35 * native.length) p.graphic = true;
  const lit = hues.reduce((a, b) => a + b, 0);
  p.colors = hues.filter(n => n > 0.07 * lit).length;
  p.axes = mean > 120 && hasAxes(native, r.w, r.h);
  p.chart = p.graphic && p.axes;
  if (p.graphic && !p.chart) return p; // 비교하지 않을 그림

  const s = Math.min(3, WORK / Math.sqrt(r.w * r.h));
  p.s = s; p.w = Math.round(r.w * s); p.h = Math.round(r.h * s);
  const src = cv.matFromArray(r.h, r.w, cv.CV_8UC1, native), g = new cv.Mat(), eq = new cv.Mat(), fl = new cv.Mat();
  cv.resize(src, g, new cv.Size(p.w, p.h), 0, 0, s < 1 ? cv.INTER_AREA : cv.INTER_CUBIC);
  p.gray = new Uint8Array(g.data);
  p.dark = p.gray.reduce((k, v) => k + (v < 70 ? 1 : 0), 0) > 0.3 * p.gray.length;
  // 어두운 바탕의 흑백 젤은 색을 뒤집은 것도 만들어 밝은 바탕의 블롯과 비교한다.
  const inv = p.mono && !p.graphic && p.gray.reduce((k, v) => k + (v < 128 ? 1 : 0), 0) > 0.5 * p.gray.length ? p.gray.map(v => 255 - v) : null;
  p.text = p.dark ? textLines(p.gray, p.w, p.h, s, textMask(p.gray, p.w, p.h)) : null;
  if (p.text) { // 글씨 자리를 배경 밝기로 메워 주변 세포의 비교를 방해하지 않게 한다.
    const count = new Uint32Array(256); let n = 0, bg = 0;
    p.gray.forEach((v, i) => { if (!p.text[i]) { count[v]++; n++; } });
    for (let k = count[0]; k < n / 2; k += count[++bg]);
    p.gray.forEach((v, i) => { if (p.text[i]) p.gray[i] = bg; });
    g.data.set(p.gray);
  }
  // 같은 모양이 가로세로로 되풀이되는 그림. 촘촘하면 웰 플레이트 그림으로 보고 뺀다.
  const pitch = p.graphic ? 0 : lattice(p.gray, p.w, p.h);
  p.lattice = pitch > 0;
  if (p.lattice && !p.dark && pitch < 0.22) p.graphic = true;
  clahe ??= new cv.CLAHE(3, new cv.Size(8, 8));
  clahe.apply(g, eq);
  const cap = Math.max(260, Math.min(N_FEAT, Math.round(r.w * r.h / 40))); // 작은 그림은 늘려도 정보가 늘지 않는다
  p.feat = features(eq, p.text, false, cap);
  cv.flip(eq, fl, 1);
  p.flip = features(fl, p.text, true, cap);
  p.thumb = thumbnail(p.gray, p.w, p.h);
  if (inv) {
    g.data.set(inv); clahe.apply(g, eq); cv.flip(eq, fl, 1);
    p.inv = { gray: inv, dark: false, text: null, feat: features(eq, null, false, cap), flip: features(fl, null, true, cap), thumb: thumbnail(inv, p.w, p.h), inv: null };
  }
  src.delete(); g.delete(); eq.delete(); fl.delete();
  return p;
}

/** 두 방향으로 되풀이되는 격자의 간격(변 길이에 대한 비율, 큰 쪽). 격자가 아니면 0. */
function lattice(g, w, h) {
  const f = Math.max(w, h) / 96, W = Math.round(w / f), H = Math.round(h / f);
  if (Math.min(W, H) < 24) return 0;
  const src = cv.matFromArray(h, w, cv.CV_8UC1, g), d = new cv.Mat();
  cv.resize(src, d, new cv.Size(W, H), 0, 0, cv.INTER_AREA);
  const s = Float32Array.from(d.data); src.delete(); d.delete();
  const mx = Math.floor(W * 0.45), my = Math.floor(H * 0.45), L = 2 * mx + 1, r = new Float32Array(L * (my + 1));
  for (let dy = 0; dy <= my; dy++) for (let dx = dy ? -mx : 0; dx <= mx; dx++) {
    let n = 0, a = 0, b = 0, aa = 0, bb = 0, ab = 0;
    for (let y = 0; y < H - dy; y++) for (let x = Math.max(0, -dx), o = y * W, e = Math.min(W, W - dx); x < e; x++) {
      const p = s[o + x], q = s[o + dy * W + x + dx]; n++; a += p; b += q; aa += p * p; bb += q * q; ab += p * q;
    }
    const va = aa - a * a / n, vb = bb - b * b / n;
    r[dy * L + dx + mx] = va > n && vb > n ? (ab - a * b / n) / Math.sqrt(va * vb) : 0;
  }
  const at = (x, y) => y < 0 || (y === 0 && x < 0) ? r[-y * L - x + mx] : r[y * L + x + mx], peaks = [];
  for (let y = 0; y < my; y++) for (let x = 1 - mx; x < mx; x++) {
    const c = at(x, y);
    if (c < 0.7 || (y === 0 && x <= 0) || Math.hypot(x, y) < 5) continue;
    let top = true;
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) if ((i || j) && at(x + i, y + j) > c) top = false;
    if (top) peaks.push({ x, y, len: Math.hypot(x, y) });
  }
  peaks.sort((p, q) => p.len - q.len);
  const p = peaks[0], q = p && peaks.find(q => Math.abs(p.x * q.y - p.y * q.x) > 0.5 * p.len * q.len);
  return q ? Math.max(...[p, q].map(k => Math.max(Math.abs(k.x) / W, k.y / H))) : 0;
}

/** 어두운 사진에 박힌 글씨·화살표·눈금 막대. 여러 사진에 똑같이 들어가므로 비교에서 뺀다. */
function textMask(g, w, h) {
  const seen = new Uint8Array(w * h), mask = new Uint8Array(w * h); let any = false;
  for (let s = 0; s < g.length; s++) {
    if (g[s] < 170 || seen[s]) continue;
    const comp = [s]; seen[s] = 1; let top = 0;
    for (let k = 0; k < comp.length; k++) {
      const q = comp[k], x = q % w; if (g[q] > top) top = g[q];
      for (const r of [x > 0 ? q - 1 : -1, x < w - 1 ? q + 1 : -1, q - w, q + w])
        if (r >= 0 && r < g.length && !seen[r] && g[r] >= 170) { seen[r] = 1; comp.push(r); }
    }
    if (comp.length < 20) continue;
    // 글씨는 밝기가 고르고 윤곽이 뚝 끊긴다. 세포는 밝기가 고르지 않고 가장자리가 번진다.
    let even = 0, edge = 0, cut = 0;
    for (const q of comp) {
      if (g[q] >= top - 12) even++;
      const x = q % w, y = q / w | 0;
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const u = x + dx, v = y + dy; if (u < 0 || v < 0 || u >= w || v >= h || g[v * w + u] >= 170) continue;
        edge++; const a = x + 3 * dx, b = y + 3 * dy;
        if (a < 0 || b < 0 || a >= w || b >= h || g[b * w + a] < top - 110) cut++;
      }
    }
    if (even < 0.4 * comp.length || cut < 0.7 * edge) continue;
    any = true;
    for (const q of comp) { const x = q % w, y = q / w | 0;
      for (let v = Math.max(0, y - 5); v <= Math.min(h - 1, y + 5); v++) mask.fill(1, v * w + Math.max(0, x - 5), v * w + Math.min(w, x + 6)); }
  }
  return any ? mask : null;
}

/** 색이 있거나 어두운 라벨 글씨. 낱글자 하나로는 세포와 구별이 안 되므로, 밑줄이 맞는 비슷한 크기의 조각이 셋 이상 나란할 때만 글씨로 본다. */
function textLines(g, w, h, s, mask) {
  const far = 2 + Math.ceil(1.5 * s);
  for (const level of [170, 120, 80]) {
    const seen = new Uint8Array(w * h), parts = [];
    for (let i = 0; i < g.length; i++) {
      if (g[i] < level || seen[i]) continue;
      const comp = [i]; seen[i] = 1; let x0 = w, x1 = 0, y0 = h, y1 = 0, top = 0;
      for (let k = 0; k < comp.length; k++) {
        const q = comp[k], x = q % w, y = q / w | 0;
        x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); top = Math.max(top, g[q]);
        for (const r of [x > 0 ? q - 1 : -1, x < w - 1 ? q + 1 : -1, q - w, q + w]) if (r >= 0 && r < g.length && !seen[r] && g[r] >= level) { seen[r] = 1; comp.push(r); }
      }
      const cw = x1 - x0 + 1, ch = y1 - y0 + 1;
      if (ch < 10 || ch > 0.4 * h || cw > 1.6 * ch || comp.length < 20) continue;
      let edge = 0, cut = 0;
      for (const q of comp) { const x = q % w, y = q / w | 0;
        for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const u = x + dx, v = y + dy; if (u < 0 || v < 0 || u >= w || v >= h || g[v * w + u] >= level) continue;
          edge++; const a = x + far * dx, b = y + far * dy; if (a < 0 || b < 0 || a >= w || b >= h || g[b * w + a] < 0.55 * top) cut++;
        } }
      if (cut >= 0.6 * edge) parts.push({ comp, x0, x1, y1, ch });
    }
    parts.sort((a, b) => a.x0 - b.x0);
    const next = parts.map(p => parts.findIndex(q => q !== p && q.x0 > p.x0 && q.x0 - p.x1 < 0.6 * Math.max(p.ch, q.ch) && q.x0 > p.x1 - 3 &&
      Math.abs(q.y1 - p.y1) < 0.2 * Math.max(p.ch, q.ch) && Math.min(p.ch, q.ch) > 0.55 * Math.max(p.ch, q.ch)));
    const used = new Set();
    parts.forEach((_, i) => { const run = []; for (let k = i; k >= 0; k = next[k]) run.push(k); if (run.length >= 3) run.forEach(k => used.add(k)); });
    for (const k of used) { mask ??= new Uint8Array(w * h);
      for (const q of parts[k].comp) { const x = q % w, y = q / w | 0;
        for (let v = Math.max(0, y - 5); v <= Math.min(h - 1, y + 5); v++) mask.fill(1, v * w + Math.max(0, x - 5), v * w + Math.min(w, x + 6)); } }
  }
  return mask;
}

function features(mat, text, flipped, limit) {
  if (!akaze) { akaze = new cv.AKAZE(); akaze.setThreshold(0.0001); }
  const kps = new cv.KeyPointVector(), desc = new cv.Mat(), mask = new cv.Mat();
  akaze.detectAndCompute(mat, mask, kps, desc);
  const n = kps.size(), all = [];
  for (let i = 0; i < n; i++) {
    const k = kps.get(i), x = Math.round(k.pt.x), y = Math.round(k.pt.y);
    if (text && text[Math.min(mat.rows - 1, y) * mat.cols + (flipped ? mat.cols - 1 - Math.min(mat.cols - 1, x) : Math.min(mat.cols - 1, x))]) continue;
    all.push([k.response, k.pt.x, k.pt.y, k.size, k.angle, i]);
  }
  all.sort((a, b) => b[0] - a[0]);
  // 한곳에 몰리지 않도록 8x8 격자마다 상한을 둔다.
  const cap = Math.ceil(limit / 28), cells = new Uint16Array(64), pick = [], rest = [];
  for (const k of all) {
    const c = Math.min(7, k[1] / mat.cols * 8 | 0) + 8 * Math.min(7, k[2] / mat.rows * 8 | 0);
    (cells[c]++ < cap ? pick : rest).push(k);
  }
  const sel = pick.concat(rest).slice(0, limit), L = desc.cols;
  const kp = new Float32Array(sel.length * 4), d = new Uint8Array(sel.length * L);
  sel.forEach((k, i) => {
    kp.set([k[1], k[2], k[3], k[4] * Math.PI / 180], i * 4);
    d.set(desc.data.subarray(k[5] * L, (k[5] + 1) * L), i * L);
  });
  kps.delete(); desc.delete(); mask.delete();
  return { n: sel.length, L, kp, d };
}

/* ---------- 2. 두 패널 비교 ---------- */

/** 일치점이 패널에서 차지하는 범위 [가로, 세로]. 우연히 닮은 것은 밴드나 세포 하나에 몰려 있다. */
function spread(ps, A, B) {
  const ext = (k, n) => { const v = ps.map(p => p[k]).sort((a, b) => a - b), i = Math.floor(v.length * 0.1); return (v[v.length - 1 - i] - v[i]) / n; };
  const a = [ext('x', A.w), ext('y', A.h)], b = [ext('u', B.w), ext('v', B.h)];
  return a[0] * a[1] > b[0] * b[1] ? a : b;
}

function comparePanels(A, B) {
  if (!!A.chart !== !!B.chart) return [];
  if (A.chart) return A === B ? [] : compareCharts(A, B);
  const blot = A.mono && B.mono;
  let negative = false;
  if (blot && !A.inv !== !B.inv) { negative = true; if (A.inv) A = { ...A, ...A.inv }; else B = { ...B, ...B.inv }; }
  const self_ = A === B, found = [], grid = A.lattice && B.lattice;
  if (self_ && grid) return found; // 격자는 어디를 옮겨도 자기 자신과 닮는다
  for (const mirrored of [false, true]) {
    let pairs = matchFeatures(A.feat, mirrored ? B.flip : B.feat, self_ && !mirrored);
    for (let round = 0; round < (self_ ? 5 : 3) && pairs.length >= 7; round++) {
      const m = fitTransform(pairs);
      if (!m) break;
      pairs = pairs.filter(p => !m.inliers.includes(p));
      const M = mirrored ? unflip(m.M, B.w) : m.M;
      const n = m.inliers.length;
      if (n < (blot && !(A.dark && B.dark) ? (self_ ? 40 : 15) : 8)) break; // 남은 일치점으로는 증거가 모자란다
      const v = verify(A, B, M, self_);
      const need = self_ ? 0.8 : 0.55;
      if (v) v.spread = spread(m.inliers, A, B);
      if (v && n >= 7 && v.agree >= need && credible(n, v) && !(grid && gridOnly(v)) &&
        ((blot && blotOk(n, v, self_, negative)) || ((!blot || (A.dark && B.dark && v.fine >= 0.8)) && photoOk(n, v, self_))) &&
        !(A.axes && B.axes && v.white > 0.15 && (v.agree < 0.93 || v.cover < 0.7))) add(found, A, B, M, mirrored, n, v, self_);
    }
  }
  if (!self_ && !found.length) { const d = compareWhole(A, B); if (d && !(grid && gridOnly(d.v)) && (!blot || blotOk(0, d.v, false, negative))) add(found, A, B, d.M, d.mirrored, 0, d.v, false); }
  if (negative) for (const f of found) f.negative = true;
  return found;
}

/**
 * 흑백 블롯·젤. 잘라 붙이지 않은 한 밴드 하나만 겹칠 수는 없다. 띠 전체가 배경 잡음까지 같거나,
 * 일부라면 잡음이 뚜렷이 같다는 증거가 많아야 한다.
 */
function blotOk(n, v, self_, negative) {
  if (self_) return n >= 40 && v.fine >= 0.8 && v.agree >= 0.85;
  const wide = v.spread ? Math.max(...v.spread) >= 0.5 : v.cover >= 0.7; // 한 밴드가 아니라 띠 전체에 걸쳐 맞는지
  if (n === 0) return v.cover >= 0.7 && v.fine >= 0.75 && v.agree >= 0.8;
  if (!wide) return n >= 40 && v.fine >= 0.7 && v.agree >= 0.8;
  if (negative) return n >= 60 && v.agree >= 0.75; // 반전하면 흔한 밴드 모양끼리도 닮기 쉽다
  return n >= 60 || (n >= 28 && v.agree >= 0.7) || (n >= 15 && v.cover >= 0.55 && v.fine >= 0.6 && v.agree >= 0.75);
}
/** 컬러 사진. 일치점이 적거나 거의 흰 바탕(글자, 그래프)에서만 맞은 것은 버린다. */
function photoOk(n, v, self_) {
  if (n < 12 && !(v.fine >= 0.8 && v.agree >= 0.8)) return false;
  if (n < 20 && v.agree < 0.7) return false;
  // 세포 하나 크기만 닮은 것은 우연일 때가 많다.
  const most = Math.max(...v.spread);
  if (n < 60 && most < 0.15) return false; // 화살표나 글자 하나에 몰려 있다
  const wide = !self_ && v.spread[0] >= 0.4 && v.spread[1] >= 0.4; // 사진 전체에 걸쳐 맞는다
  if (v.area < 0.1 && n < 25 && !wide && !(n >= 15 && v.fine >= 0.75 && v.agree >= 0.9 && most >= 0.25 && !self_)) return false;
  if (self_ && v.area < 0.015 && n < 40) return false;
  return v.white < 0.4 || n >= 60;
}

/** 그래프는 축만 같을 때가 많으므로 전체가 빈틈없이 겹칠 때만 같은 그래프로 본다. */
function compareCharts(A, B) {
  const found = [], ratio = A.w / A.h / (B.w / B.h);
  if (ratio < 0.75 || ratio > 1.33) return found;
  const m = fitTransform(matchFeatures(A.feat, B.feat, false));
  if (!m || m.inliers.length < 20) return found;
  const v = verify(A, B, m.M, false, true);
  if (v && v.agree >= 0.93 && v.fine >= 0.8 && v.cover >= 0.7) { add(found, A, B, m.M, false, m.inliers.length, v, false); for (const f of found) f.chart = true; }
  return found;
}

/** 격자만 겹치고 칸 안의 내용은 다른 경우(마이크로웰 등). */
const gridOnly = v => v.agree < 0.8 || v.fine < 0.5;

/** 패널이 아주 많을 때 쓰는 예비 비교. 뚜렷한 특징점 일부만 맞춰 보고 가망이 없으면 건너뛴다. */
function promising(A, B) {
  if (A === B || A.chart || B.chart) return true;
  const swap = A.mono && B.mono && !A.inv !== !B.inv, a = swap && A.inv ? A.inv : A, b = swap && B.inv ? B.inv : B;
  const n = Math.min(130, a.feat.n), top = { n, L: a.feat.L, kp: a.feat.kp, d: a.feat.d.subarray(0, n * a.feat.L) };
  for (const f of [b.feat, b.flip]) {
    const ps = matchFeatures(top, f, false);
    if (ps.length < 5) continue;
    // 이동·회전·크기가 서로 맞는 일치점이 몇 개인지 한 점씩 기준으로 센다.
    for (const p of ps) {
      const c = p.s * Math.cos(p.t), q = p.s * Math.sin(p.t); let k = 0;
      for (const o of ps) {
        const x = o.x - p.x, y = o.y - p.y, e = Math.hypot(p.u + c * x - q * y - o.u, p.v + q * x + c * y - o.v);
        if (e < 6 + 0.12 * p.s * Math.hypot(x, y)) k++;
      }
      if (k >= 5) return true;
    }
  }
  return false;
}

/** 미세 무늬가 압축으로 사라진 그림은 일치점 수와 일치율을 더 엄격하게 본다. */
const credible = (n, v) => v.fine >= 0.5 || (n >= 20 && v.fine >= 0.15) || (n >= 12 && v.fine >= 0.3 && v.area >= 0.2);

function add(found, A, B, M, mirrored, inliers, v, self_) {
  const quadB = corners(v.box).map(([x, y]) => apply(M, x, y));
  const f = { a: A.id, b: B.id, M: toImage(A, B, M), mirrored, inliers, agree: v.agree, ncc: v.ncc, fine: v.fine, area: v.area, cover: v.cover, spread: v.spread,
    boxA: imageBox(A, v.box), quadB: quadB.map(([x, y]) => [x / B.s + B.rect.x, y / B.s + B.rect.y]) };
  const det = M[0] * M[4] - M[1] * M[3];
  f.scale = Math.sqrt(Math.abs(det)) * A.s / B.s;
  f.angle = Math.atan2(M[3], M[0]) * 180 / Math.PI;
  if (mirrored) f.angle = Math.atan2(-M[3], -M[0]) * 180 / Math.PI; // 좌우 반전 후의 회전각
  const ca = hue(A, f.boxA), cb = hue(B, bounds(f.quadB)); // 겹친 영역끼리의 색 차이
  f.colorDiff = Math.hypot(...ca.map((c, i) => c - cb[i]));
  f.strong = v.agree >= 0.8 && v.ncc >= 0.88 && v.fine >= (self_ ? 0.75 : 0.35) && (inliers >= 15 || inliers === 0);
  if (self_) {
    // A→B 와 B→A 로 두 번 잡힌 것은 하나로
    const bb = bounds(f.quadB);
    // 둥근 세포나 대칭 무늬가 제자리에서 자기 자신과 맞은 경우는 뺀다.
    const gap = Math.hypot(f.boxA.x + f.boxA.w / 2 - bb.x - bb.w / 2, f.boxA.y + f.boxA.h / 2 - bb.y - bb.h / 2);
    if (gap < 0.5 * Math.max(f.boxA.w, f.boxA.h) || iou(f.boxA, bb) > 0.3) return;
    if (found.some(o => (iou(o.boxA, f.boxA) > 0.3 && iou(bounds(o.quadB), bb) > 0.3) ||
      (iou(o.boxA, bb) > 0.3 && iou(bounds(o.quadB), f.boxA) > 0.3))) return;
  } else if (found.some(o => iou(o.boxA, f.boxA) > 0.5 && iou(bounds(o.quadB), bounds(f.quadB)) > 0.5)) return;
  found.push(f);
}

function hue(P, b) {
  const G = 24, c = [1, 1, 1], at = (v, o, n) => Math.max(0, Math.min(G - 1, Math.floor((v - o) / n * G)));
  for (let y = at(b.y, P.rect.y, P.rect.h); y <= at(b.y + b.h, P.rect.y, P.rect.h); y++) for (let x = at(b.x, P.rect.x, P.rect.w); x <= at(b.x + b.w, P.rect.x, P.rect.w); x++)
    for (let k = 0; k < 3; k++) c[k] += P.tiles[(y * G + x) * 3 + k];
  const t = c[0] + c[1] + c[2]; return c.map(v => v / t);
}
const apply = (M, x, y) => [M[0] * x + M[1] * y + M[2], M[3] * x + M[4] * y + M[5]];
const corners = b => [[b.x, b.y], [b.x + b.w, b.y], [b.x + b.w, b.y + b.h], [b.x, b.y + b.h]];
const unflip = (M, w) => [-M[0], -M[1], w - 1 - M[2], M[3], M[4], M[5]];
const imageBox = (P, b) => ({ x: b.x / P.s + P.rect.x, y: b.y / P.s + P.rect.y, w: b.w / P.s, h: b.h / P.s });
function toImage(A, B, M) { // 작업 좌표계 → 원본 이미지 좌표계
  const k = A.s / B.s, [a, b, c, d, e, f] = M;
  return [a * k, b * k, c / B.s + B.rect.x - (a * A.rect.x + b * A.rect.y) * k,
          d * k, e * k, f / B.s + B.rect.y - (d * A.rect.x + e * A.rect.y) * k];
}
function bounds(q) {
  const xs = q.map(p => p[0]), ys = q.map(p => p[1]), x = Math.min(...xs), y = Math.min(...ys);
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}
function iou(a, b) {
  const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x), h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  return w > 0 && h > 0 ? w * h / (a.w * a.h + b.w * b.h - w * h) : 0;
}

function matchFeatures(fa, fb, same) {
  if (fa.n < 7 || fb.n < 7) return [];
  bf ??= new cv.BFMatcher(cv.NORM_HAMMING, false);
  const da = cv.matFromArray(fa.n, fa.L, cv.CV_8UC1, fa.d), db = cv.matFromArray(fb.n, fb.L, cv.CV_8UC1, fb.d);
  const res = new cv.DMatchVectorVector(), out = [];
  bf.knnMatch(da, db, res, same ? Math.min(8, fb.n) : 2);
  for (let i = 0; i < res.size(); i++) {
    const row = res.get(i), x = fa.kp[i * 4], y = fa.kp[i * 4 + 1];
    let best = null, second = null;
    for (let k = 0; k < row.size(); k++) {
      const m = row.get(k), u = fb.kp[m.trainIdx * 4], v = fb.kp[m.trainIdx * 4 + 1];
      if (same && Math.hypot(u - x, v - y) < 24) continue;
      if (!best) best = { d: m.distance, j: m.trainIdx, u, v };
      else if (Math.hypot(u - best.u, v - best.v) > 6) { second = m.distance; break; }
    }
    row.delete();
    if (!best || best.d > 150) continue;
    if (best.d < 55 || (second !== null && best.d < 0.82 * second) || (second === null && best.d < 90))
      out.push({ x, y, u: best.u, v: best.v, d: best.d,
        s: fb.kp[best.j * 4 + 2] / fa.kp[i * 4 + 2], t: fb.kp[best.j * 4 + 3] - fa.kp[i * 4 + 3] });
  }
  da.delete(); db.delete(); res.delete();
  return out.sort((a, b) => a.d - b.d);
}

/** 두 패널 사이의 이동·회전·확대 변환을 찾는다(RANSAC → 최소제곱). */
function fitTransform(pairs) {
  if (pairs.length < 7) return null;
  let seed = 7; const rnd = () => (seed = (seed * 48271) % 2147483647) / 2147483647; // 매번 같은 결과
  let best = null, score = 0;
  const test = (M, loose) => {
    const s = Math.hypot(M[0], M[3]);
    if (!(s > 0.2 && s < 5)) return;
    let n = 0;
    for (const p of pairs) {
      const dx = M[0] * p.x + M[1] * p.y + M[2] - p.u, dy = M[3] * p.x + M[4] * p.y + M[5] - p.v;
      const tol = loose ? 5 + 0.05 * Math.hypot(p.u - loose.u, p.v - loose.v) : 4;
      if (dx * dx + dy * dy < tol * tol) n++;
    }
    if (loose) n *= 0.8;
    if (n > score) { score = n; best = { M, loose }; }
  };
  for (const p of pairs.slice(0, 250)) {
    const c = p.s * Math.cos(p.t), q = p.s * Math.sin(p.t);
    test([c, -q, p.u - c * p.x + q * p.y, q, c, p.v - q * p.x - c * p.y], p);
  }
  for (let i = 0; i < 600; i++) {
    const k = i < 300 ? Math.min(60, pairs.length) : pairs.length;
    const p = pairs[rnd() * k | 0], q = pairs[rnd() * k | 0];
    const X = q.x - p.x, Y = q.y - p.y, U = q.u - p.u, V = q.v - p.v, L = X * X + Y * Y;
    if (L < 225) continue;
    const c = (X * U + Y * V) / L, s = (X * V - Y * U) / L;
    test([c, -s, p.u - c * p.x + s * p.y, s, c, p.v - s * p.x - c * p.y]);
  }
  if (!best || score < 5) return null;
  let M = best.M, inliers = [];
  for (let it = 0; it < 6; it++) {
    const tol = it === 0 ? 7 : it < 3 ? 5 : 4;
    inliers = pairs.filter(p => {
      const l = it === 0 && best.loose ? 0.05 * Math.hypot(p.u - best.loose.u, p.v - best.loose.v) : 0;
      return Math.hypot(M[0] * p.x + M[1] * p.y + M[2] - p.u, M[3] * p.x + M[4] * p.y + M[5] - p.v) < tol + l;
    });
    if (inliers.length < 5) return null;
    M = (it >= 2 && inliers.length >= 12 && fitAffine(inliers)) || fitSimilarity(inliers);
  }
  const s = Math.sqrt(Math.abs(M[0] * M[4] - M[1] * M[3]));
  if (!(s > 0.2 && s < 5)) return null;
  // 같은 점에 몰린 일치는 한 번만 센다.
  const cells = new Set(inliers.map(p => (p.x / 6 | 0) + ',' + (p.y / 6 | 0)));
  return cells.size >= 6 ? { M, inliers } : null;
}

function fitSimilarity(ps) {
  let mx = 0, my = 0, mu = 0, mv = 0; const n = ps.length;
  for (const p of ps) { mx += p.x; my += p.y; mu += p.u; mv += p.v; }
  mx /= n; my /= n; mu /= n; mv /= n;
  let L = 1e-9, c = 0, s = 0;
  for (const p of ps) { const x = p.x - mx, y = p.y - my, u = p.u - mu, v = p.v - mv; L += x * x + y * y; c += x * u + y * v; s += x * v - y * u; }
  c /= L; s /= L;
  return [c, -s, mu - c * mx + s * my, s, c, mv - s * mx - c * my];
}

function fitAffine(ps) { // 가로세로 비율이 바뀐 경우까지 허용
  let mx = 0, my = 0, mu = 0, mv = 0; const n = ps.length;
  for (const p of ps) { mx += p.x; my += p.y; mu += p.u; mv += p.v; }
  mx /= n; my /= n; mu /= n; mv /= n;
  let xx = 0, xy = 0, yy = 0, xu = 0, yu = 0, xv = 0, yv = 0;
  for (const p of ps) { const x = p.x - mx, y = p.y - my, u = p.u - mu, v = p.v - mv; xx += x * x; xy += x * y; yy += y * y; xu += x * u; yu += y * u; xv += x * v; yv += y * v; }
  const D = xx * yy - xy * xy;
  if (D < 0.02 * xx * yy || D <= 0) return null;
  const a = (xu * yy - yu * xy) / D, b = (yu * xx - xu * xy) / D, d = (xv * yy - yv * xy) / D, e = (yv * xx - xv * xy) / D;
  const s1 = Math.hypot(a, d), s2 = Math.hypot(b, e);
  if (Math.max(s1, s2) > 2.2 * Math.min(s1, s2) || Math.abs(a * b + d * e) > 0.15 * s1 * s2) return null;
  return [a, b, mu - a * mx - b * my, d, e, mv - d * mx - e * my];
}

/* ---------- 3. 픽셀 단위 검증 ---------- */

function box(src, w, h, r) { // 이동 평균
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h), k = 1 / (2 * r + 1);
  const cl = (v, m) => v < 0 ? 0 : v > m ? m : v;
  for (let y = 0; y < h; y++) {
    let s = 0; const o = y * w;
    for (let i = -r; i <= r; i++) s += src[o + cl(i, w - 1)];
    for (let x = 0; x < w; x++) { tmp[o + x] = s * k; s += src[o + cl(x + r + 1, w - 1)] - src[o + cl(x - r, w - 1)]; }
  }
  for (let x = 0; x < w; x++) {
    let s = 0;
    for (let i = -r; i <= r; i++) s += tmp[cl(i, h - 1) * w + x];
    for (let y = 0; y < h; y++) { out[y * w + x] = s * k; s += tmp[cl(y + r + 1, h - 1) * w + x] - tmp[cl(y - r, h - 1) * w + x]; }
  }
  return out;
}

/** B 를 A 위에 겹쳐 놓고 어디까지 실제로 같은지 지역 상관계수로 확인한다. */
function verify(A, B, M, self_, chart) {
  const { w, h } = A, scale = Math.sqrt(Math.abs(M[0] * M[4] - M[1] * M[3]));
  // 해상도가 다른 두 이미지를 같은 선명도로 맞춘다.
  const ra = Math.max(1, Math.round(0.7 / scale)), rb = Math.max(1, Math.round(0.7 * scale));
  const a = box(A.gray, w, h, ra), bs = box(B.gray, B.w, B.h, rb);
  const b = new Float32Array(w * h), inside = new Uint8Array(w * h);
  for (let y = 0, o = 0; y < h; y++) for (let x = 0; x < w; x++, o++) {
    const u = M[0] * x + M[1] * y + M[2], v = M[3] * x + M[4] * y + M[5];
    if (u < 0 || v < 0 || u >= B.w - 1 || v >= B.h - 1) { b[o] = a[o]; continue; }
    const i = u | 0, j = v | 0, fu = u - i, fv = v - j, p = j * B.w + i;
    b[o] = (bs[p] * (1 - fu) + bs[p + 1] * fu) * (1 - fv) + (bs[p + B.w] * (1 - fu) + bs[p + B.w + 1] * fu) * fv;
    inside[o] = B.text?.[p] ? 0 : 1;
  }
  const R = 8, mul = (p, q) => { const o = new Float32Array(p.length); for (let i = 0; i < o.length; i++) o[i] = p[i] * q[i]; return o; };
  const ma = box(a, w, h, R), mb = box(b, w, h, R), aa = box(mul(a, a), w, h, R), bb = box(mul(b, b), w, h, R), ab = box(mul(a, b), w, h, R);

  const C = 8, cw = Math.floor(w / C), ch = Math.floor(h / C);
  const state = new Uint8Array(cw * ch), val = new Float32Array(cw * ch); // 0 판단불가 1 불일치 2 일치
  for (let j = 0; j < ch; j++) for (let i = 0; i < cw; i++) {
    const o = (j * C + 4) * w + i * C + 4;
    if (!inside[o] || !inside[(j * C) * w + i * C] || !inside[(j * C + 7) * w + i * C + 7] || A.text?.[o]) continue;
    const va = Math.max(0, aa[o] - ma[o] ** 2), vb = Math.max(0, bb[o] - mb[o] ** 2);
    if (Math.max(va, vb) < 9) continue; // 무늬가 없는 면
    const r = (ab[o] - ma[o] * mb[o]) / Math.sqrt((va + 0.5) * (vb + 0.5));
    val[j * cw + i] = r; state[j * cw + i] = r > 0.8 ? 2 : 1;
  }
  // 일치하는 칸을 가까운 것끼리 묶어 가장 큰 덩어리를 고른다.
  const seen = new Uint8Array(cw * ch); let best = null;
  for (let s = 0; s < state.length; s++) {
    if (state[s] !== 2 || seen[s]) continue;
    const comp = [s]; seen[s] = 1;
    for (let k = 0; k < comp.length; k++) {
      const x = comp[k] % cw, y = comp[k] / cw | 0;
      for (let j = Math.max(0, y - 3); j <= Math.min(ch - 1, y + 3); j++) for (let i = Math.max(0, x - 3); i <= Math.min(cw - 1, x + 3); i++) {
        const q = j * cw + i; if (state[q] === 2 && !seen[q]) { seen[q] = 1; comp.push(q); }
      }
    }
    if (!best || comp.length > best.length) best = comp;
  }
  if (!best) return null;
  // 가장자리의 우연한 일치가 상자를 넓히지 않게 1% 씩 잘라 낸다.
  const cut = Math.floor(best.length * 0.01);
  const xs = best.map(q => q % cw).sort((p, q) => p - q), ys = best.map(q => q / cw | 0).sort((p, q) => p - q);
  const x0 = xs[cut], x1 = xs[xs.length - 1 - cut], y0 = ys[cut], y1 = ys[ys.length - 1 - cut];
  let hit = 0, valid = 0, sum = 0;
  for (let j = y0; j <= y1; j++) for (let i = x0; i <= x1; i++) {
    const q = j * cw + i; if (state[q]) valid++; if (state[q] === 2) { hit++; sum += val[q]; }
  }
  let area = hit * C * C; const minArea = Math.min(w * h, B.w * B.h / (scale * scale));
  let bx = { x: x0 * C, y: y0 * C, w: (x1 - x0 + 1) * C, h: (y1 - y0 + 1) * C };
  if (area < Math.max(2500, (self_ ? 0.008 : 0.03) * minArea)) {
    // 세포가 드문 형광 사진은 배경이 대부분이라 일치 면적이 작다. 겹친 곳 전체에서 세포들이 함께 맞는지 본다.
    if (self_ || !A.dark || !B.dark) return null;
    const cells = []; let all = 0; hit = 0; sum = 0;
    state.forEach((v, q) => { if (v) all++; if (v === 2) { hit++; sum += val[q]; cells.push(q); } });
    const X = cells.map(q => q % cw), Y = cells.map(q => q / cw | 0), l = Math.min(...X), t = Math.min(...Y);
    bx = { x: l * C, y: t * C, w: (Math.max(...X) - l + 1) * C, h: (Math.max(...Y) - t + 1) * C };
    if (hit < 15 || hit < 0.7 * all || bx.w * bx.h < 0.1 * minArea) return null;
    valid = all; area = hit * C * C;
  }
  if (bx.w < 32 || bx.h < 32) return null;
  if (!A.dark && !chart && isGraphic(A.gray, w, bx.x, bx.y, bx.x + bx.w, bx.y + bx.h)) return null; // 글자·눈금만 같은 경우
  // 큰 모양(밴드, 둥근 세포)만 닮은 것과 구별하려고 미세한 잡음 무늬끼리의 상관도 잰다.
  const la = box(a, w, h, 4), lb = box(b, w, h, 4), lim = v => Math.max(-10, Math.min(10, v));
  let white = 0;
  let n = 0, sp = 0, sq = 0, pp = 0, qq = 0, pq = 0; const gain = Math.sqrt(varRatio(best, aa, ma, bb, mb, w, cw, C));
  for (let y = bx.y; y < Math.min(h, bx.y + bx.h); y++) for (let x = bx.x; x < Math.min(w, bx.x + bx.w); x++) {
    const o = y * w + x; if (!inside[o]) continue;
    if (a[o] >= 240) white++;
    const p = lim(a[o] - la[o]), q = lim((b[o] - lb[o]) * gain); n++; sp += p; sq += q; pp += p * p; qq += q * q; pq += p * q;
  }
  const fine = (pq - sp * sq / n) / Math.sqrt((pp - sp * sp / n) * (qq - sq * sq / n) + 1e-6);
  return { box: bx, agree: hit / valid, ncc: sum / hit, area: area / minArea, fine, white: white / Math.max(1, n), cover: bx.w * bx.h / minArea };
}

function varRatio(cells, aa, ma, bb, mb, w, cw, C) {
  let p = 1, q = 1;
  for (const c of cells) { const o = ((c / cw | 0) * C + 4) * w + (c % cw) * C + 4; p += aa[o] - ma[o] ** 2; q += bb[o] - mb[o] ** 2; }
  return p / q;
}

/* ---------- 4. 특징점이 적은 그림(블롯 등)의 통째 비교 ---------- */

const TH = 64;
function thumbnail(g, w, h) {
  const src = cv.matFromArray(h, w, cv.CV_8UC1, g), d = new cv.Mat();
  cv.resize(src, d, new cv.Size(TH, TH), 0, 0, cv.INTER_AREA);
  const t = Float32Array.from(d.data); src.delete(); d.delete();
  return t;
}
function corr(a, b, idx) {
  let sa = 0, sb = 0, aa = 0, bb = 0, ab = 0; const n = a.length;
  for (let i = 0; i < n; i++) { const p = a[i], q = b[idx ? idx[i] : i]; sa += p; sb += q; aa += p * p; bb += q * q; ab += p * q; }
  const va = aa - sa * sa / n, vb = bb - sb * sb / n;
  return va > 1 && vb > 1 ? (ab - sa * sb / n) / Math.sqrt(va * vb) : 0;
}
// 8가지 방향(회전 4 x 반전 2): (x,y)∈[0,1]² → B 의 비율 좌표
const DIRS = [[1, 0, 0, 1], [0, -1, 1, 0], [-1, 0, 0, -1], [0, 1, -1, 0], [-1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 0, -1], [0, -1, -1, 0]];
const DIR_IDX = DIRS.map(([a, b, c, d]) => {
  const m = new Uint16Array(TH * TH), k = TH - 1;
  for (let y = 0; y < TH; y++) for (let x = 0; x < TH; x++)
    m[y * TH + x] = (c * x + d * y + (c + d < 0 ? k : 0)) * TH + (a * x + b * y + (a + b < 0 ? k : 0));
  return m;
});

function compareWhole(A, B) {
  let best = null;
  DIRS.forEach((D, i) => {
    const swap = D[0] === 0, ratio = (A.w / A.h) / (swap ? B.h / B.w : B.w / B.h);
    if (ratio < 0.8 || ratio > 1.25) return;
    const r = corr(A.thumb, B.thumb, DIR_IDX[i]);
    if (r > 0.93 && (!best || r > best.r)) best = { r, D };
  });
  if (!best) return null;
  const [a, b, c, d] = best.D, U = B.w - 1, V = B.h - 1;
  let M = [a * U / (A.w - 1), b * U / (A.h - 1), a + b < 0 ? U : 0, c * V / (A.w - 1), d * V / (A.h - 1), c + d < 0 ? V : 0];
  // 밴드 모양만 비슷한 것과 구별하려고 미세한 잡음 무늬가 같은지 본다.
  const { w, h } = A, hp = P => { const s = box(P.gray, P.w, P.h, 1), l = box(P.gray, P.w, P.h, 6); return s.map((v, i) => v - l[i]); };
  const ha = hp(A), hb = hp(B); let top = { r: -1 };
  for (let dy = -6; dy <= 6; dy += 1) for (let dx = -6; dx <= 6; dx += 1) {
    let n = 0, sa = 0, sb = 0, aa = 0, bb = 0, ab = 0;
    for (let y = 8; y < h - 8; y += 3) for (let x = 8; x < w - 8; x += 3) {
      const u = Math.round(M[0] * x + M[1] * y + M[2] + dx), v = Math.round(M[3] * x + M[4] * y + M[5] + dy);
      if (u < 0 || v < 0 || u >= B.w || v >= B.h) continue;
      const p = Math.max(-12, Math.min(12, ha[y * w + x])), q = Math.max(-12, Math.min(12, hb[v * B.w + u]));
      n++; sa += p; sb += q; aa += p * p; bb += q * q; ab += p * q;
    }
    const r = (ab - sa * sb / n) / Math.sqrt((aa - sa * sa / n) * (bb - sb * sb / n) + 1e-6);
    if (r > top.r) top = { r, dx, dy };
  }
  if (top.r < 0.6 && best.r < 0.985) return null;
  M = [M[0], M[1], M[2] + top.dx, M[3], M[4], M[5] + top.dy];
  const v = verify(A, B, M, false);
  return v && v.agree >= 0.7 && v.fine >= (top.r < 0.6 ? 0.15 : 0.3) ? { M, v, mirrored: M[0] * M[4] - M[1] * M[3] < 0 } : null;
}

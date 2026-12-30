// 파일에서 이미지를 꺼내는 모듈. 모든 처리는 브라우저 메모리 안에서만 이뤄진다.
// yield: { type:'image', canvas(비교용), shown(표시용, 없으면 canvas), page, index, unit } | { type:'skipped', where, reason } | { type:'progress', done, total }

const MAX_SIDE = 2600;   // 이보다 큰 이미지는 줄여서 검사
const MIN_SIDE = 40;     // 아이콘 크기 이하는 무시
const PDF_SCALE = 4;     // 72dpi x 4 = 288dpi 로 렌더링

const base = new URL('../', import.meta.url).href;

export async function* extractImages(file) {
  const head = new Uint8Array(await file.slice(0, 1024).arrayBuffer());
  const ascii = String.fromCharCode(...head);
  if (ascii.includes('%PDF-')) yield* fromPdf(file);
  else if (head[0] === 0x50 && head[1] === 0x4b) yield* fromPptx(file);
  else if (head[0] === 0xd0 && head[1] === 0xcf)
    throw new Error('구버전 .ppt 이거나 암호가 걸린 파일입니다. PowerPoint에서 암호 없는 .pptx 또는 PDF로 다시 저장해 주세요.');
  else throw new Error('PDF 또는 PPTX 파일이 아닙니다.');
}

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(w)); c.height = Math.max(1, Math.round(h));
  return c;
}

/** src 의 (x,y,w,h) 영역을 흰 배경 위에 옮긴다. */
function crop(src, x, y, w, h) {
  const k = Math.min(1, MAX_SIDE / Math.max(w, h));
  const c = makeCanvas(w * k, h * k);
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, c.width, c.height);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, x, y, w, h, 0, 0, c.width, c.height);
  return c;
}

/* ---------------- PDF ---------------- */

let pdfjs;
async function loadPdfjs() {
  if (pdfjs) return pdfjs;
  pdfjs = await import(base + 'vendor/pdfjs/pdf.min.mjs');
  return pdfjs;
}

async function* fromPdf(file) {
  const lib = await loadPdfjs();
  // blob 워커는 이 페이지의 CSP(외부 전송 차단)를 그대로 물려받는다.
  const src = URL.createObjectURL(new Blob(
    [`import ${JSON.stringify(base + 'vendor/pdfjs/pdf.worker.min.mjs')};`], { type: 'text/javascript' }));
  const port = new Worker(src, { type: 'module' });
  const worker = lib.PDFWorker.create ? lib.PDFWorker.create({ port }) : new lib.PDFWorker({ port });
  const task = lib.getDocument({
    data: new Uint8Array(await file.arrayBuffer()), worker,
    cMapUrl: base + 'vendor/pdfjs/cmaps/', cMapPacked: true,
    standardFontDataUrl: base + 'vendor/pdfjs/standard_fonts/',
    wasmUrl: base + 'vendor/pdfjs/wasm/', iccUrl: base + 'vendor/pdfjs/iccs/',
  });
  try {
    let doc;
    const crashed = new Promise((_, no) => port.addEventListener('error', e => no(new Error(e.message || 'PDF 구성 요소를 불러오지 못했습니다.'))));
    try { doc = await Promise.race([task.promise, crashed]); }
    catch (e) {
      if (e?.name === 'PasswordException') throw new Error('암호가 걸린 PDF입니다. 암호를 해제한 뒤 다시 올려 주세요.');
      throw new Error('PDF를 열 수 없습니다. 파일이 손상되었을 수 있습니다. (' + (e?.message ?? e) + ')');
    }
    const O = lib.OPS;
    const imageOps = new Set([O.paintImageXObject, O.paintInlineImageXObject, O.paintInlineImageXObjectGroup,
      O.paintImageXObjectRepeat, O.paintImageMaskXObject, O.paintImageMaskXObjectGroup, O.paintImageMaskXObjectRepeat]
      .filter(v => v !== undefined));

    const small = new Map(); // 머리글 로고처럼 매 쪽 같은 자리에 반복되는 작은 이미지
    for (let n = 1; n <= doc.numPages; n++) {
      const page = await doc.getPage(n);
      try {
        const ops = await page.getOperatorList({ intent: 'print', annotationMode: 0 });
        const drawn = ops.fnArray.filter(f => f === O.constructPath).length > 30; // 선으로 그린 그래프가 있을 만한 쪽
        if (!drawn && !ops.fnArray.some(f => imageOps.has(f))) continue;

        const v1 = page.getViewport({ scale: 1 });
        const scale = Math.min(PDF_SCALE, Math.sqrt(24e6 / (v1.width * v1.height)));
        const viewport = page.getViewport({ scale });
        const canvas = makeCanvas(viewport.width, viewport.height);
        // intent 'print' 는 탭이 가려져 있어도 렌더링이 멈추지 않는다.
        const render = page.render({ canvas, viewport, intent: 'print', annotationMode: 0, recordImages: true });
        await render.promise;
        const coords = page.imageCoordinates ?? render.imageCoordinates;
        // 비교에는 그림 위에 얹힌 글자와 선을 뺀 화면을 쓴다. 화면에는 원래 모습(canvas)을 보여 준다.
        const bare = makeCanvas(canvas.width, canvas.height);
        const isText = new Set([O.showText, O.showSpacedText, O.nextLineShowText, O.nextLineSetSpacingShowText].filter(v => v !== undefined));
        const isStroke = new Set([O.stroke, O.closeStroke]);
        const keep = (i, list) => {
          const fn = (list ?? ops).fnArray[i];
          if (isText.has(fn)) return false;
          if (fn !== O.constructPath) return true;
          const prev = (list ?? ops).fnArray[i - 1];
          return prev === O.clip || prev === O.eoClip || !isStroke.has((list ?? ops).argsArray[i]?.[0]);
        };
        await page.render({ canvas: bare, viewport, intent: 'print', annotationMode: 0, operationsFilter: keep }).promise;
        const boxes = mergeBoxes(toBoxes(coords, canvas.width, canvas.height));
        let i = 0;
        for (const b of boxes) {
          if (b.w < MIN_SIDE || b.h < MIN_SIDE) continue;
          i++;
          if (b.w * b.h < 0.03 * canvas.width * canvas.height) {
            const key = [b.x, b.y, b.w, b.h].map(v => Math.round(v / 8)).join();
            const seen = (small.get(key) ?? 0) + 1;
            small.set(key, seen);
            if (seen > 2) {
              yield { type: 'skipped', where: `${n}쪽`, reason: '여러 쪽의 같은 자리에 반복되는 작은 이미지(로고 등)' };
              continue;
            }
          }
          yield { type: 'image', canvas: crop(bare, b.x, b.y, b.w, b.h), shown: crop(canvas, b.x, b.y, b.w, b.h), page: n, index: i, unit: '쪽' };
        }
        if (drawn) {
          // 선으로 그린 그래프: 글자와 사진을 뺀 화면에서 그래프만 골라낸다.
          const lines = makeCanvas(canvas.width, canvas.height);
          await page.render({ canvas: lines, viewport, intent: 'print', annotationMode: 0,
            operationsFilter: (k, list) => { const fn = (list ?? ops).fnArray[k]; return !isText.has(fn) && !imageOps.has(fn); } }).promise;
          const g = lines.getContext('2d'); g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = '#fff';
          for (const b of boxes) g.fillRect(b.x - 2, b.y - 2, b.w + 4, b.h + 4);
          const all = [0, 0, canvas.width, canvas.height];
          yield { type: 'image', chartsOnly: true, canvas: crop(lines, ...all), shown: crop(canvas, ...all), page: n, index: i + 1, unit: '쪽' };
          lines.width = lines.height = 0;
        }
        canvas.width = canvas.height = bare.width = bare.height = 0;
      } catch (e) {
        yield { type: 'skipped', where: `${n}쪽`, reason: '이 쪽을 읽지 못했습니다: ' + (e?.message ?? e), problem: true };
      } finally {
        page.cleanup();
        yield { type: 'progress', done: n, total: doc.numPages };
      }
    }
  } finally {
    await task.destroy().catch(() => {});
    port.terminate(); URL.revokeObjectURL(src);
  }
}

function toBoxes(c, W, H) {
  const out = [];
  if (!c) return out;
  for (let i = 0; i + 5 < c.length; i += 6) {
    // 세 꼭짓점(0..1 비율) → 네 번째는 평행사변형으로 계산
    const xs = [c[i], c[i + 2], c[i + 4], c[i + 2] + c[i + 4] - c[i]];
    const ys = [c[i + 1], c[i + 3], c[i + 5], c[i + 3] + c[i + 5] - c[i + 1]];
    const x0 = Math.max(0, Math.min(...xs) * W), x1 = Math.min(W, Math.max(...xs) * W);
    const y0 = Math.max(0, Math.min(...ys) * H), y1 = Math.min(H, Math.max(...ys) * H);
    if (x1 - x0 >= 1 && y1 - y0 >= 1) out.push({ x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
  }
  return out;
}

/** 조각난 이미지(띠 모양으로 저장된 그림)를 합치고, 큰 이미지 안에 든 작은 이미지는 뺀다. */
function mergeBoxes(boxes) {
  const T = 4;
  const near = (a, b) => Math.abs(a - b) <= T;
  let changed = true;
  while (changed) {
    changed = false;
    outer: for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i], b = boxes[j];
      const vert = near(a.x, b.x) && near(a.w, b.w) && (near(a.y + a.h, b.y) || near(b.y + b.h, a.y));
      const horz = near(a.y, b.y) && near(a.h, b.h) && (near(a.x + a.w, b.x) || near(b.x + b.w, a.x));
      const ix = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
      const iy = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
      const inside = ix > 0 && iy > 0 && ix * iy >= 0.9 * Math.min(a.w * a.h, b.w * b.h);
      if (vert || horz || inside) {
        const x = Math.min(a.x, b.x), y = Math.min(a.y, b.y);
        boxes[i] = { x, y, w: Math.max(a.x + a.w, b.x + b.w) - x, h: Math.max(a.y + a.h, b.y + b.h) - y };
        boxes.splice(j, 1); changed = true; break outer;
      }
    }
  }
  return boxes.sort((a, b) => a.y - b.y || a.x - b.x);
}

/* ---------------- PPTX ---------------- */

/** 외부 라이브러리 없이 ZIP 을 읽는다. */
class Zip {
  static async open(file) {
    const z = new Zip(); z.file = file; z.entries = new Map();
    const tailLen = Math.min(file.size, 65557);
    const tail = new DataView(await file.slice(file.size - tailLen).arrayBuffer());
    let e = tailLen - 22;
    while (e >= 0 && tail.getUint32(e, true) !== 0x06054b50) e--;
    if (e < 0) throw new Error('파일이 손상되어 열 수 없습니다.');
    const size = tail.getUint32(e + 12, true), off = tail.getUint32(e + 16, true);
    if (off === 0xffffffff) throw new Error('4GB가 넘는 파일은 지원하지 않습니다.');
    const cd = new DataView(await file.slice(off, off + size).arrayBuffer());
    const dec = new TextDecoder();
    for (let p = 0; p + 46 <= cd.byteLength && cd.getUint32(p, true) === 0x02014b50;) {
      const nl = cd.getUint16(p + 28, true), xl = cd.getUint16(p + 30, true), cl = cd.getUint16(p + 32, true);
      const name = dec.decode(new Uint8Array(cd.buffer, p + 46, nl));
      z.entries.set(name.replace(/^\//, ''), {
        method: cd.getUint16(p + 10, true), csize: cd.getUint32(p + 20, true), off: cd.getUint32(p + 42, true),
      });
      p += 46 + nl + xl + cl;
    }
    return z;
  }
  has(n) { return this.entries.has(n); }
  async blob(name) {
    const e = this.entries.get(name);
    if (!e) throw new Error('파일 안에서 찾을 수 없음: ' + name);
    const h = new DataView(await this.file.slice(e.off, e.off + 30).arrayBuffer());
    const start = e.off + 30 + h.getUint16(26, true) + h.getUint16(28, true);
    const raw = this.file.slice(start, start + e.csize);
    if (e.method === 0) return raw;
    if (e.method !== 8) throw new Error('지원하지 않는 압축 방식');
    return new Response(raw.stream().pipeThrough(new DecompressionStream('deflate-raw'))).blob();
  }
  async xml(name) {
    return new DOMParser().parseFromString(await (await this.blob(name)).text(), 'application/xml');
  }
}

const byName = (node, name) => [...node.getElementsByTagNameNS('*', name)];
const REL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships';
const REL_STRICT = 'http://purl.oclc.org/ooxml/officeDocument/relationships';
const relAttr = (el, n) => el.getAttributeNS(REL, n) || el.getAttributeNS(REL_STRICT, n);

async function rels(zip, part) {
  const dir = part.slice(0, part.lastIndexOf('/') + 1), name = part.slice(dir.length);
  const path = `${dir}_rels/${name}.rels`, map = new Map();
  if (!zip.has(path)) return map;
  for (const r of byName(await zip.xml(path), 'Relationship')) {
    const external = r.getAttribute('TargetMode') === 'External';
    const target = r.getAttribute('Target') ?? '';
    map.set(r.getAttribute('Id'), {
      external, path: external ? target : decodeURIComponent(new URL(target, 'http://x/' + dir).pathname.slice(1)),
    });
  }
  return map;
}

async function* fromPptx(file) {
  const zip = await Zip.open(file);
  const main = 'ppt/presentation.xml';
  if (!zip.has(main)) throw new Error('PPTX 파일이 아닙니다. (Word·Excel 파일은 PDF로 저장해서 올려 주세요.)');
  const pres = await zip.xml(main), presRels = await rels(zip, main);
  const slides = byName(pres, 'sldId').map(s => presRels.get(relAttr(s, 'id'))?.path).filter(Boolean);

  for (let n = 1; n <= slides.length; n++) {
    const where = `슬라이드 ${n}`;
    try {
      const xml = await zip.xml(slides[n - 1]), map = await rels(zip, slides[n - 1]);
      let i = 0;
      for (const blip of byName(xml, 'blip')) {
        if (hiddenByFallback(blip)) continue;
        const id = relAttr(blip, 'embed');
        const rel = map.get(id || relAttr(blip, 'link'));
        if (!rel) continue;
        i++;
        const label = `${where} · 이미지 ${i}`;
        if (rel.external) {
          yield { type: 'skipped', where: label, reason: '파일에 포함되지 않은 외부 연결 이미지', problem: true };
          continue;
        }
        try {
          const src = await decode(zip, rel.path);
          const W = src.width, H = src.height;
          // 슬라이드에서 실제로 보이는(자르기 적용된) 영역만 검사
          const r = [...blip.parentNode.children].find(e => e.localName === 'srcRect');
          const f = k => Math.max(0, Number(r?.getAttribute(k) ?? 0) / 100000);
          const x = f('l') * W, y = f('t') * H, w = W * (1 - f('l') - f('r')), h = H * (1 - f('t') - f('b'));
          if (w >= MIN_SIDE && h >= MIN_SIDE)
            yield { type: 'image', canvas: crop(src, x, y, w, h), page: n, index: i, unit: '슬라이드' };
          src.close?.();
        } catch (e) {
          yield { type: 'skipped', where: label, reason: e?.message ?? String(e), problem: true };
        }
      }
    } catch (e) {
      yield { type: 'skipped', where, reason: '이 슬라이드를 읽지 못했습니다: ' + (e?.message ?? e), problem: true };
    }
    yield { type: 'progress', done: n, total: slides.length };
  }
}

/** 같은 개체의 구버전용 대체 그림이 중복으로 잡히지 않게 한다. */
function hiddenByFallback(el) {
  for (let p = el.parentNode; p; p = p.parentNode)
    if (p.localName === 'Fallback')
      return [...p.parentNode.children].some(c => c.localName === 'Choice' && byName(c, 'blip').length);
  return false;
}

async function decode(zip, path) {
  const ext = path.split('.').pop().toLowerCase();
  const blob = await zip.blob(path);
  if (['emf', 'wmf', 'wdp', 'pict', 'pct'].includes(ext))
    throw new Error(`${ext.toUpperCase()} 형식은 브라우저에서 읽을 수 없습니다. PDF로 저장해서 올리면 검사됩니다.`);
  if (ext === 'tif' || ext === 'tiff') return decodeTiff(await blob.arrayBuffer());
  if (ext === 'svg') {
    const url = URL.createObjectURL(new Blob([blob], { type: 'image/svg+xml' }));
    try {
      const img = new Image(); img.src = url; await img.decode();
      const k = 1600 / Math.max(img.naturalWidth || 800, img.naturalHeight || 600);
      const c = makeCanvas((img.naturalWidth || 800) * k, (img.naturalHeight || 600) * k);
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      return c;
    } finally { URL.revokeObjectURL(url); }
  }
  try { return await createImageBitmap(blob); }
  catch { throw new Error(`이미지(${ext.toUpperCase()})를 해독하지 못했습니다.`); }
}

const loadScript = src => new Promise((ok, no) => {
  const s = document.createElement('script');
  s.src = src; s.onload = ok; s.onerror = () => no(new Error('구성 요소를 불러오지 못했습니다: ' + src));
  document.head.append(s);
});

async function decodeTiff(buf) {
  if (!window.UTIF) {
    await loadScript(base + 'vendor/utif/pako_inflate.min.js');
    await loadScript(base + 'vendor/utif/UTIF.js');
  }
  try {
    // 여러 장이 든 TIFF 는 가장 큰 장을 쓴다(나머지는 보통 미리보기).
    const ifds = UTIF.decode(buf).filter(d => d.t256 && d.t257);
    const ifd = ifds.sort((a, b) => b.t256[0] * b.t257[0] - a.t256[0] * a.t257[0])[0];
    UTIF.decodeImage(buf, ifd);
    const rgba = UTIF.toRGBA8(ifd);
    const c = makeCanvas(ifd.width, ifd.height);
    c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(rgba.buffer, rgba.byteOffset, ifd.width * ifd.height * 4), ifd.width, ifd.height), 0, 0);
    return c;
  } catch { throw new Error('TIFF 이미지를 해독하지 못했습니다. PNG로 바꾸거나 PDF로 저장해 주세요.'); }
}

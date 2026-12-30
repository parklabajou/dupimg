// 워커 여러 개로 일을 나누는 관리자.
const base = new URL('../', import.meta.url).href;

export class Detector {
  constructor() {
    // blob 워커로 만들어 페이지의 CSP(외부 전송 차단)가 워커에도 적용되게 한다.
    const code = `const OPENCV_URL=${JSON.stringify(base + 'vendor/opencv/opencv.js')};importScripts(${JSON.stringify(base + 'js/engine.js')});`;
    this.url = URL.createObjectURL(new Blob([code], { type: 'text/javascript' }));
    const n = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
    this.seq = 0; this.jobs = new Map();
    this.workers = Array.from({ length: n }, () => {
      const w = new Worker(this.url);
      w.load = 0;
      w.onmessage = ({ data }) => {
        const j = this.jobs.get(data.id); this.jobs.delete(data.id); w.load--;
        data.error ? j?.no(new Error(data.error)) : j?.ok(data.result);
      };
      w.onerror = e => { for (const [id, j] of this.jobs) if (j.w === w) { this.jobs.delete(id); j.no(new Error('분석 엔진 오류: ' + (e.message || '불러오기 실패'))); } };
      return w;
    });
  }
  call(w, msg, transfer = []) {
    return new Promise((ok, no) => {
      const id = ++this.seq; this.jobs.set(id, { ok, no, w }); w.load++;
      w.postMessage({ ...msg, id }, transfer);
    });
  }
  prep(imageId, imageData, chartsOnly) {
    const w = this.workers.reduce((a, b) => b.load < a.load ? b : a);
    return this.call(w, { op: 'prep', imageId, rgba: imageData.data.buffer, w: imageData.width, h: imageData.height, chartsOnly }, [imageData.data.buffer]);
  }
  async compare(panels, onProgress) {
    await Promise.all(this.workers.map(w => this.call(w, { op: 'load', panels })));
    const pairs = [];
    for (let i = 0; i < panels.length; i++) for (let j = i; j < panels.length; j++) pairs.push([panels[i].id, panels[j].id]);
    const quick = panels.length > 150; // 패널이 많으면 예비 비교로 거른다
    const total = pairs.length, findings = []; let done = 0;
    await Promise.all(this.workers.map(async w => {
      while (pairs.length) {
        const batch = pairs.splice(0, 12);
        findings.push(...await this.call(w, { op: 'pairs', pairs: batch, quick }));
        done += batch.length; onProgress(done, total);
      }
    }));
    return findings;
  }
  destroy() {
    this.workers.forEach(w => w.terminate()); URL.revokeObjectURL(this.url);
    for (const j of this.jobs.values()) j.no(new Error('취소됨'));
    this.jobs.clear();
  }
}

/**
 * 정상일 가능성이 높은 겹침인지: 같은 쪽 안에서 같은 시야를 찍은 것(채널·merge·시간 경과)이거나 확대 삽입 그림.
 * 회전·반전됐거나 다른 쪽에 있으면 해당하지 않는다.
 */
export function sameField(f, A, B) {
  if (f.chart || f.negative || f.mirrored || Math.abs(f.angle) > 1.5) return null;
  if (A === B) { // 한 패널 안에 나란히 놓인 채널들
    const xs = f.quadB.map(p => p[0]), ys = f.quadB.map(p => p[1]);
    const dx = Math.abs(Math.min(...xs) - f.boxA.x) / f.boxA.w, dy = Math.abs(Math.min(...ys) - f.boxA.y) / f.boxA.h;
    return f.colorDiff > 0.08 && Math.min(dx, dy) < 0.05 && Math.abs(f.scale - 1) < 0.03 ? 'channel' : null;
  }
  const [a, b, c, d, e, g] = f.M, r = A.rect, q = B.rect;
  // A 의 네 모서리를 B 로 옮겼을 때 B 의 모서리와 얼마나 어긋나는지
  const off = [[r.x, r.y, q.x, q.y], [r.x + r.w, r.y + r.h, q.x + q.w, q.y + q.h]]
    .map(([x, y, u, v]) => Math.max(Math.abs(a * x + b * y + c - u) / q.w, Math.abs(d * x + e * y + g - v) / q.h));
  if (A.mono && B.mono && !A.dark && !B.dark) return null; // 블롯은 자리가 같다고 정상으로 보지 않는다
  const shifted = !f.strong || f.agree < 0.97; // 시간 경과처럼 조금 달라졌다
  if (!f.strong && Math.max(...off) < 0.2 && Math.abs(f.scale - 1) < 0.08) return 'channel';
  if (f.strong && A.colors > 2 && B.colors > 2) return null; // 둘 다 여러 색이 합쳐진 사진이면 채널과 merge 의 관계가 아니다
  if (Math.max(...off) < (f.cover > 0.9 ? 0.15 : 0.05)) return f.colorDiff > 0.012 || shifted ? 'channel' : null; // 색이 다르거나(채널) 조금씩 달라진(시간 경과) 같은 자리
  const share = (box, p) => box.w * box.h / (p.w * p.h), xs = f.quadB.map(p => p[0]), ys = f.quadB.map(p => p[1]);
  const sa = share(f.boxA, r), sb = share({ w: Math.max(...xs) - Math.min(...xs), h: Math.max(...ys) - Math.min(...ys) }, q);
  return Math.max(sa, sb) > 0.6 && Math.min(sa, sb) < 0.5 && Math.max(f.scale, 1 / f.scale) > 1.15 ? 'zoom' : null;
}

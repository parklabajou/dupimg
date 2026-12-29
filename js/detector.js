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
  prep(imageId, imageData) {
    const w = this.workers.reduce((a, b) => b.load < a.load ? b : a);
    return this.call(w, { op: 'prep', imageId, rgba: imageData.data.buffer, w: imageData.width, h: imageData.height }, [imageData.data.buffer]);
  }
  async compare(panels, onProgress) {
    await Promise.all(this.workers.map(w => this.call(w, { op: 'load', panels })));
    const pairs = [];
    for (let i = 0; i < panels.length; i++) for (let j = i; j < panels.length; j++) pairs.push([panels[i].id, panels[j].id]);
    const total = pairs.length, findings = []; let done = 0;
    await Promise.all(this.workers.map(async w => {
      while (pairs.length) {
        const batch = pairs.splice(0, 12);
        findings.push(...await this.call(w, { op: 'pairs', pairs: batch }));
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

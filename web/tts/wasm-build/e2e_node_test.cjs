// End-to-end Node test of the glue (espeak.js) + Dart frontend (frontend.js).
// Shims: window/self, fetch (disk-backed), document/script loading (indirect
// eval in global scope, like a browser classic <script>), XMLHttpRequest
// (disk-backed, for dart:html HttpRequest).
const fs = require('node:fs');
const path = require('node:path');
const WT = '/home/hatch/workspace/goals/aspirant-league-generative-ai-intern-assessment/files/aspirant-genai-assessment/web/tts';
process.chdir(WT); // so the emcc script finds espeak_wasm.wasm by relative path

globalThis.window = globalThis;
globalThis.require = require; // emcc Node branch uses require('fs')
globalThis.__dirname = WT;
globalThis.__filename = WT + '/espeak_wasm.js';
globalThis.self = globalThis;
globalThis.fetch = async (url) => {
  const p = path.join(WT, url.replace(/^\/tts\//, ''));
  try {
    const buf = fs.readFileSync(p);
    return { ok: true, status: 200, arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) };
  } catch (e) { return { ok: false, status: 404, arrayBuffer: async () => new ArrayBuffer(0) }; }
};
// Node has Event but no ProgressEvent; dart:html HttpRequest listens for ProgressEvent.
class ProgressEvent extends Event {
  constructor(type, init = {}) { super(type); this.lengthComputable = !!init.lengthComputable; this.loaded = init.loaded || 0; this.total = init.total || 0; }
}
globalThis.ProgressEvent = ProgressEvent;
class XHR {
  constructor() { this._l = {}; this.readyState = 0; this.status = 0; this.response = null; this.responseText = ''; this.responseType = ''; }
  open(m, url) { this._url = url; this.readyState = 1; }
  addEventListener(t, fn) { (this._l[t] = this._l[t] || []).push(fn); }
  removeEventListener(t, fn) { this._l[t] = (this._l[t] || []).filter((f) => f !== fn); }
  setRequestHeader() {}
  getResponseHeader() { return null; }
  getAllResponseHeaders() { return ''; }
  _fire(t) { const ev = new ProgressEvent(t); Object.defineProperty(ev, 'target', { value: this }); for (const fn of (this._l[t] || [])) fn.call(this, ev); const h = this['on' + t]; if (typeof h === 'function') h.call(this, ev); }
  send() {
    setTimeout(() => {
      try {
        const buf = fs.readFileSync(path.join(WT, this._url.replace(/^\/tts\//, '')));
        this.status = 200; this.readyState = 4;
        if (this.responseType === 'arraybuffer') this.response = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
        else { this.responseText = buf.toString('utf8'); this.response = this.responseText; }
        this._fire('readystatechange'); this._fire('load'); this._fire('loadend');
      } catch (e) { console.error('XHR 404 for url:', JSON.stringify(this._url), '-', e.message); this.status = 404; this.readyState = 4; this._fire('readystatechange'); this._fire('error'); this._fire('loadend'); }
    }, 0);
  }
}
globalThis.XMLHttpRequest = XHR;
globalThis.document = {
  currentScript: null,
  scripts: [],
  head: { appendChild(el) {
    // classic-script semantics: indirect eval in global scope
    const src = fs.readFileSync(path.join(WT, el.src.replace(/^\/tts\//, '')), 'utf8');
    (0, eval)(src);
    if (typeof el.onload === 'function') el.onload();
  } },
  createElement(tag) { return { tagName: tag.toUpperCase(), src: '', onload: null, onerror: null }; },
};
const evalFile = (p) => (0, eval)(fs.readFileSync(p, 'utf8'));
(async () => {
  evalFile(path.join(WT, 'gunzip.js'));
  evalFile(path.join(WT, 'espeak.js'));
  require(path.join(WT, 'frontend.js'));
  console.log('TinyVocaFrontend present:', typeof globalThis.TinyVocaFrontend === 'object');
  console.log('supported():', globalThis.TinyVocaFrontend.supported());
  await globalThis.__tinyVocaEspeak.verifyArzVoice();
  console.log('verifyArzVoice: RESOLVED');
  const ipa = await globalThis.__tinyVocaEspeak.phonemizeWords(['أهلا', 'بيك', '']);
  console.log('phonemizeWords:', JSON.stringify(ipa));
  const ipaOk = ipa[0] === 'ʔˈahlan' && ipa[1] === 'bˈiːk' && ipa[2] === '';
  console.log(ipaOk ? 'GLUE IPA: PASS' : 'GLUE IPA: FAIL');
  const res = await globalThis.TinyVocaFrontend.textToTokenIds('أهلا بيك', 'arzcs_female');
  console.log('textToTokenIds ids:', JSON.stringify(res.ids));
  console.log('stress:', JSON.stringify(res.stress));
  console.log('symbols:', JSON.stringify(res.symbols));
  console.log('voiceIndex:', res.voiceIndex, 'unknown:', JSON.stringify(res.unknown));
  const sane = res.ids[0] === 1 && res.ids[res.ids.length - 1] === 2 &&
    res.ids.length === res.stress.length && res.ids.length === res.symbols.length &&
    res.ids.every((i) => i >= 0 && i <= 83) && res.voiceIndex === 1 && res.unknown.length === 0;
  console.log(sane ? 'FRONTEND IDS: SANE (bos=1, eos=2, parallel arrays, ids in 0..83, female=1, no unknowns)' : 'FRONTEND IDS: FAILED SANITY');
  const res2 = await globalThis.TinyVocaFrontend.textToTokenIds('أهلا بيك يا team', 'arzcs_male');
  console.log('code-switched ids:', JSON.stringify(res2.ids), 'voiceIndex:', res2.voiceIndex, 'unknown:', JSON.stringify(res2.unknown));
  const sane2 = res2.ids[0] === 1 && res2.ids[res2.ids.length - 1] === 2 && res2.voiceIndex === 0;
  console.log(sane2 ? 'CODE-SWITCH: SANE' : 'CODE-SWITCH: FAILED SANITY');
  if (!ipaOk || !sane || !sane2) process.exit(1);
  console.log('GLUE + FRONTEND E2E: ALL PASS');
})().catch((e) => { console.error('E2E ERROR:', e); process.exit(2); });

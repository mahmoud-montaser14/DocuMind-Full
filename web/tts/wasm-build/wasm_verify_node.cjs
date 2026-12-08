const fs = require('node:fs');
const path = require('node:path');
const DATA = '/home/hatch/workspace/goals/aspirant-league-generative-ai-intern-assessment/files/aspirant-genai-assessment/web/tts/assets/espeak';
const FILES = ['arz_dict', 'intonations', 'phondata', 'phonindex', 'phontab'];
const M = require('/tmp/wasm-espeak/build/espeak_wasm.js');
console.log('module loaded; calledRun =', M.calledRun, '; has ccall =', typeof M.ccall);
M.onAbort = (what) => { console.error('ABORT:', what); process.exit(3); };
M.onRuntimeInitialized = () => {
  try {
    M.FS.mkdir('/espeak-ng-data');
    M.FS.mkdir('/espeak-ng-data/lang');
    M.FS.mkdir('/espeak-ng-data/lang/sem');
    for (const f of FILES) M.FS.writeFile('/espeak-ng-data/' + f, fs.readFileSync(path.join(DATA, f)));
    M.FS.writeFile('/espeak-ng-data/lang/sem/arz', fs.readFileSync(path.join(DATA, 'lang/sem/arz')));
    console.log('MEMFS data staged');
    console.log('version:', M.ccall('tv_espeak_version', 'string', [], []));
    const rc = M.ccall('tv_espeak_init', 'number', ['string'], ['/espeak-ng-data']);
    console.log('init rc:', rc);
    if (rc !== 0) { console.log('last_error:', M.ccall('tv_espeak_last_error', 'string', [], [])); process.exit(1); }
    console.log('is_initialized:', M.ccall('tv_espeak_is_initialized', 'number', [], []));
    const cases = [['أهلا', 'ʔˈahlan'], ['بيك', 'bˈiːk']];
    let ok = true;
    for (const [word, expected] of cases) {
      const ptr = M.ccall('tv_espeak_phonemize', 'number', ['string'], [word]);
      const got = ptr ? M.UTF8ToString(ptr) : null;
      if (ptr) M.ccall('tv_espeak_free', null, ['number'], [ptr]);
      const pass = got === expected;
      if (!pass) ok = false;
      console.log(JSON.stringify(word), '->', JSON.stringify(got), '| expected', JSON.stringify(expected), pass ? 'PASS' : 'FAIL');
    }
    const ptr2 = M.ccall('tv_espeak_phonemize', 'number', ['string'], ['أهلا بيك']);
    const got2 = ptr2 ? M.UTF8ToString(ptr2) : null;
    if (ptr2) M.ccall('tv_espeak_free', null, ['number'], [ptr2]);
    console.log('sentence أهلا بيك ->', JSON.stringify(got2));
    console.log(ok ? 'WASM VERIFY: ALL PASS' : 'WASM VERIFY: FAILURES');
    process.exit(ok ? 0 : 1);
  } catch (e) { console.error('VERIFY ERROR:', e); process.exit(2); }
};
setTimeout(() => { console.log('TIMEOUT after 30s; calledRun =', M.calledRun); process.exit(4); }, 30000);

import { mockAnalyze, mockExplain, mockScan } from './mockMl.js';

// Talks to the Python ML service (the 8 models).
//   ML_URL=https://...  -> the real models (Colab tunnel, Oracle VM, ...)
//   ML_URL=mock         -> demo word list, ONLY for trying the app on a laptop; refused when NODE_ENV=production
//   ML_URL missing      -> every request fails with a clear error (never a silent demo)
const raw = () => (process.env.ML_URL || '').trim().replace(/\/+$/, '');
export const isProduction = () => process.env.NODE_ENV === 'production';
export const isMock = () => raw() === 'mock';
export const mlMode = () => (!raw() ? 'missing' : isMock() ? (isProduction() ? 'mock-refused' : 'demo') : 'real');

// The ML service checks this key (header x-api-key). It is only kept on the server, never sent to the browser.
const keyHeader = () => (process.env.ML_KEY ? { 'x-api-key': process.env.ML_KEY } : {});

function assertUsable() {
  const mode = mlMode();
  if (mode === 'missing') throw new Error('ML_URL is not set on the server, so the models cannot be reached. Set ML_URL in the environment variables.');
  if (mode === 'mock-refused') throw new Error('ML_URL=mock (demo word list) is not allowed in production. Set ML_URL to the real ML service.');
}

async function post(path, body, timeoutMs = 120000) {
  assertUsable();
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(raw() + path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...keyHeader() },
      body: JSON.stringify(body),
      signal: ctrl.signal,
    });
    if (res.status === 401) throw new Error('The ML service refused the request (401): ML_KEY on the server does not match API_KEY on the ML service.');
    if (!res.ok) throw new Error(`ML service ${path} answered ${res.status}: ${(await res.text()).slice(0, 200)}`);
    return await res.json();
  } catch (err) {
    if (err.name === 'AbortError') throw new Error(`The ML service did not answer in time (${path}). It may be starting up or overloaded; try again in a minute.`);
    if (err.cause?.code === 'ECONNREFUSED' || err.message.includes('fetch failed'))
      throw new Error('Cannot reach the ML service. Is it running, and is ML_URL correct?');
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

const demo = () => mlMode() === 'demo';

export async function analyze(texts) {
  return demo() ? mockAnalyze(texts) : post('/analyze', { texts });
}

export async function scan(image) {
  return demo() ? mockScan(image) : post('/scan', { image }, 90000);
}

export async function explain(text) {
  return demo() ? mockExplain(text) : post('/explain', { text }, 180000);
}

// Used by /api/health: says clearly whether the REAL models are connected.
export async function health() {
  const mode = mlMode();
  if (mode === 'demo') return { ok: true, mock: true, mode, warning: 'Demo word list, not the real models.' };
  try {
    assertUsable();
  } catch (e) {
    return { ok: false, mock: false, mode, error: e.message };
  }
  const res = await fetch(raw() + '/health', { headers: keyHeader(), signal: AbortSignal.timeout(15000) });
  if (res.status === 401) return { ok: false, mock: false, mode, error: 'ML_KEY does not match the ML service API_KEY (401).' };
  if (!res.ok) return { ok: false, mock: false, mode, error: `ML service answered ${res.status}` };
  return { ...(await res.json()), mock: false, mode };
}

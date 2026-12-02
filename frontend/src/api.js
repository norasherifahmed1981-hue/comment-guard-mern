// Small helper around the Express API.
async function request(method, url, body, extraHeaders = {}) {
  const res = await fetch(url, {
    method,
    headers: { ...(body ? { 'Content-Type': 'application/json' } : {}), ...extraHeaders },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

const qs = (o) => new URLSearchParams(Object.entries(o).filter(([, v]) => v !== '' && v != null)).toString();

export const api = {
  health: () => request('GET', '/api/health'),
  analyze: (texts, session) => request('POST', '/api/analyze', { texts, session }),
  scan: (image, session) => request('POST', '/api/scan', { image, session }),
  explain: (text) => request('GET', `/api/explain?${qs({ text })}`),
  comments: (params) => request('GET', `/api/comments?${qs(params)}`),
  stats: (params) => request('GET', `/api/comments/stats?${qs(params)}`),
  label: (id, label) => request('PATCH', `/api/comments/${id}/label`, { label }),
  clear: (session, adminKey) => request('DELETE', `/api/comments?${qs({ session })}`, undefined, { 'x-admin-key': adminKey }),
  exportUrl: (params) => `/api/comments/export.csv?${qs(params)}`,
};

export function newSession() {
  const d = new Date();
  const p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

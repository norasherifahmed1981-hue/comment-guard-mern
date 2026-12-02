import { useEffect, useState } from 'react';
import { api } from '../api.js';
import { RiskBadge } from './ResultsTable.jsx';

// Everything saved in MongoDB: filter, label for retraining, export as CSV.
export default function History({ session, onExplain }) {
  const [scope, setScope] = useState('this');          // this session or all sessions
  const [filter, setFilter] = useState('all');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);
  const [data, setData] = useState({ items: [], total: 0, limit: 50 });
  const [stats, setStats] = useState(null);
  const [error, setError] = useState('');

  const params = {
    session: scope === 'this' ? session : '',
    offensive: filter === 'offensive' ? 'true' : filter === 'ok' ? 'false' : '',
    level: filter === 'high' ? 'High' : '',
    labelled: filter === 'labelled' ? 'true' : '',
    search,
  };

  const load = () => {
    Promise.all([api.comments({ ...params, page, sort: 'risk' }), api.stats(params)])
      .then(([d, s]) => { setData(d); setStats(s); setError(''); })
      .catch((e) => setError(e.message));
  };
  useEffect(load, [scope, filter, search, page, session]);   // eslint-disable-line react-hooks/exhaustive-deps

  const setLabel = async (c, label) => {
    const next = c.label === label ? null : label;
    await api.label(c._id, next);
    setData((d) => ({ ...d, items: d.items.map((x) => (x._id === c._id ? { ...x, label: next } : x)) }));
    api.stats(params).then(setStats).catch(() => {});
  };

  const clear = async () => {
    // Deleting is protected: only someone who knows the server's ADMIN_KEY can do it (the key is not stored).
    const key = window.prompt(`Delete all comments of session "${session}" from the database?\nEnter the admin key:`);
    if (!key) return;
    try {
      await api.clear(session, key); setPage(1); load();
    } catch (e) {
      setError(e.message);
    }
  };

  const pages = Math.max(1, Math.ceil(data.total / data.limit));
  return (
    <section className="panel">
      <div className="row">
        <select value={scope} onChange={(e) => { setScope(e.target.value); setPage(1); }}>
          <option value="this">This session</option>
          <option value="all">All sessions</option>
        </select>
        <select value={filter} onChange={(e) => { setFilter(e.target.value); setPage(1); }}>
          <option value="all">All comments</option>
          <option value="offensive">Offensive only</option>
          <option value="high">High risk only</option>
          <option value="ok">Not offensive only</option>
          <option value="labelled">Labelled by me</option>
        </select>
        <input placeholder="Search…" value={search} onChange={(e) => { setSearch(e.target.value); setPage(1); }} />
        <a className="button" href={api.exportUrl(params)}>⬇ Export CSV</a>
        {scope === 'this' && <button className="danger" onClick={clear}>Clear session</button>}
      </div>

      {stats && (
        <div className="stats">
          <div><b>{stats.total}</b><span>comments</span></div>
          <div><b className="red">{stats.offensive}</b><span>offensive</span></div>
          <div><b className="red">{stats.high}</b><span>high risk</span></div>
          <div><b>{stats.medium}</b><span>medium risk</span></div>
          <div><b>{stats.labelled}</b><span>labelled</span></div>
        </div>
      )}
      {error && <div className="alert">{error}</div>}

      <p className="small">Label comments where the system was wrong. The labels are saved in MongoDB and exported with the CSV, so they can be used to train the models again.</p>
      <div className="table-wrap tall">
        <table>
          <thead><tr><th>Risk</th><th>Comment</th><th>Verdict</th><th>Seen</th><th>Your label</th><th /></tr></thead>
          <tbody>
            {data.items.map((c) => (
              <tr key={c._id}>
                <td><RiskBadge risk={c.risk} level={c.level} /></td>
                <td className="ctext">{c.text}<div className="muted small">{c.reason} · {c.source} · {new Date(c.lastSeen).toLocaleString()}</div></td>
                <td>{c.offensive ? <span className="verdict bad">Offensive</span> : <span className="verdict good">OK</span>}</td>
                <td>{c.seenCount}×</td>
                <td className="labels">
                  <button className={c.label === 'offensive' ? 'on bad' : ''} onClick={() => setLabel(c, 'offensive')}>offensive</button>
                  <button className={c.label === 'not offensive' ? 'on good' : ''} onClick={() => setLabel(c, 'not offensive')}>not offensive</button>
                </td>
                <td><button className="link" onClick={() => onExplain(c.text)}>why?</button></td>
              </tr>
            ))}
            {!data.items.length && <tr><td colSpan={6} className="muted">Nothing saved yet.</td></tr>}
          </tbody>
        </table>
      </div>
      <div className="row pager">
        <button disabled={page <= 1} onClick={() => setPage(page - 1)}>‹ Previous</button>
        <span className="muted">Page {page} of {pages} · {data.total} comments</span>
        <button disabled={page >= pages} onClick={() => setPage(page + 1)}>Next ›</button>
      </div>
    </section>
  );
}

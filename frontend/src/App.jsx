import { useEffect, useRef, useState } from 'react';
import { api, newSession } from './api.js';
import ScreenScanner from './components/ScreenScanner.jsx';
import History from './components/History.jsx';
import ResultsTable from './components/ResultsTable.jsx';
import ExplanationCard from './components/ExplanationCard.jsx';

const TABS = [
  ['screen', '🖥️ Live screen'],
  ['history', '🗂️ History'],
];

function loadSession() {
  try { return localStorage.getItem('cg-session') || newSession(); } catch { return newSession(); }
}

export default function App() {
  const [tab, setTab] = useState('screen');
  const [session, setSession] = useState(loadSession);
  const [comments, setComments] = useState([]);       // comments found in this session (latest first by risk)
  const [selected, setSelected] = useState(null);
  const [health, setHealth] = useState(null);

  useEffect(() => { try { localStorage.setItem('cg-session', session); } catch { /* private mode */ } }, [session]);
  useEffect(() => {
    api.health().then(setHealth).catch((e) => setHealth({ ok: false, ml: { ok: false, error: e.message } }));
  }, []);

  // The table shows only the comments of the video on screen now (everything stays saved in History).
  // A new video is detected when a check finds comments and none of them were in the previous check.
  const lastScan = useRef(new Set());
  const addResults = (list) => {
    if (!list.length) return;
    const keys = new Set(list.map((c) => c.key));
    const overlap = [...keys].some((k) => lastScan.current.has(k));
    const newVideo = lastScan.current.size > 0 && !overlap;
    lastScan.current = keys;
    if (newVideo) setSelected(null);
    setComments((old) => {
      const byKey = new Map((newVideo ? [] : old).map((c) => [c.key, c]));
      for (const c of list) byKey.set(c.key, c);
      return [...byKey.values()].sort((a, b) => b.risk - a.risk);
    });
  };
  const clearList = () => { setComments([]); setSelected(null); lastScan.current = new Set(); };

  const startNew = () => { setSession(newSession()); clearList(); };

  const ml = health?.ml;
  return (
    <div className="page">
      <header className="top">
        <div className="brand">
          <span className="logo">🛡️</span>
          <div>
            <h1>Comment Guard</h1>
            <p>Finds offensive comments under short videos and explains every decision.</p>
          </div>
        </div>
        <div className="status">
          <span className={`dot ${ml?.ok ? (ml.mock ? 'warn' : 'ok') : 'bad'}`} />
          {!health ? 'Checking…' : ml?.ok ? (ml.mock ? 'Demo mode (not the real models)' : `8 models ready · cut-off ${Math.round((ml.cutoff ?? 0.77) * 100)}`) : 'ML service not reachable'}
          <span className="session" title="All comments of this session are saved together in MongoDB">
            Session: <b>{session}</b> <button className="link" onClick={startNew}>new</button>
          </span>
        </div>
      </header>

      {ml && !ml.ok && <div className="alert">{ml.error || 'The ML service is not running.'} Start the Colab cell and put its address in backend/.env (ML_URL).</div>}

      <nav className="tabs">
        {TABS.map(([id, label]) => (
          <button key={id} className={tab === id ? 'active' : ''} onClick={() => setTab(id)}>{label}</button>
        ))}
      </nav>

      {tab === 'history' ? (
        <History session={session} onExplain={(t) => { setSelected(t); setTab('screen'); }} />
      ) : (
        <>
          <section className="panel">
            <ScreenScanner session={session} onResults={addResults} />
          </section>
          <div className="grid">
            <section className="panel">
              <div className="row spread">
                <h2>Comments on this video <span className="muted">({comments.length})</span></h2>
                <button onClick={clearList} disabled={!comments.length}>Clear list</button>
              </div>
              <p className="small">A new video is detected automatically. All comments stay saved in History.</p>
              <ResultsTable comments={comments} selected={selected} onSelect={setSelected} />
            </section>
            <section className="panel">
              <h2>Why?</h2>
              <ExplanationCard text={selected} />
            </section>
          </div>
        </>
      )}
      <footer>Comment Guard · MERN version (MongoDB, Express, React, Node.js) · the 8 models run in the Python ML service</footer>
    </div>
  );
}

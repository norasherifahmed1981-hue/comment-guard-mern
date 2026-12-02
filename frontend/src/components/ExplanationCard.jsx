import { useEffect, useState } from 'react';
import { api } from '../api.js';
import { RiskBadge } from './ResultsTable.jsx';

const SHAP_MIN = 0.05;
const MODEL_COLOURS = ['#f59e0b', '#eab308', '#60a5fa', '#3b82f6', '#2563eb', '#8b5cf6', '#ec4899', '#14b8a6'];
const pct = (v) => `${Math.round(v * 100)}%`;

function Bar({ label, value, colour, cut }) {
  return (
    <div className="bar">
      <span className="bl">{label}</span>
      <span className="bt">
        <span className="bf" style={{ width: pct(value), background: colour }} />
        {cut != null && <span className="mark" style={{ left: pct(cut) }} title={`cut-off ${pct(cut)}`} />}
      </span>
      <span className="bv">{pct(value)}</span>
    </div>
  );
}

function ShapWords({ words, flagged }) {
  return (
    <div className="chips">
      {words.map((w, i) => {
        const cls = w.value >= SHAP_MIN && flagged ? 'up' : w.value <= -SHAP_MIN ? 'down' : 'neutral';
        return <span key={i} className={`chip ${cls}`} title={`${w.value >= 0 ? '+' : ''}${(w.value * 100).toFixed(1)} points`}>{w.word}</span>;
      })}
    </div>
  );
}

function ShapBars({ shap, flagged }) {
  const words = [...shap.words].sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 10);
  const scale = Math.max(0.25, ...words.map((w) => Math.abs(w.value)));
  return (
    <div className="shapbars">
      {words.map((w, i) => {
        const width = (Math.abs(w.value) / scale) * 50;
        const cls = w.value >= SHAP_MIN && flagged ? 'up' : w.value <= -SHAP_MIN ? 'down' : 'neutral';
        return (
          <div key={i} className="sb">
            <span className="sw">{w.word}</span>
            <span className="st">
              <span className="axis" />
              <span className={`sf ${cls}`} style={w.value >= 0 ? { left: '50%', width: `${width}%` } : { right: '50%', width: `${width}%` }} />
            </span>
            <span className="sv">{w.value >= 0 ? '+' : ''}{(w.value * 100).toFixed(1)}</span>
          </div>
        );
      })}
    </div>
  );
}

export default function ExplanationCard({ text }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!text) return undefined;
    let alive = true;
    setLoading(true); setError('');
    api.explain(text)
      .then((d) => alive && setData(d))
      .catch((e) => alive && setError(e.message))
      .finally(() => alive && setLoading(false));
    return () => { alive = false; };
  }, [text]);

  if (!text) return <p className="muted">Click a comment to see why it was (or was not) flagged.</p>;
  if (loading) return <p className="muted">Working out which words decided it (SHAP)… this takes a few seconds the first time.</p>;
  if (error) return <div className="alert">{error}</div>;
  if (!data) return null;

  const off = data.offensive;
  const c = data.cutoffs || {};
  return (
    <div className={`card ${off ? 'bad' : 'good'}`}>
      <div className="title">{off ? '🚫 OFFENSIVE' : '✅ NOT OFFENSIVE'}</div>
      <div className="quote">“{data.text}”</div>
      <p>{data.why}</p>
      <p className="plain">💬 {data.plain}</p>
      <p>Risk score: <RiskBadge risk={data.risk} level={data.level} /> <span className="muted">(High = 85 or more: check first)</span></p>

      <Bar label="Offensive language (all 8 models)" value={data.score} colour="#ef4444" cut={c.offensive} />
      {data.tone && <>
        <Bar label="Negative" value={data.tone.negative ?? 0} colour="#f97316" cut={c.negative} />
        <Bar label="Angry / disgusted" value={data.tone.hostile ?? 0} colour="#a855f7" cut={c.hostile} />
        <Bar label="Friendly / joking" value={data.tone.friendly ?? 0} colour="#22c55e" />
      </>}
      <p>Aimed at a person: <b>{data.targeted ? 'yes 🎯' : 'no'}</b></p>
      <p className="small">The red bar is the combined score of all models; the grey line is the cut-off. Negative and angry come from two extra tone models.</p>

      <details className="models">
        <summary>🤖 Show what each model says</summary>
        <p className="small">Each model’s own score. “Weight” is how much the final decision trusts that model. The final decision is made by the team, not by one model.</p>
        {data.models.map((m, i) => (
          <div key={m.name} className="mrow">
            <span className="mname">{m.name}</span>
            <span className="mbar"><span style={{ width: pct(m.score), background: MODEL_COLOURS[i % 8] }} /></span>
            <span className="mval">{pct(m.score)}</span>
            <span className={`vote ${m.vote ? 'v1' : 'v0'}`}>{m.vote ? 'offensive' : 'ok'}</span>
            <span className="mw">{m.weight != null ? `weight ${m.weight >= 0 ? '+' : ''}${m.weight.toFixed(2)}` : ''}</span>
          </div>
        ))}
      </details>

      <div className="shap-title">
        🔍 SHAP: words that made {data.shap.explains} <span className="red">higher (red)</span> or <span className="blue">lower (blue)</span>.
        {!off && ' Red is only used for offensive comments, so words that raised the score of this comment are shown in grey.'}
      </div>
      <ShapWords words={data.shap.words} flagged={off} />
      <p className="small">Start (no words): <b>{pct(data.shap.base)}</b> → this comment: <b>{pct(data.shap.final)}</b>. Each bar shows how many points a word added (right) or removed (left).</p>
      <ShapBars shap={data.shap} flagged={off} />
      <p className="small">Made it more offensive: <b>{data.shap.raised.join(', ') || 'none'}</b> · Made it less offensive: <b>{data.shap.lowered.join(', ') || 'none'}</b></p>
      {data.mock && <p className="alert">Demo mode: these numbers come from a small word list, not from the real models.</p>}
    </div>
  );
}

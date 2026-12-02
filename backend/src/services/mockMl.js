// DEMO MODE ONLY (ML_URL=mock). A tiny word list that imitates the answers of the real
// ML service so the app can be tried without Colab. These are NOT the thesis models.
const MODELS = [
  ['Naive Bayes', 0.52, 0.01], ['Logistic Regression', 0.48, 0.19], ['BERT Original 1', 0.5, 0.01],
  ['BERT Original 2', 0.5, 0.09], ['BERT Original 3', 0.5, -0.04], ['BERT Slang + Emoji', 0.5, -0.07],
  ['BERT Slang + Emoji (further trained)', 0.38, 0.07], ['RoBERTa (further trained)', 0.5, 0.52],
];
const BAD = { idiot: 0.6, stupid: 0.5, ugly: 0.5, loser: 0.6, clown: 0.5, shut: 0.3, hate: 0.35, trash: 0.3, annoying: 0.35, fake: 0.35, cringe: 0.3, musty: 0.5 };
const GOOD = { love: -0.2, cute: -0.2, proud: -0.2, amazing: -0.2, funny: -0.15, perfect: -0.15, please: -0.1 };
const CUT = 0.77;

const words = (t) => String(t).toLowerCase().match(/[a-z']+/g) || [];
const clamp = (v) => Math.max(0.01, Math.min(0.99, v));

function score(text) {
  const parts = words(text).map((w) => [w, BAD[w] ?? GOOD[w] ?? 0]);
  return { parts, s: clamp(0.08 + parts.reduce((a, [, v]) => a + v, 0) * 1.2) };
}

function result(text) {
  const { s } = score(text);
  const targeted = /\b(you|your|you're|ur|he|she|shes)\b/i.test(text);
  const negative = clamp(s * 0.9 + (targeted ? 0.05 : 0));
  const offensive = s >= CUT;
  const risk = Math.round(100 * s);
  return {
    text,
    offensive,
    reason: offensive ? 'offensive language' : 'no warning signs',
    score: +s.toFixed(4),
    risk,
    level: risk >= 85 ? 'High' : offensive || risk >= 50 ? 'Medium' : 'Low',
    tone: { negative, hostile: clamp(s * 0.7), sad: 0.05, friendly: clamp(1 - s) },
    targeted,
    models: MODELS.map(([name, cutoff, weight], i) => {
      const m = clamp(s + ((i * 37) % 11 - 5) / 40);
      return { name, score: +m.toFixed(4), cutoff, vote: m >= cutoff, weight };
    }),
  };
}

export async function mockAnalyze(texts) {
  return { results: texts.filter((t) => String(t).trim()).map(result), mock: true };
}

export async function mockScan() {
  return { width: 0, height: 0, results: [], mock: true,
    note: 'Demo mode cannot read the screen. Start the ML service in Colab and set ML_URL to scan real comments.' };
}

export async function mockExplain(text) {
  const r = result(text);
  const { parts } = score(text);
  const base = 0.08;
  const ws = parts.map(([word, v]) => ({ word, value: +(v * 1.2).toFixed(4) }));
  const up = ws.filter((w) => w.value >= 0.05).sort((a, b) => b.value - a.value).slice(0, 3);
  return {
    ...r,
    why: r.offensive ? 'The models recognised offensive or insulting language.' : 'No offensive language and no hostility towards a person.',
    plain: r.offensive ? `Main reason it was flagged: ${up.map((w) => `"${w.word}"`).join(', ')}.` : 'No word made this comment offensive.',
    cutoffs: { offensive: CUT, negative: 0.7, hostile: 0.4 },
    shap: { explains: 'the combined score of all 8 models (demo)', base, final: r.score, words: ws,
      raised: r.offensive ? up.map((w) => w.word) : [], lowered: ws.filter((w) => w.value <= -0.05).map((w) => w.word) },
    mock: true,
  };
}

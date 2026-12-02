import { Router } from 'express';
import * as ml from '../services/ml.js';
import { Comment, keyOf } from '../models/Comment.js';
import { Explanation } from '../models/Explanation.js';

const router = Router();
const wrap = (fn) => (req, res, next) => fn(req, res).catch(next);

// Save results; the same comment seen again in the same session is updated, not duplicated.
async function save(results, session, source) {
  if (!results.length) return [];
  const now = new Date();
  // one trip to MongoDB for all comments (much faster than one trip per comment)
  const unique = [...new Map(results.map((r) => [keyOf(r.text), r])).values()];   // the same text twice on screen: save once
  await Comment.bulkWrite(unique.map((r) => ({
    updateOne: {
      filter: { session, key: keyOf(r.text) },
      update: {
        $set: {
          text: r.text, source, offensive: r.offensive, reason: r.reason, score: r.score, risk: r.risk,
          level: r.level, tone: r.tone, targeted: r.targeted, models: r.models, lastSeen: now,
        },
        $inc: { seenCount: 1 },
        $setOnInsert: { label: null },
      },
      upsert: true,
    },
  })), { ordered: false });
  const keys = results.map((r) => keyOf(r.text));
  const docs = await Comment.find({ session, key: { $in: keys } }).lean();
  const byKey = new Map(docs.map((d) => [d.key, d]));
  return results.map((r) => ({ ...byKey.get(keyOf(r.text)), box: r.box }));
}

// POST /api/analyze  { texts: ["..."], session }
router.post('/analyze', wrap(async (req, res) => {
  const texts = (req.body.texts || []).map(String).map((t) => t.trim()).filter(Boolean).slice(0, 200);
  if (!texts.length) return res.status(400).json({ error: 'Send at least one comment.' });
  const out = await ml.analyze(texts);
  const comments = await save(out.results, req.body.session || 'default', 'typed');
  res.json({ comments, mock: !!out.mock });
}));

// POST /api/scan  { image: "data:image/jpeg;base64,...", session }
router.post('/scan', wrap(async (req, res) => {
  if (!req.body.image) return res.status(400).json({ error: 'No image.' });
  const out = await ml.scan(req.body.image);
  const comments = await save(out.results, req.body.session || 'default', 'screen');
  res.json({ comments, width: out.width, height: out.height, mock: !!out.mock, note: out.note });
}));

// GET /api/explain?text=...   (saved in MongoDB after the first time)
router.get('/explain', wrap(async (req, res) => {
  const text = String(req.query.text || '').trim();
  if (!text) return res.status(400).json({ error: 'No text.' });
  const key = keyOf(text);
  const mlVersion = ml.mlMode() === 'demo' ? 'mock' : 'real';
  const cached = await Explanation.findOne({ key, mlVersion });
  if (cached) return res.json({ ...cached.data, cached: true });
  const data = await ml.explain(text);
  await Explanation.updateOne({ key }, { $set: { data, mlVersion } }, { upsert: true });
  res.json({ ...data, cached: false });
}));

router.get('/health', wrap(async (req, res) => {
  let mlStatus;
  try { mlStatus = await ml.health(); } catch (e) { mlStatus = { ok: false, error: e.message }; }
  res.json({ ok: true, ml: mlStatus });   // ml.mode: real | demo | missing | mock-refused
}));

export default router;

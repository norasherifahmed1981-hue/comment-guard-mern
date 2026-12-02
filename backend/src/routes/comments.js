import { Router } from 'express';
import mongoose from 'mongoose';
import { Comment } from '../models/Comment.js';

const router = Router();
const wrap = (fn) => (req, res, next) => fn(req, res).catch(next);

function filterFrom(q) {
  const f = {};
  if (q.session) f.session = q.session;
  if (q.offensive === 'true') f.offensive = true;
  if (q.offensive === 'false') f.offensive = false;
  if (q.level) f.level = q.level;
  if (q.source) f.source = q.source;
  if (q.labelled === 'true') f.label = { $ne: null };
  if (q.search) f.text = { $regex: q.search.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), $options: 'i' };
  return f;
}

// GET /api/comments?offensive=true&level=High&search=...&page=1&limit=50
router.get('/', wrap(async (req, res) => {
  const limit = Math.min(200, Number(req.query.limit) || 50);
  const page = Math.max(1, Number(req.query.page) || 1);
  const sort = req.query.sort === 'risk' ? { risk: -1, lastSeen: -1 } : { lastSeen: -1 };
  const f = filterFrom(req.query);
  const [items, total] = await Promise.all([
    Comment.find(f).sort(sort).skip((page - 1) * limit).limit(limit).lean(),
    Comment.countDocuments(f),
  ]);
  res.json({ items, total, page, limit });
}));

// GET /api/comments/stats
router.get('/stats', wrap(async (req, res) => {
  const f = filterFrom(req.query);
  const count = (extra) => Comment.countDocuments({ ...f, ...extra });
  const [total, offensive, high, medium, labelled] = await Promise.all([
    count({}), count({ offensive: true }), count({ level: 'High' }), count({ level: 'Medium' }), count({ label: { $ne: null } }),
  ]);
  res.json({ total, offensive, high, medium, labelled });
}));

// GET /api/comments/export.csv  -> all (filtered) comments for labelling / retraining
router.get('/export.csv', wrap(async (req, res) => {
  const rows = await Comment.find(filterFrom(req.query)).sort({ createdAt: 1 }).lean();
  const esc = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`;
  const head = ['text', 'verdict', 'reason', 'risk', 'level', 'score', 'human_label', 'source', 'session', 'first_seen'];
  const lines = rows.map((r) => [r.text, r.offensive ? 'offensive' : 'not offensive', r.reason, r.risk, r.level,
    r.score, r.label, r.source, r.session, r.createdAt?.toISOString()].map(esc).join(','));
  res.setHeader('Content-Type', 'text/csv; charset=utf-8');
  res.setHeader('Content-Disposition', 'attachment; filename="comments.csv"');
  res.send('﻿' + [head.join(','), ...lines].join('\n'));
}));

// PATCH /api/comments/:id/label  { label: "offensive" | "not offensive" | null }
router.patch('/:id/label', wrap(async (req, res) => {
  if (!mongoose.isValidObjectId(req.params.id)) return res.status(400).json({ error: 'Bad id' });
  const label = req.body.label ?? null;
  if (![null, 'offensive', 'not offensive'].includes(label)) return res.status(400).json({ error: 'Bad label' });
  const doc = await Comment.findByIdAndUpdate(req.params.id, { label }, { new: true }).lean();
  if (!doc) return res.status(404).json({ error: 'Not found' });
  res.json(doc);
}));

// Deleting data needs the admin key (header x-admin-key). Without ADMIN_KEY on the server, deleting is switched off.
function requireAdmin(req, res, next) {
  const key = process.env.ADMIN_KEY;
  if (!key) return res.status(403).json({ error: 'Deleting is switched off on this server (no ADMIN_KEY set).' });
  if (req.get('x-admin-key') !== key) return res.status(401).json({ error: 'Wrong or missing admin key.' });
  next();
}

// DELETE /api/comments?session=...  (clear a session) and DELETE /api/comments/:id
router.delete('/:id', requireAdmin, wrap(async (req, res) => {
  if (!mongoose.isValidObjectId(req.params.id)) return res.status(400).json({ error: 'Bad id' });
  await Comment.findByIdAndDelete(req.params.id);
  res.json({ ok: true });
}));

router.delete('/', requireAdmin, wrap(async (req, res) => {
  if (!req.query.session) return res.status(400).json({ error: 'Give a session to clear.' });
  const r = await Comment.deleteMany({ session: req.query.session });
  res.json({ deleted: r.deletedCount });
}));

export default router;

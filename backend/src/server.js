import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import mongoose from 'mongoose';
import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import analyzeRoutes from './routes/analyze.js';
import commentRoutes from './routes/comments.js';
import { mlMode, isProduction } from './services/ml.js';

const app = express();
// CORS: the website is served by this same server, so the browser needs no CORS at all.
// Only if the website is hosted somewhere else (e.g. Vercel), list its address(es) in CORS_ORIGIN, comma-separated.
// Without CORS_ORIGIN no other website may call this API.
const allowed = (process.env.CORS_ORIGIN || '').split(',').map((s) => s.trim().replace(/\/+$/, '')).filter(Boolean);
app.use(cors({ origin: allowed.length ? allowed : false }));
app.use(express.json({ limit: '15mb' }));      // screenshots are sent as base64

app.use('/api', analyzeRoutes);
app.use('/api/comments', commentRoutes);

// In production the built React app is served by Express too (one address for everything).
const dist = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../frontend/dist');
if (fs.existsSync(dist)) {
  app.use(express.static(dist));
  app.get(/^\/(?!api).*/, (req, res) => res.sendFile(path.join(dist, 'index.html')));
}

app.use((err, req, res, next) => {
  console.error(err.message);
  res.status(502).json({ error: err.message });
});

const PORT = Number(process.env.PORT) || 5050;
const MONGO_URI = process.env.MONGO_URI || (isProduction() ? '' : 'mongodb://127.0.0.1:27017/comment_guard');
if (!MONGO_URI) {
  console.error('MONGO_URI is not set. Add it to the environment variables (MongoDB Atlas address).');
  process.exit(1);
}
const ML_TEXT = {
  real: process.env.ML_URL,
  demo: 'DEMO MODE (word list, not the real models)',
  missing: 'NOT SET - add ML_URL, the models cannot be reached',
  'mock-refused': 'ML_URL=mock is refused in production - set the real ML service address',
};

mongoose
  .connect(MONGO_URI, { serverSelectionTimeoutMS: 8000 })
  .then(() => {
    app.listen(PORT, () => {
      console.log(`Comment Guard backend on http://localhost:${PORT}`);
      console.log(`MongoDB: connected | ML service: ${ML_TEXT[mlMode()]}`);
      if (mlMode() !== 'real' && mlMode() !== 'demo') console.error('WARNING: the ML service is not configured (see above).');
      if (!process.env.ADMIN_KEY) console.log('Deleting saved comments is switched off (no ADMIN_KEY set).');
    });
  })
  .catch((err) => {
    console.error('Could not connect to MongoDB:', err.message);
    console.error('Start MongoDB or check MONGO_URI in backend/.env');
    process.exit(1);
  });

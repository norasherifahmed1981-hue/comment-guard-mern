import mongoose from 'mongoose';

// One analysed comment. Comments seen again on the screen are not saved twice:
// the same text in the same session updates seenCount / lastSeen instead.
const modelScoreSchema = new mongoose.Schema(
  { name: String, score: Number, cutoff: Number, vote: Boolean, weight: Number },
  { _id: false }
);

const commentSchema = new mongoose.Schema(
  {
    text: { type: String, required: true },
    key: { type: String, required: true },          // lower-case text, used to avoid duplicates
    session: { type: String, default: 'default', index: true },
    source: { type: String, enum: ['screen', 'typed'], default: 'typed' },
    offensive: { type: Boolean, index: true },
    reason: String,
    score: Number,                                   // combined score of the 8 models (0-1)
    risk: { type: Number, index: true },             // 0-100
    level: { type: String, enum: ['High', 'Medium', 'Low'] },
    tone: { negative: Number, hostile: Number, sad: Number, friendly: Number },
    targeted: Boolean,
    models: [modelScoreSchema],
    label: { type: String, enum: ['offensive', 'not offensive', null], default: null },  // human label (for retraining)
    seenCount: { type: Number, default: 1 },
    lastSeen: { type: Date, default: Date.now },
  },
  { timestamps: true }
);

commentSchema.index({ session: 1, key: 1 }, { unique: true });

export const Comment = mongoose.model('Comment', commentSchema);
export const keyOf = (text) => String(text).trim().toLowerCase().replace(/\s+/g, ' ');

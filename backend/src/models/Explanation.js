import mongoose from 'mongoose';

// SHAP takes a few seconds per comment, so every explanation is saved once and reused.
const explanationSchema = new mongoose.Schema(
  {
    key: { type: String, required: true, unique: true },
    data: { type: mongoose.Schema.Types.Mixed, required: true },
    mlVersion: String,
  },
  { timestamps: true }
);

export const Explanation = mongoose.model('Explanation', explanationSchema);

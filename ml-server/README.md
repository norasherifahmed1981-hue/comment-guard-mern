
# Comment Guard: ML service (Python)

The Python part of Comment Guard (MERN version): the 8 models (Naive Bayes, Logistic Regression,
BERT Original 1-3, BERT Slang + Emoji, further-trained BERT, further-trained RoBERTa) combined by a
stacking ensemble, the decision rules, SHAP explanations and screen reading (EasyOCR).

The models are downloaded at start from the private model repository `MODELS_REPO` (needs `HF_TOKEN`).
Every request except `/` needs the header `x-api-key` equal to `API_KEY`.

On an Oracle Cloud VM: `cp .env.example .env`, fill it in, then `docker compose up -d --build`.

| Endpoint | Body | Answer |
|---|---|---|
| `GET /health` | | status, model names, cut-off |
| `POST /analyze` | `{"texts": [...]}` | verdict, reason, risk, scores of every model, tone |
| `POST /scan` | `{"image": "<base64>"}` | comments read from the screenshot, checked |
| `POST /explain` | `{"text": "..."}` | data for the explanation card (models + SHAP) |

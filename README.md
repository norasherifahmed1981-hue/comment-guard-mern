# Comment Guard: MERN version

Comment Guard finds offensive comments under short videos (for example on TikTok) and explains every decision.
This version is built with the **MERN stack**:

| Part | What it does | Folder |
|---|---|---|
| **M**ongoDB | Saves every checked comment (verdict, risk, scores of the 8 models), every SHAP explanation, and your labels | (database) |
| **E**xpress | The API: `/api/analyze`, `/api/scan`, `/api/explain`, `/api/comments` (history, labels, CSV export) | `backend/` |
| **R**eact | The website: live screen scanning, typing comments, the explanation card, history | `frontend/` |
| **N**ode.js | Runs Express | `backend/` |
| ML service (Python) | The 8 models, the decision rules, SHAP and the screen reading (OCR). They are written in Python (PyTorch), so they run in Colab and Express calls them | `ml-service/` |

```
 Browser (React)  ──►  Express API (Node.js)  ──►  ML service in Colab (8 models, SHAP, OCR)
                              │
                              ▼
                          MongoDB
```

## Online version (always working)

| Part | Where | Folder |
|---|---|---|
| Website + API (React, Express, Node.js) | Render (free web service, `render.yaml`) | `frontend/`, `backend/` |
| Database | MongoDB Atlas (free cluster) | |
| 8 models, rules, SHAP, OCR (Python) | Oracle Cloud Always Free VM (Docker + Caddy HTTPS) | `ml-server/` |

The models themselves are in a private Hugging Face model repository and are downloaded by the ML server when it starts.
On the free plan the website sleeps after 15 minutes without visits; the first visit then takes about 1 minute.
Step-by-step instructions: the "Comment Guard – Free Deployment Guide" document.

## What you need on your laptop

1. **Node.js** 18 or newer (https://nodejs.org, choose "LTS").
2. **MongoDB**: either
   - free **MongoDB Atlas** (https://www.mongodb.com/atlas): create a free cluster, click *Connect → Drivers* and copy the address, or
   - MongoDB installed on the laptop (on a Mac: `brew install mongodb-community` then `brew services start mongodb-community`).

## Step 1: start the ML service in Colab

1. Open `Comment_Guard_Final_8_Models.ipynb` in Colab with a GPU.
2. Run sections **1, 2, 3 and 5** (models, decision, SHAP, OCR). Do not start the Gradio app.
3. Add a new cell at the bottom, paste the whole `ml-service/colab_api_cell.py`, and run it.
4. It prints a line like `ML_URL=https://something.trycloudflare.com`. Copy it.

Keep the Colab tab open while you use the app. The address changes every time you run the cell.

## Step 2: settings

In `backend/`, copy `.env.example` to `.env` and fill in:

```
MONGO_URI=mongodb://127.0.0.1:27017/comment_guard     (or your Atlas address)
ML_URL=https://something.trycloudflare.com            (the line from Colab)
PORT=5050
```

`ML_URL=mock` starts a **demo mode** with a small word list. It is only for trying the app without Colab; its results are **not** the thesis models.

## Step 3: run

In a terminal, inside the `comment-guard-mern` folder:

```
npm run setup      # first time only: installs everything
npm run app        # builds the website and starts the server
```

Open **http://localhost:5050** in Chrome.

For development (the page reloads when you change code), use two terminals: `npm run dev:backend` and `npm run dev:frontend`, then open http://localhost:5173.

## Using the app

- **Live screen**: click *Share screen*, choose the Chrome tab with the TikTok comments. Every few seconds (only when the page moved) a picture is sent, the comments are read and checked. Offensive comments get a red box.
- Click a comment to see **why**: verdict, risk score, the tone bars, what each of the 8 models says (with its weight), and the SHAP words.
- **History**: everything saved in MongoDB. Filter, search, mark comments where the system was wrong (*offensive* / *not offensive*), and **Export CSV** to use the labels for training again.

## API

| Method | Address | Body / query | Answer |
|---|---|---|---|
| POST | `/api/analyze` | `{ "texts": [..], "session": ".." }` | saved comments with verdict, risk, model scores |
| POST | `/api/scan` | `{ "image": "data:image/jpeg;base64,..", "session": ".." }` | comments read from the picture, with their boxes |
| GET | `/api/explain?text=..` | | explanation card data (models + SHAP); saved in MongoDB after the first time |
| GET | `/api/comments` | `session, offensive, level, search, page, limit, sort=risk` | list + total |
| GET | `/api/comments/stats` | same filters | counts |
| PATCH | `/api/comments/:id/label` | `{ "label": "offensive" \| "not offensive" \| null }` | updated comment |
| GET | `/api/comments/export.csv` | same filters | CSV file |
| DELETE | `/api/comments?session=..` | | clears a session |
| GET | `/api/health` | | backend + ML service status |

## MongoDB collections

- `comments`: text, session, source (screen / typed), offensive, reason, score, risk, level, tone (negative, angry, sad, friendly), aimed at a person, the 8 model scores (score, own cut-off, vote, weight), human label, how many times it was seen. The same comment seen again in the same session updates the row instead of adding a new one.
- `explanations`: the SHAP result for each comment text, so it is only calculated once.

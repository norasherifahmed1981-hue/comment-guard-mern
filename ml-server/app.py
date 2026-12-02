# Comment Guard ML service for hosting (Docker): Oracle Cloud VM, Hugging Face Space or any server.
# 1. downloads the 8 models from the private repository (HF_TOKEN secret)
# 2. runs the notebook code (notebook_code.py): models, decision rules, screen reading
# 3. serves /health, /analyze, /scan and /explain for the Express backend
import os, sys, time
import torch
from huggingface_hub import snapshot_download

if not os.environ.get('API_KEY') and os.environ.get('ALLOW_NO_KEY') != '1':
    sys.exit('API_KEY is not set. Set a long random API_KEY (the same value goes into ML_KEY on Render).')
if not os.environ.get('HF_TOKEN'):
    print('WARNING: HF_TOKEN is not set: downloading the private models will fail.', flush=True)
torch.set_num_threads(max(1, os.cpu_count() or 1))
t_start = time.time()
REPO = os.environ.get('MODELS_REPO', 'narimansherif/comment-guard-models')
os.environ['CG_MODELS'] = snapshot_download(REPO, repo_type='model', token=os.environ.get('HF_TOKEN'))
print(f'Models downloaded in {time.time() - t_start:.0f}s', flush=True)

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'notebook_code.py')).read(), globals())
print(f'Models loaded in {time.time() - t_start:.0f}s', flush=True)

import base64, io, re, threading, time, os
import numpy as np
import shap
from PIL import Image
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

api = FastAPI(title='Comment Guard ML service')
api.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
SHAP_MIN = 0.05            # a word that changes the score by less than 5 points is shown as neutral


def _f(v):
    return float(np.asarray(v).item()) if np.ndim(v) == 0 else float(v)


def row_to_json(r):
    """One row of analyse() -> plain JSON."""
    return {
        'text': str(r['comment']),
        'offensive': bool(r['offensive']),
        'reason': str(r['reason']),
        'score': round(_f(r['score']), 4),
        'risk': int(r['risk']),
        'level': str(r['level']),
        'tone': {k: round(_f(r[k]), 4) for k in ('negative', 'hostile', 'sad', 'friendly') if k in r},
        'targeted': bool(r['targeted']) if 'targeted' in r else False,
        'models': [{'name': n, 'score': round(_f(r[n]), 4), 'cutoff': round(float(OWN_T[n]), 4),
                    'vote': bool(_f(r[n]) >= OWN_T[n]),
                    'weight': (round(float(ENS['weights'][n]), 3) if ENS and n in ENS.get('weights', {}) else None)}
                   for n in MODEL_NAMES],
    }


# ---------- SHAP (same idea as the app: explain the combined score, or the hostility check) ----------
def _combined(texts):
    return offensive_parts([str(t) for t in texts])[1]


def _hostility(texts):
    texts = [str(t) for t in texts]
    n = negative_prob(texts); hostile, sad, _ = emotions(texts)
    a = np.array([is_targeted(t) for t in texts], float)
    return n * np.minimum(1.0, hostile / max(HOSTILE_MIN, 1e-6)) * (hostile >= sad) * a


_EXPLAINERS = {'combined': shap.Explainer(_combined, shap.maskers.Text(r'\W+')),
               'hostility': shap.Explainer(_hostility, shap.maskers.Text(r'\W+'))}


def shap_words(text, which, max_evals=int(os.environ.get('SHAP_EVALS', '100'))):
    f = _combined if which == 'combined' else _hostility
    if len(re.findall(r'\w+', text)) <= 1:          # one word: it gets the whole effect
        base, final = float(f([''])[0]), float(f([text])[0])
        return [{'word': text.strip(), 'value': round(final - base, 4)}], base, final
    sv = _EXPLAINERS[which]([text], max_evals=max_evals, silent=True)[0]
    words = [{'word': str(t).strip(), 'value': round(float(v), 4)}
             for t, v in zip(sv.data, np.asarray(sv.values, float).ravel()) if str(t).strip()]
    base = float(np.ravel(sv.base_values)[0])
    return words, base, base + sum(w['value'] for w in words)


WHY = {'offensive language': 'The models recognised offensive or insulting language.',
       'hostile towards a person': 'The comment is negative and angry, and it is aimed at a person.',
       'joking / friendly tone': 'Some words sound rude, but the tone is friendly or joking, so it is not counted.',
       'no warning signs': 'No offensive language and no hostility towards a person.'}


def explain_one(comment):
    r = analyse([comment]).iloc[0]
    out = row_to_json(r)
    which = 'hostility' if r['reason'] == 'hostile towards a person' else 'combined'
    clean = normalize(uncensor(comment)) if which == 'combined' else _raw(uncensor(comment))
    words, base, final = shap_words(clean, which)
    flagged = bool(r['offensive'])
    up = sorted([w for w in words if w['value'] >= SHAP_MIN], key=lambda w: -w['value'])[:3]
    down = sorted([w for w in words if w['value'] <= -SHAP_MIN], key=lambda w: w['value'])[:3]
    q = lambda ws: ', '.join(f'"{w["word"]}"' for w in ws)
    if flagged and which == 'hostility':
        plain = 'It was flagged because it is negative, angry and aimed at a person' + (f', mainly because of {q(up)}.' if up else '.')
    elif flagged:
        plain = f'Main reason it was flagged: {q(up)}.' if up else 'It was flagged because of the comment as a whole, not one single word.'
    else:
        plain = 'No word made this comment offensive.'
    out.update({
        'why': WHY.get(out['reason'], f"Some words can look offensive, but the comment {out['reason']}, so it is not counted."),
        'plain': plain,
        'cutoffs': {'offensive': float(OFF_T), 'negative': float(NEG_MIN), 'hostile': float(HOSTILE_MIN)},
        'shap': {'explains': 'the hostility check' if which == 'hostility' else f'the combined score of all {N_MODELS} models',
                 'base': round(base, 4), 'final': round(final, 4), 'words': words,
                 'raised': [w['word'] for w in up] if flagged else [], 'lowered': [w['word'] for w in down]},
    })
    return out


# ---------- endpoints ----------
class Texts(BaseModel):
    texts: list[str]

class OneText(BaseModel):
    text: str

class Shot(BaseModel):
    image: str          # base64 PNG/JPEG, with or without the "data:image/...;base64," prefix

_lock = threading.Lock()          # reading the screen + checking comments: one at a time
_shap_lock = threading.Lock()     # SHAP has its own lock, so a slow explanation never blocks the screen reading


@api.get('/health')
def health():
    return {'ok': True, 'models': MODEL_NAMES, 'cutoff': float(OFF_T), 'device': str(device)}


@api.post('/analyze')
def analyze(body: Texts):
    texts = [t for t in body.texts if str(t).strip()][:200]
    with _lock:
        d = analyse(texts)
    return {'results': [row_to_json(r) for _, r in d.iterrows()]}


_SEEN = {}          # comments already checked: text -> result (the same comment is not checked twice)
MAX_W = 1600        # big (Retina) screenshots are made smaller first: OCR is much faster and text is still readable


@api.post('/scan')
def scan(body: Shot):
    t0 = time.time()
    raw = base64.b64decode(body.image.split(',', 1)[-1])
    pil = Image.open(io.BytesIO(raw)).convert('RGB')
    W, H = pil.size
    k = min(1.0, MAX_W / W)
    if k < 1:
        pil = pil.resize((int(W * k), int(H * k)), Image.LANCZOS)
    img = np.array(pil)
    if not _lock.acquire(timeout=20):
        return {'width': W, 'height': H, 'results': [], 'note': 'The models are busy, trying again at the next check.'}
    try:
        t1 = time.time(); comments = find_comments(img)
        t2 = time.time()
        new = [t for t in dict.fromkeys(c['text'] for c in comments) if t not in _SEEN]   # only check comments not seen before
        if new:
            for t, (_, r) in zip(new, analyse(new).iterrows()):
                _SEEN[t] = row_to_json(r)
        t3 = time.time()
    finally:
        _lock.release()
    print(f'[scan] {W}x{H} -> {img.shape[1]}x{img.shape[0]} | read screen {t2 - t1:.1f}s | {len(comments)} comments '
          f'({len(new)} new), models {t3 - t2:.1f}s | total {t3 - t0:.1f}s', flush=True)
    out = []
    for c in comments:
        j = dict(_SEEN[c['text']]); j['box'] = [int(v / k) for v in c['box']]; out.append(j)
    return {'width': W, 'height': H, 'results': out}


@api.post('/explain')
def explain(body: OneText):
    t0 = time.time()
    with _shap_lock:
        out = explain_one(body.text.strip())
    print(f'[explain] {time.time() - t0:.1f}s  "{body.text[:40]}"', flush=True)
    return out



# Protection: only requests with the same key as API_KEY (header x-api-key) are answered. Render sends it as ML_KEY.
import hmac
from fastapi import Request
from fastapi.responses import JSONResponse
API_KEY = os.environ.get('API_KEY')


@api.middleware('http')
async def check_key(request: Request, call_next):
    if API_KEY and request.url.path != '/' and not hmac.compare_digest(request.headers.get('x-api-key', ''), API_KEY):
        return JSONResponse({'error': 'wrong or missing API key'}, status_code=401)
    return await call_next(request)


@api.get('/')
def home():
    return {'service': 'Comment Guard ML service', 'ok': True, 'see': ['/health', '/analyze', '/scan', '/explain']}


if __name__ == '__main__':
    uvicorn.run(api, host='0.0.0.0', port=int(os.environ.get('PORT', 7860)), log_level='warning')

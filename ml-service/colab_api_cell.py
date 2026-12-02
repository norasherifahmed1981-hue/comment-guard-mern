# ===================== Comment Guard: ML service for the MERN app =====================
# The 8 models are written in Python (PyTorch), so they cannot run inside Node.js.
# This cell turns the Colab notebook into a small web service (FastAPI) that the
# Express backend calls. It gives three endpoints:
#   POST /analyze  {"texts": [...]}        -> verdict, reason, scores of every model, tone, risk
#   POST /scan     {"image": "<base64>"}   -> reads the comments on a screenshot (OCR) and analyses them
#   POST /explain  {"text": "..."}         -> everything the explanation card needs (models + SHAP)
#
# HOW TO RUN
#   1. Open Comment_Guard_Final_8_Models.ipynb in Colab (GPU runtime).
#   2. Run sections 1, 2, 3 and 5 (load models, decision, SHAP, OCR). Do NOT start the Gradio app.
#   3. Paste this whole file into a new cell at the bottom and run it.
#   4. It prints a public address like https://xxxx.trycloudflare.com
#      Put that address in backend/.env as ML_URL=...
#   Keep the Colab tab open while you use the app.

import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'fastapi', 'uvicorn', 'nest_asyncio'], check=True)

import base64, io, re, threading, time, os
import numpy as np
import shap
from PIL import Image
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn, nest_asyncio

nest_asyncio.apply()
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


def shap_words(text, which, max_evals=150):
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


# ---------- start the server + a free public address (Cloudflare quick tunnel, no account needed) ----------
try:
    _server.should_exit = True      # running the cell again: stop the old server so the new code is used
    time.sleep(3)
except NameError:
    pass
import socket
def _port_free(p):
    with socket.socket() as so:
        return so.connect_ex(('127.0.0.1', p)) != 0
PORT = 8000
while not _port_free(PORT):         # an older server (from an earlier version of this cell) may still use 8000
    PORT += 1
_server = uvicorn.Server(uvicorn.Config(api, host='0.0.0.0', port=PORT, log_level='warning'))
threading.Thread(target=_server.run, daemon=True).start()
time.sleep(3)

if not os.path.isfile('/content/cloudflared'):
    subprocess.run(['wget', '-q', '-O', '/content/cloudflared',
                    'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'], check=True)
    os.chmod('/content/cloudflared', 0o755)
KEEP = 'tunnel' in globals() and tunnel.poll() is None and globals().get('URL') and globals().get('TUNNEL_PORT') == PORT
if 'tunnel' in globals() and not KEEP:
    tunnel.kill()
if not KEEP:
    tunnel = subprocess.Popen(['/content/cloudflared', 'tunnel', '--url', f'http://localhost:{PORT}', '--no-autoupdate'],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    TUNNEL_PORT = PORT
LOG, t0 = [], time.time()
if not KEEP:
    URL = None
while not KEEP and time.time() - t0 < 90:
    line = tunnel.stdout.readline()
    if not line:
        if tunnel.poll() is not None:
            break
        continue
    LOG.append(line)
    m = re.search(r'https://[a-z0-9-]+\.trycloudflare\.com', line)
    if m:
        URL = m.group(0); break
if not KEEP:
    threading.Thread(target=lambda: [None for _ in tunnel.stdout], daemon=True).start()   # keep reading the log so it never blocks
import requests
print('Local check:', requests.get(f'http://localhost:{PORT}/health', timeout=10).json().get('ok'))
print('=' * 70)
if URL:
    print('ML service is running' + (' (same address as before, nothing to change)' if KEEP else '') + '. Put this line in backend/.env :')
    print(f'ML_URL={URL}')
else:
    print('The public address could not be created. Last lines from the tunnel:')
    print(''.join(LOG[-25:]))
print('=' * 70)

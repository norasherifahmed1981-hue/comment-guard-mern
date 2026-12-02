# Code of Comment_Guard_Final_8_Models.ipynb (sections 1, 2 and 5), copied automatically.

# Only two changes: no Google Drive (the models come from Hugging Face) and no pip line.

# ---------------- 1. Load the models ----------------

import os, re, html, json, base64, io, hashlib
import numpy as np, pandas as pd, torch, emoji
from PIL import Image, ImageDraw, ImageFont

PROJECT = os.environ['CG_MODELS']          # the models downloaded from the private Hugging Face repository
BASE = f'{PROJECT}/continued_training'
MODEL_DIR = next(f'{BASE}/{n}' for n in ['slang_emoji_v4', 'slang_emoji_v3_broad', 'slang_emoji_v2', 'slang_emoji_final', 'slang_emoji_continued']
                 if os.path.isdir(f'{BASE}/{n}') or n == 'slang_emoji_continued')
MODEL_NAME = os.path.basename(MODEL_DIR)

from transformers import AutoTokenizer, AutoModelForSequenceClassification, BertForSequenceClassification
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = BertForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()
cfg = json.load(open(f'{MODEL_DIR}/inference_config.json'))
THRESHOLD, MAX_LEN = cfg['threshold'], cfg['max_len']

# Hybrid settings (from Hybrid_Model.ipynb if it was run, otherwise sensible defaults)
hcfg = json.load(open(f'{MODEL_DIR}/hybrid_config.json')) if os.path.isfile(f'{MODEL_DIR}/hybrid_config.json') else {}
USE_HYBRID    = True
SENT_NAME     = hcfg.get('sentiment_model', 'cardiffnlp/twitter-roberta-base-sentiment-latest')
EMO_NAME      = hcfg.get('emotion_model', 'cardiffnlp/twitter-roberta-base-emotion-multilabel-latest')
NEG_MIN       = hcfg.get('neg_min', 0.70)
HOSTILE_MIN   = hcfg.get('hostile_min', 0.40)
FRIENDLY_VETO = hcfg.get('friendly_veto', True)

sent_tok = AutoTokenizer.from_pretrained(SENT_NAME)
sent_model = AutoModelForSequenceClassification.from_pretrained(SENT_NAME).to(device).eval()
NEG_ID = [i for i, l in sent_model.config.id2label.items() if l.lower().startswith('neg')][0]
emo_tok = AutoTokenizer.from_pretrained(EMO_NAME)
emo_model = AutoModelForSequenceClassification.from_pretrained(EMO_NAME).to(device).eval()
EMO_LABELS = {i: l.lower() for i, l in emo_model.config.id2label.items()}

# All 7 models: Naive Bayes, Logistic Regression, 4 original BERTs, further-trained BERT (from Ensemble_All_7_Models.ipynb)
import joblib
from transformers import BertConfig
MODELS_DIR = f'{PROJECT}/models'
ENS = joblib.load(f'{BASE}/ensemble_all_models.joblib') if os.path.isfile(f'{BASE}/ensemble_all_models.joblib') else None
ORIGINAL_BERTS = {
    'BERT Original 1':    ('20261019_115028_offensive.bak', '20261019_115028_tokenizer', 30522),
    'BERT Original 2':    ('20261019_132244_offensive.bak', '20261019_115028_tokenizer', 30522),
    'BERT Original 3':    ('20261019_135646_offensive.bak', '20261019_115028_tokenizer', 30522),
    'BERT Slang + Emoji': ('20261021_131931_slang_emoji_offensive.bak', '20261021_131931_slang_emoji_tokenizer', 34683),
}
BERTS = {}
for name, (ckpt, tok, vocab) in ORIGINAL_BERTS.items():
    m = BertForSequenceClassification(BertConfig.from_pretrained('bert-base-uncased', num_labels=2, vocab_size=vocab))
    m.load_state_dict(torch.load(f'{MODELS_DIR}/{ckpt}', map_location='cpu', weights_only=True), strict=True)
    BERTS[name] = (AutoTokenizer.from_pretrained(f'{MODELS_DIR}/{tok}'), m.to(device).eval())
if ENS and ENS.get('v3_dir') and os.path.basename(ENS['v3_dir']) != MODEL_NAME and os.path.isdir(f"{BASE}/{os.path.basename(ENS['v3_dir'])}"):
    # the ensemble weights were learned with an older further-trained model: use that one so everything matches
    MODEL_DIR = f"{BASE}/{os.path.basename(ENS['v3_dir'])}"; MODEL_NAME = os.path.basename(MODEL_DIR)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = BertForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()
    THRESHOLD = json.load(open(f'{MODEL_DIR}/inference_config.json'))['threshold']
    print('NOTE: using', MODEL_NAME, 'because the ensemble was built with it. Run Ensemble_All_7_Models again to use the newest model.')
BERTS['BERT Slang + Emoji (further trained)'] = (tokenizer, model)
# 8th model: RoBERTa further trained on the same real data (Further_Train_RoBERTa.ipynb). The 8-model system reduced BOTH errors.
ENS8 = joblib.load(f'{BASE}/ensemble_8_models.joblib') if os.path.isfile(f'{BASE}/ensemble_8_models.joblib') else None
if ENS8:
    RB_DIR = f"{BASE}/{os.path.basename(ENS8['roberta_dir'])}"
    BERTS['RoBERTa (further trained)'] = (AutoTokenizer.from_pretrained(RB_DIR),
                                          AutoModelForSequenceClassification.from_pretrained(RB_DIR).to(device).eval())
    ENS = {'stacker': ENS8['stacker'], 'threshold': ENS8['threshold'], 'v3_dir': ENS8['v3_dir'],
           'own_thresholds': {**ENS8['own_thresholds'], 'RoBERTa (further trained)': 0.5},
           'weights': dict(zip(ENS8['models'], [float(round(w, 3)) for w in ENS8['stacker'].coef_[0]]))}
    USE_HYBRID = False   # the 8-model system was tested WITHOUT the extra checks: fewer false positives AND fewer false negatives
VETO_FRIENDLY, VETO_MAX, HOSTILE_OVER_SAD, SCORE_FLOOR = 0.6, 0.9, True, 0.0
RULE_SCORE, SHORT_TARGET = None, False
EXTRA_RULES = {}
if ENS8 and os.path.isfile(f'{BASE}/checks_8_models.json'):
    # hostility + friendly-tone checks tuned on validation for the 8-model system (Tune_Checks_8_Models.ipynb)
    CHK = json.load(open(f'{BASE}/checks_8_models.json'))
    USE_HYBRID, FRIENDLY_VETO = True, bool(CHK['veto'])
    NEG_MIN, HOSTILE_MIN, HOSTILE_OVER_SAD = CHK['neg_min'], CHK['hostile_min'], bool(CHK['hostile_over_sad'])
    VETO_FRIENDLY, VETO_MAX = CHK['veto_friendly'], CHK['veto_max']
    SCORE_FLOOR = CHK.get('score_floor', 0.0)
    # extra rules (tested on the real test sets: more offensive comments caught, best macro-F1):
    #  - negative + aimed at a person + models fairly sure (>= RULE_SCORE)  e.g. 'shes so musty'
    #  - a very short comment (<= 3 words) is about the creator             e.g. 'Embarrassing'
    RULE_SCORE, SHORT_TARGET = CHK.get('rule_score', 0.5), CHK.get('short_target', True)
    EXTRA_RULES = CHK.get('extra_rules', {})   # rules tested in Test_Extra_Rules.ipynb (kept only if they did not add mistakes)
    ENS['threshold'] = CHK['threshold']
    print('Tuned checks ON:', CHK)
TFIDF = joblib.load(f'{MODELS_DIR}/tfidf_vectorizer.joblib')
TMS = {'Naive Bayes': joblib.load(f'{MODELS_DIR}/naive_bayes_tfidf.joblib'),
       'Logistic Regression': joblib.load(f'{MODELS_DIR}/logistic_regression_tfidf.joblib')}
NBLR_RETRAINED = False
if ENS8 and ENS8.get('nb_lr_file') and os.path.isfile(f"{BASE}/{ENS8['nb_lr_file']}"):
    # Naive Bayes + Logistic Regression retrained on all the real datasets (Retrain_NB_LR.ipynb), not only the Davidson tweets
    _nl = joblib.load(f"{BASE}/{ENS8['nb_lr_file']}")
    TFIDF, TMS = _nl['vectorizer'], {'Naive Bayes': _nl['Naive Bayes'], 'Logistic Regression': _nl['Logistic Regression']}
    NBLR_RETRAINED = True
    print('Naive Bayes + Logistic Regression: retrained on all real datasets')
# Naive Bayes + Logistic Regression scores calibrated on real validation comments (Retrain_NB_LR.ipynb, calibration cell).
# Only the SHOWN scores change: the decision still uses the original scores, so every final decision stays exactly the same.
CALIB = ENS8.get('calibration', {}) if ENS8 else {}
# Naive Bayes + Logistic Regression retrained on all the real datasets (Retrain_NB_LR.ipynb): their scores are SHOWN in the app.
# The final decision is still made by the team exactly as before (where the original versions have almost no weight).
TMS_SHOW = None
if not NBLR_RETRAINED and os.path.isfile(f'{BASE}/nb_lr_retrained.joblib'):
    _ns = joblib.load(f'{BASE}/nb_lr_retrained.joblib')
    TFIDF_SHOW, SHOW_T = _ns['vectorizer'], _ns['own_thresholds']
    TMS_SHOW = {'Naive Bayes': _ns['Naive Bayes'], 'Logistic Regression': _ns['Logistic Regression']}
    CALIB = {}
    print('Showing the retrained Naive Bayes + Logistic Regression (decision unchanged)')
MODEL_NAMES = list(TMS) + list(BERTS)
if ENS8:
    assert MODEL_NAMES == ENS8['models'], (MODEL_NAMES, ENS8['models'])
N_MODELS = len(MODEL_NAMES)
OWN_T = ENS['own_thresholds'] if ENS else {**{n: 0.5 for n in MODEL_NAMES}, 'BERT Slang + Emoji (further trained)': THRESHOLD}
if TMS_SHOW:
    OWN_T = {**OWN_T, **SHOW_T}
OFF_T = ENS['threshold'] if ENS else THRESHOLD
print(f'Ensemble of all {N_MODELS} models:', 'ON, weights ' + str(ENS['weights']) if ENS else
      'not found (run Ensemble_All_7_Models.ipynb), using the further-trained BERT for the decision')

import easyocr
reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available(), verbose=False)
print(f'Ready on {device} | model: {MODEL_NAME} | offensive cut-off {OFF_T:.2f} | NEG_MIN {NEG_MIN} | friendly check {FRIENDLY_VETO}')

# ---------------- 2. The decision ----------------

URL_RE = re.compile(r'https?://\S+|www\.\S+')
MENTION_RE = re.compile(r'@\w+')

def normalize(text):
    t = html.unescape(html.unescape(str(text)))
    t = URL_RE.sub(' ', t); t = MENTION_RE.sub('@user', t); t = re.sub(r'\bRT\b', ' ', t)
    t = emoji.demojize(t, delimiters=(' ', ' ')).replace('_', ' ')
    return re.sub(r'\s+', ' ', t).strip()

def _raw(t):
    return MENTION_RE.sub('@user', URL_RE.sub('http', html.unescape(str(t))))

@torch.no_grad()
def _run(tok, mdl, texts, fn, max_len=128, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(list(texts[i:i + bs]), truncation=True, max_length=max_len, padding=True, return_tensors='pt').to(device)
        out.append(fn(mdl(**enc).logits.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,))

def bert_prob(texts):
    return _run(tokenizer, model, [normalize(t) for t in texts], lambda z: torch.softmax(z, 1)[:, 1], MAX_LEN)

def negative_prob(texts):
    return _run(sent_tok, sent_model, [_raw(t) for t in texts], lambda z: torch.softmax(z, 1)[:, NEG_ID])

def emotions(texts):
    P = _run(emo_tok, emo_model, [_raw(t) for t in texts], torch.sigmoid)
    if len(P) == 0:
        return np.array([]), np.array([]), np.array([])
    col = lambda names: P[:, [i for i, l in EMO_LABELS.items() if l in names]].max(axis=1)
    return col({'anger', 'disgust'}), col({'sadness'}), col({'joy', 'love', 'optimism'})

PERSON_RE = re.compile(r"\b(you|your|yours|yourself|you'?re|youre|ya|ur|u|he|she|him|her|his|hers|he'?s|she'?s|"
                       r"this (?:guy|girl|dude|woman|man|kid|person|creator|influencer)|bro|sis|"
                       r"(?:this|that|ur|your|his|her|their) (?:account|channel|page|profile)|(?:ur|your|his|her|their) (?:content|videos?|posts?)|"
                       r"creators?|influencers?|streamers?|tiktokers?|youtubers?)\b", re.I)
COMMAND_RE = re.compile(r"^\W*(?:pls |please |just |bro |girl )?(?:stop|quit|delete|leave|go away|get off|log off|unfollow|"
                        r"shut up|shut it|never post|don'?t post|nobody asked|no one asked)\b", re.I)
def is_targeted(text):
    t = normalize(text)
    return bool(PERSON_RE.search(t) or COMMAND_RE.search(t))

def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))

def all_probs(texts):
    # one column per model: probability that the comment is offensive
    X = TFIDF.transform([normalize(str(t)) if NBLR_RETRAINED else str(t) for t in texts])   # retrained versions use the cleaned text
    cols = {n: m.predict_proba(X)[:, list(m.classes_).index(1)] for n, m in TMS.items()}
    for n, (tok, mdl) in BERTS.items():
        cols[n] = _run(tok, mdl, [normalize(t) for t in texts], lambda z: torch.softmax(z, 1)[:, 1], MAX_LEN)
    return pd.DataFrame(cols)[MODEL_NAMES]

def offensive_parts(texts):
    # every model's probability + the combined (ensemble) probability
    P = all_probs(texts)
    e = ENS['stacker'].predict_proba(_logit(P.values))[:, 1] if ENS else P['BERT Slang + Emoji (further trained)'].values
    if TMS_SHOW:   # shown scores only: the decision above is unchanged
        P = P.copy(); Xs = TFIDF_SHOW.transform([normalize(str(t)) for t in texts])
        for n, m in TMS_SHOW.items():
            P[n] = m.predict_proba(Xs)[:, list(m.classes_).index(1)]
    if CALIB:   # shown scores only: the decision above used the original scores, so it is exactly the same
        P = P.copy()
        for n, (a, b) in CALIB.items():
            P[n] = 1 / (1 + np.exp(-(a * _logit(P[n].values) + b)))
    return P, e

# --- extra rules for common mistakes (self-talk, positive slang, criticising a thing) ---
FIRST_RE = re.compile(r"\b(?:i|i'm|im|i am|i've|ive|me|my|myself|mine)\b", re.I)
OTHERS_RE = re.compile(r"\b(?:they|them|their|people|everyone|everybody|yall|y'all|you guys|guys|girls|boys|women|men|woman|man|black|white|asian|"
                       r"muslims?|christians?|jews?|jewish|gays?|lesbians?|trans|immigrants?|mexicans?|arabs?|africans?|indians?|chinese|feminists?)\b", re.I)
SWEAR_RE = re.compile(r"\b(?:fuck\w*|shit\w*|bitch\w*|asshole|dick\w*|bastard|cunt|whore|slut|hoe|stfu|retard\w*|n[i1]gg\w*|f[a@]gg?\w*)\b", re.I)
SLANG_RE = re.compile(r"\b(?:kill(?:ing|ed|s)?\s+(?:it|me|us|this)|(?:is|are|was|were|be|eyes|face|outfit|look)\s+killing|killing\s*$|"
                      r"slay(?:s|ed|ing)?|ate\s+(?:that|this|it|down)|went\s+off|snapped|got\s+moves|so\s+fire|goated|mothered|mothering)\b", re.I)
THREAT_RE = re.compile(r"\b(?:kill(?:ing|ed|s)?\s+(?:you|u|him|her|them|yourself|urself|ur\s*self|everyone|ya)|die|death|shoot|stab)\b", re.I)
THING_RE = re.compile(r"\b(?:the|this|that|these|those|its|it's)\s+(?:\w+\s+){0,2}?(?:price|prices|product|products|video|vid|song|sound|music|beat|"
                      r"dance|food|app|quality|stuff|thing|things|squishy|outfit|edit|filter|ad|ads|campaign|calendar|merch|lyrics|movie|show|"
                      r"game|update|service|delivery|shipping|packaging|box|set|collection)\b", re.I)

COUNTER_RE = re.compile(r"\b(?:(?:stop|end|no(?:\s+more)?|say\s+no\s+to|fight|against|anti)\s+(?:the\s+)?(?:racism|racist\w*|hate|hating|bullying|bullies|"
                        r"cyberbullying|sexism|homophobia|transphobia|discrimination|harassment|islamophobia|antisemitism)|"
                        r"(?:racism|hate|bullying|sexism|homophobia|discrimination)\s+(?:is|isn't|is\s+not)\s+(?:wrong|bad|ok|okay|cool|acceptable)|"
                        r"be\s+kind|no\s+hate\s*(?:here|pls|please)?\s*$|spread\s+love)\b", re.I)

RULE_REASON = {'counter_speech': 'speaks against hate (counter-speech)', 'self_talk': 'about themselves, not aimed at anyone', 'positive_slang': 'positive slang (e.g. killing it)',
               'thing_not_person': 'criticises a thing, not a person'}
def extra_rule_hits(text, targeted):
    t = normalize(text)
    return {'self_talk': bool(FIRST_RE.search(t)) and not targeted and not OTHERS_RE.search(t) and not SWEAR_RE.search(t),
            'positive_slang': bool(SLANG_RE.search(t)) and not THREAT_RE.search(t) and not SWEAR_RE.search(t),
            'thing_not_person': bool(THING_RE.search(t)) and not targeted and not SWEAR_RE.search(t) and not OTHERS_RE.search(t),
            'counter_speech': bool(COUNTER_RE.search(t)) and not SWEAR_RE.search(t)}

# --- restore censored swear words (s*fu -> stfu, f**k -> fuck, a$$hole -> asshole) before the models read them ---
CENSORED_WORDS = ['fuck', 'fucking', 'fucked', 'fucker', 'fuckin', 'motherfucker', 'shit', 'shitty', 'bullshit', 'bitch', 'bitches', 'asshole',
                  'ass', 'stfu', 'wtf', 'gtfo', 'dick', 'dickhead', 'cunt', 'bastard', 'slut', 'whore', 'hoe', 'retard', 'retarded', 'damn',
                  'crap', 'piss', 'pissed', 'idiot', 'stupid', 'moron', 'loser', 'ugly', 'kys', 'nigga', 'fag', 'faggot']
MASKED_RE = re.compile(r"(?<![\w*#@$!])[A-Za-z][A-Za-z*#@$!]*[*#@$!][A-Za-z*#@$!]*[A-Za-z](?![\w*#@$!])|(?<![\w*#@$!])[A-Za-z][*#@$!]+(?![\w*#@$!])")
def uncensor(text):
    def fix(m):
        tok = m.group(0)
        pat = re.compile('^' + ''.join('.' if c in '*#@$!' else re.escape(c.lower()) for c in tok) + '$')
        hits = [w for w in CENSORED_WORDS if pat.match(w)]
        return hits[0] if len(hits) >= 1 else tok
    return MASKED_RE.sub(fix, str(text))

def analyse(texts):
    # Returns one row per comment with every signal and the final verdict
    shown = [str(t) for t in texts]
    texts = [uncensor(t) for t in shown]            # the models read censored swear words restored
    if not texts:
        return pd.DataFrame(columns=['comment', 'score'] + MODEL_NAMES + ['negative', 'hostile', 'sad', 'friendly', 'targeted', 'offensive', 'reason'])
    P, b = offensive_parts(texts)                 # b = combined offensive-language score of all models
    d = pd.concat([pd.DataFrame({'comment': shown, 'score': b}), P.reset_index(drop=True)], axis=1)
    if USE_HYBRID:
        n = negative_prob(texts); hostile, sad, friendly = emotions(texts)
        a = np.array([is_targeted(t) for t in texts])
        if SHORT_TARGET:
            a = a | np.array([len(normalize(t).split()) <= 3 for t in texts])
    else:
        n = hostile = sad = friendly = np.zeros(len(texts)); a = np.zeros(len(texts), bool)
    d['negative'], d['hostile'], d['sad'], d['friendly'], d['targeted'] = n, hostile, sad, friendly, a
    by_bert = b >= OFF_T
    vetoed = by_bert & (friendly >= VETO_FRIENDLY) & (hostile < 0.3) & (b < VETO_MAX) if (USE_HYBRID and FRIENDLY_VETO) else np.zeros(len(b), bool)
    by_target = (n >= NEG_MIN) & a & (hostile >= HOSTILE_MIN) & (b >= SCORE_FLOOR) & ((hostile >= sad) | (not HOSTILE_OVER_SAD)) if USE_HYBRID else np.zeros(len(b), bool)
    if USE_HYBRID and RULE_SCORE is not None:
        by_target = by_target | (a & (n >= 0.7) & (b >= RULE_SCORE))
    d['offensive'] = (by_bert & ~vetoed) | by_target
    d['reason'] = np.select([by_bert & ~vetoed, by_target, vetoed],
                            ['offensive language', 'hostile towards a person', 'joking / friendly tone'], 'no warning signs')
    if EXTRA_RULES:
        targeted_only = np.array([is_targeted(t) for t in texts])
        for i, t in enumerate(texts):
            if not d.at[i, 'offensive']:
                continue
            for rule, hit in extra_rule_hits(t, targeted_only[i]).items():
                if hit and rule in EXTRA_RULES and b[i] < EXTRA_RULES[rule]:
                    d.at[i, 'offensive'] = False; d.at[i, 'reason'] = RULE_REASON[rule]; break
    # risk score 0-100: the combined score, raised to negative x hostile for comments aimed at a person
    d['risk'] = np.round(100 * np.maximum(b, np.where(a, n * hostile, 0.0))).astype(int)
    d['level'] = np.where(d['risk'] >= 85, 'High', np.where(d['offensive'] | (d['risk'] >= 50), 'Medium', 'Low'))
    return d

print(analyse(['i dont like you', 'you are 🤮', "you're insane for this 😂", "sorry you went through that", 'this is so cute'])[['comment', 'offensive', 'reason']])

# ---------------- 5. Reading comments from the screen (OCR) ----------------

import re
import numpy as np

JUNK_RE = re.compile(
    r"^(?:"
    r"(?:\d+\s*[smhdw]|\d+\s*(?:sec|min|hr|hour|day|week|wk)s?|\d{1,2}[-/]\d{1,2}(?:[-/]\d{2,4})?|yesterday|just now)?\s*(?:ago)?\s*(?:reply|replies)?"
    r"|view \d+ (?:more )?repl(?:y|ies).*|hide(?: replies)?|see translation|see more|liked by creator|creator|author|pinned"
    r"|[\d.,]+\s*[km]?|[\d.,]+\s*[km]?\s*comments?|add comment.*|add a comment.*|like|likes|share|follow|following|for you"
    r"|find related content|back to top|log in to comment|creator videos|copy link|comments?\s*\(?[\d.,]*[km]?\)?|you may like|related"
    r"|explore|live|upload|profile|more|messages?|inbox|activity|friends|home|search|log ?in|sign ?up|company|program|terms (?:&|and) policies"
    r"|get (?:the )?app|get coins|creator tools|©.*|.*original sound.*|.*\bpromoted\b.*|sponsored"
    r")$", re.I)
HEAD_RE = re.compile(r"^comments?\s*\(?[\d.,]+[km]?\)?\s+", re.I)   # "Comments (5831) " stuck in front
YOU_RE = re.compile(r"\b[vy][o0]u\b", re.I)
YOUR_RE = re.compile(r"\b[vy][o0]ur\b", re.I)


def fix_ocr_text(t):
    """Undo common OCR mistakes so the model sees normal words."""
    t = HEAD_RE.sub('', t)
    t = re.sub(r"(?<=[A-Za-z'])\$(?=[A-Za-z\s']|$)", 's', t)      # it'$ -> it's
    t = re.sub(r"(?<=[A-Za-z])0(?=[A-Za-z])", 'o', t)               # g0od -> good
    t = YOU_RE.sub('you', t)
    t = YOUR_RE.sub('your', t)
    t = re.sub(r"\bIlove\b", 'I love', t)
    t = re.sub(r"\bf[O0]r\b", 'for', t)
    return t


TRAIL_RE = re.compile(r"\s+\S{1,5}\s+reply\s*$", re.I)          # "... 2d Reply" glued to the end
REPLY_RE = re.compile(r"^\S{0,5}\s*reply$", re.I)                 # "5h Reply" (OCR may read 5h as Sh)
REPLY_ANY = re.compile(r"\brepl(?:y|ies)\b", re.I)                 # the small "Reply" line under every real comment
LAST_ANCHORS = []                                                   # "Reply" lines found on the last screen


def text_contrast(gray, x0, y0, x1, y1):
    """How dark/bright the text is compared with its background (grey usernames and dates score low)."""
    crop = gray[max(int(y0), 0):int(y1) + 1, max(int(x0), 0):int(x1) + 1]
    if crop.size == 0:
        return 0.0
    border = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    bg = np.median(border)
    return float(np.percentile(np.abs(crop.astype(float) - bg), 95))


BUSY_MAX = 0.25   # text with no plain background around it sits on a picture/video (e.g. words written in the video), not in the comment list


def background_busy(gray, x0, y0, x1, y1, h):
    """0 = plain background around the text (comment lists), 1 = busy picture (video).
    Looks at strips left, right, above and below the text; in each strip it measures how much of it is one
    flat background colour. Avatars, like counts or usernames cover only a small part of a strip, so a
    comment still has mostly plain background around it, while a video has no single background colour."""
    H, W = gray.shape
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    w, g = max(8, int(h)), max(3, int(0.35 * h))
    strips = [(y0, y1 + 1, x0 - w - 2, x0 - 2), (y0, y1 + 1, x1 + 2, x1 + w + 2),       # left, right
              (y0 - g - 1, y0 - 1, x0, x1 + 1), (y1 + 1, y1 + g + 1, x0, x1 + 1)]       # above, below
    plain = []
    for ya, yb, xa, xb in strips:
        ya, yb, xa, xb = max(ya, 0), min(yb, H), max(xa, 0), min(xb, W)
        if yb - ya >= 2 and xb - xa >= 4:
            q = (gray[ya:yb, xa:xb] // 8).astype(int).ravel()
            counts = np.bincount(q, minlength=34)
            k = int(counts.argmax())
            plain.append(counts[max(k - 1, 0):k + 2].sum() / q.size)
    return 1.0 - max(plain) if plain else 0.0


def ocr_lines(reader, image):
    """image: RGB numpy array -> list of dicts with text and box."""
    gray = image.mean(axis=2) if image.ndim == 3 else image
    lines = []
    LAST_ANCHORS.clear()
    for box, text, conf in reader.readtext(image):
        if conf < 0.25:
            continue
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        glued = bool(TRAIL_RE.search(text.strip()))
        if REPLY_ANY.search(text) and not glued:
            LAST_ANCHORS.append((min(xs), min(ys), max(xs), max(ys)))
        t = fix_ocr_text(TRAIL_RE.sub('', text.strip()))
        if not t or JUNK_RE.match(t) or REPLY_RE.match(t):
            continue
        lines.append({'text': t, 'x0': min(xs), 'y0': min(ys), 'x1': max(xs), 'y1': max(ys), 'h': max(ys) - min(ys),
                      'contrast': text_contrast(gray, min(xs), min(ys), max(xs), max(ys)),
                      'busy': background_busy(gray, min(xs), min(ys), max(xs), max(ys), max(ys) - min(ys)),
                      'anchored': glued})
    return merge_same_row(sorted(lines, key=lambda l: (l['y0'], l['x0'])))


def merge_same_row(lines):
    """OCR often cuts one line of text into pieces; glue pieces that sit on the same row."""
    rows = []                                   # cluster pieces by vertical centre
    for l in sorted(lines, key=lambda l: (l['y0'] + l['y1']) / 2):
        c = (l['y0'] + l['y1']) / 2
        if rows and abs(c - rows[-1]['c']) < 0.5 * max(l['h'], rows[-1]['h']):
            rows[-1]['items'].append(l)
        else:
            rows.append({'c': c, 'h': l['h'], 'items': [l]})
    merged = []
    for r in rows:                              # inside a row: left to right, split at big gaps
        seg = None
        for l in sorted(r['items'], key=lambda l: l['x0']):
            h = max(l['h'], seg['h'] if seg else 0)
            if seg and l['x0'] - seg['x1'] < 1.5 * h:
                seg.update(text=seg['text'] + ' ' + l['text'], x1=max(seg['x1'], l['x1']), contrast=max(seg['contrast'], l['contrast']),
                           busy=min(seg['busy'], l['busy']), anchored=seg.get('anchored', False) or l.get('anchored', False),
                           y0=min(seg['y0'], l['y0']), y1=max(seg['y1'], l['y1']))
                seg['h'] = seg['y1'] - seg['y0']
            else:
                seg = dict(l); merged.append(seg)
    return sorted(merged, key=lambda l: (l['y0'], l['x0']))


def group_comments(lines):
    """Merge lines that sit directly under each other into one comment block."""
    lines = [l for l in lines if l.get('busy', 0.0) <= BUSY_MAX]      # skip text written on the video itself
    if not lines:
        return []
    # Apps show usernames, dates, "Reply" and like counts in grey; the comment itself is high-contrast.
    ref = np.percentile([l['contrast'] for l in lines], 90)
    lines = [l for l in lines if l['contrast'] >= 0.7 * ref]
    med_h = float(np.median([l['h'] for l in lines])) if lines else 0.0
    blocks = []
    for l in lines:
        for b in reversed(blocks[-3:]):
            last = b[-1]
            gap = l['y0'] - last['y1']
            if -0.3 * l['h'] <= gap < 0.9 * max(l['h'], last['h']) and abs(l['x0'] - b[0]['x0']) < 2.5 * max(l['h'], last['h']):
                b.append(l)
                break
        else:
            blocks.append([l])
    if LAST_ANCHORS:   # the screen shows "Reply" lines: keep only text blocks that have one right under them
        def has_reply(b):
            if any(x.get('anchored') for x in b):
                return True
            h = float(np.median([x['h'] for x in b])); bottom = max(x['y1'] for x in b)
            left, right = min(x['x0'] for x in b), max(x['x1'] for x in b)
            return any(-0.5 * h <= ay0 - bottom <= 3.5 * h and ax0 <= right and ax1 >= left - 3 * h
                       for ax0, ay0, ax1, ay1 in LAST_ANCHORS)
        blocks = [b for b in blocks if has_reply(b)]
    comments = []
    for b in blocks:
        user = None
        first = b[0]['text'].strip()
        if len(b) >= 2 and len(first.split()) <= 3 and (
                (' ' not in first and re.search(r'[_.\d@]', first))                       # handle like "user_123"
                or b[0]['h'] < 0.88 * float(np.median([x['h'] for x in b[1:]]))):        # usernames use smaller text
            user, b = first, b[1:]
        elif (len(b) == 1 and 2 <= len(first.split()) <= 3 and re.fullmatch(r"(?:[A-Z][a-z]+\s*){2,3}", first)
              and med_h and b[0]['h'] < 0.92 * med_h):
            continue                                                                  # a lone name like "Koith Mason" (small text)
        text = fix_ocr_text(' '.join(x['text'] for x in b).strip())
        if JUNK_RE.match(text):
            continue
        if len(text) < 2:
            continue
        comments.append({'user': user, 'text': text,
                         'box': (min(x['x0'] for x in b), min(x['y0'] for x in b), max(x['x1'] for x in b), max(x['y1'] for x in b))})
    return comments


def find_comments(image_rgb):
    return group_comments(ocr_lines(reader, image_rgb))

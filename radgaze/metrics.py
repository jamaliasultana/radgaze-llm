"""Report parsing / cleaning and evaluation metrics (BLEU, ROUGE-L, METEOR, CheXbert CE)."""

import re
import numpy as np
import pandas as pd
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge


# ====================================================================================================
# reports
# ====================================================================================================
# Report parsing / cleaning (R2Gen / R2GenGPT conventions) and sentence->region tagging.
# ---------------------------------------------------------------- MIMIC section parsing
_SECTION_RE = re.compile(r"\n\s*([A-Z][A-Z /&()-]{2,}):", re.M)


def mimic_sections(text):
    """Split a raw MIMIC-CXR free-text report into {SECTION_NAME: text}."""
    text = "\n" + text.replace("\r", "")
    secs, idx = {}, [(m.start(), m.end(), m.group(1).strip()) for m in _SECTION_RE.finditer(text)]
    for i, (s, e, name) in enumerate(idx):
        end = idx[i + 1][0] if i + 1 < len(idx) else len(text)
        secs[name] = " ".join(text[e:end].split())
    return secs


def mimic_findings(text):
    """FINDINGS section, falling back to IMPRESSION (R2GenGPT-style target)."""
    secs = mimic_sections(text)
    f = secs.get("FINDINGS", "").strip()
    if len(f) < 10:
        f = secs.get("IMPRESSION", "").strip()
    return f


# ---------------------------------------------------------------- R2Gen cleaners
def clean_report_mimic_cxr(report):
    report_cleaner = lambda t: t.replace('\n', ' ').replace('__', '_').replace('__', '_').replace('__', '_') \
        .replace('__', '_').replace('__', '_').replace('__', '_').replace('__', '_').replace('  ', ' ') \
        .replace('  ', ' ').replace('  ', ' ').replace('  ', ' ').replace('  ', ' ').replace('  ', ' ') \
        .replace('..', '.').replace('..', '.').replace('..', '.').replace('..', '.').replace('..', '.') \
        .replace('..', '.').replace('..', '.').replace('..', '.').replace('1. ', '').replace('. 2. ', '. ') \
        .replace('. 3. ', '. ').replace('. 4. ', '. ').replace('. 5. ', '. ').replace(' 2. ', '. ') \
        .replace(' 3. ', '. ').replace(' 4. ', '. ').replace(' 5. ', '. ').strip().lower().split('. ')
    sent_cleaner = lambda t: re.sub(r'[.,?;*!%^&_+():\-\[\]{}]', '', t.replace('"', '').replace('/', '')
                                    .replace('\\', '').replace("'", '').strip().lower())
    tokens = [sent_cleaner(s) for s in report_cleaner(report) if sent_cleaner(s) != '']
    return ' . '.join(tokens) + ' .'


def clean_report_iu_xray(report):
    report_cleaner = lambda t: t.replace('..', '.').replace('..', '.').replace('..', '.').replace('1. ', '') \
        .replace('. 2. ', '. ').replace('. 3. ', '. ').replace('. 4. ', '. ').replace('. 5. ', '. ') \
        .replace(' 2. ', '. ').replace(' 3. ', '. ').replace(' 4. ', '. ').replace(' 5. ', '. ') \
        .strip().lower().split('. ')
    sent_cleaner = lambda t: re.sub(r'[.,?;*!%^&_+():\-\[\]{}]', '', t.replace('"', '').replace('/', '')
                                    .replace('\\', '').replace("'", '').strip().lower())
    tokens = [sent_cleaner(s) for s in report_cleaner(report) if sent_cleaner(s) != '']
    return ' . '.join(tokens) + ' .'


def clean(report, dataset):
    return clean_report_iu_xray(report) if dataset == "iu" else clean_report_mimic_cxr(report)


def split_sentences(report):
    """Readable sentence split of a raw (uncleaned) findings paragraph."""
    report = re.sub(r"\s+", " ", report.replace("___", "")).strip()
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", report)
    return [s.strip() for s in sents if len(s.strip()) > 3]


# ---------------------------------------------------------------- sentence -> anatomical region tagging
# Keyword rules mapping report sentences to the 14 PSPNet regions (+ "Global" pool when untagged).
_RULES = [
    (r"\bleft (upper|lower|mid|middle)?\s*(lung|lobe|base|apex|hemithorax|lingula)|\blingula|\bleft (basilar|basal|apical|perihilar)", ["Left Lung"]),
    (r"\bright (upper|lower|mid|middle)?\s*(lung|lobe|base|apex|hemithorax)|\bright middle lobe|\bright (basilar|basal|apical|perihilar)", ["Right Lung"]),
    (r"\b(bilateral|both|lungs|bibasilar|bibasal|pulmonary|lung volumes|airspace|parenchym|interstitial|pneumothora|effusion|pleura|consolidation|opacit|atelecta|edema|vascular congestion)", ["Left Lung", "Right Lung"]),
    (r"\b(heart|cardiac|cardio|cardiomegaly|pericardial)", ["Heart"]),
    (r"\b(mediastin|cardiomediastinal|tracheal deviation)", ["Mediastinum"]),
    (r"\b(aort|aortic knob|tortuous)", ["Aorta"]),
    (r"\b(hil(a|u)r|hilum|hila)\b", ["Left Hilus Pulmonis", "Right Hilus Pulmonis"]),
    (r"\b(left hil)", ["Left Hilus Pulmonis"]),
    (r"\b(right hil)", ["Right Hilus Pulmonis"]),
    (r"\b(diaphragm|hemidiaphragm|costophrenic|subdiaphragmatic|free air)", ["Facies Diaphragmatica"]),
    (r"\b(spine|vertebra|thoracic spine|degenerative|kyphosis|scoliosis|osseous|bony|bones|fracture|rib)", ["Spine"]),
    (r"\b(left clavicle)", ["Left Clavicle"]),
    (r"\b(right clavicle)", ["Right Clavicle"]),
    (r"\bclavicle", ["Left Clavicle", "Right Clavicle"]),
    (r"\b(left (shoulder|scapula))", ["Left Scapula"]),
    (r"\b(right (shoulder|scapula))", ["Right Scapula"]),
    (r"\b(trachea|esophag|weasand|enteric tube|ng tube|nasogastric|ett|endotracheal)", ["Weasand"]),
]
_RULES = [(re.compile(p, re.I), r) for p, r in _RULES]


def tag_regions(sentence):
    """Return the list of PSPNet region names a sentence talks about (laterality-aware)."""
    s = sentence.lower()
    out = []
    lat_left, lat_right = re.search(r"\bleft\b", s), re.search(r"\bright\b", s)
    for pat, regs in _RULES:
        if pat.search(s):
            for r in regs:
                # bilateral lung rule: honour explicit laterality when only one side is mentioned
                if regs == ["Left Lung", "Right Lung"] and (bool(lat_left) ^ bool(lat_right)):
                    r = "Left Lung" if lat_left else "Right Lung"
                if r not in out:
                    out.append(r)
    return out or ["Global"]


# ====================================================================================================
# metrics
# ====================================================================================================
"""NLG metrics (R2GenGPT protocol: pycocoevalcap BLEU-1..4, ROUGE-L, METEOR on R2Gen-cleaned text) and
Clinical Efficacy metrics (CheXbert, 14 observations, uncertain->negative, micro-averaged P/R/F1)."""



def nlg_metrics(gts, res, dataset):
    """gts/res: lists of raw strings (aligned). Returns dict BLEU_1..4, ROUGE_L, METEOR."""
    G = {i: [clean(g, dataset)] for i, g in enumerate(gts)}
    R = {i: [clean(r, dataset) if r.strip() else "."] for i, r in enumerate(res)}
    out = {}
    b, _ = Bleu(4).compute_score(G, R, verbose=0)
    for i in range(4):
        out[f"BLEU_{i + 1}"] = b[i]
    out["ROUGE_L"], _ = Rouge().compute_score(G, R)
    try:
        out["METEOR"], _ = Meteor().compute_score(G, R)
    except Exception as e:  # java missing etc.
        print("METEOR failed:", e)
        out["METEOR"] = float("nan")
    return {k: float(v) for k, v in out.items()}


_CHEXBERT = None
TARGETS = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
           "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture",
           "Support Devices", "No Finding"]


def _chexbert():
    global _CHEXBERT
    if _CHEXBERT is None:
        from f1chexbert import F1CheXbert
        _CHEXBERT = F1CheXbert(device="cuda")
    return _CHEXBERT


def chexbert_raw(texts, bs=64):
    """Raw CheXbert classes per report: (n,14) with 0=blank, 1=positive, 2=negative, 3=uncertain."""
    import torch
    from f1chexbert.f1chexbert import generate_attention_masks, tokenize
    cb = _chexbert()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            chunk = [t if t.strip() else "." for t in texts[i:i + bs]]
            toks = tokenize(pd.Series(chunk), cb.tokenizer)
            L = max(len(t) for t in toks)
            batch = torch.LongTensor([list(t) + [0] * (L - len(t)) for t in toks])
            mask = generate_attention_masks(batch, [len(t) for t in toks], cb.device)
            logits = cb.model(batch.to(cb.device), mask)
            out.append(np.stack([l.argmax(1).cpu().numpy() for l in logits], 1))
    return np.concatenate(out)


def ce_metrics(gts, res):
    """CheXbert CE: 14 observations, positive=1 only (uncertain and blank -> negative), micro P/R/F1."""
    from sklearn.metrics import precision_recall_fscore_support
    yt = (chexbert_raw(list(gts)) == 1).astype(int)
    yp = (chexbert_raw(list(res)) == 1).astype(int)
    p, r, f, _ = precision_recall_fscore_support(yt, yp, average="micro", zero_division=0)
    mf = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)[2]
    return dict(CE_precision=float(p), CE_recall=float(r), CE_f1=float(f), CE_macro_f1=float(mf))

"""Retrieval.
  library : build (--stage sentences) or embed (--stage embed) the sentence/report library
  train   : finetune BiomedCLIP, embed the library, train the MLP scorer"""

import argparse
import os
import sys
from collections import defaultdict
import numpy as np
import pandas as pd
import json
import random
import re
import subprocess
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from radgaze import config as C
from radgaze.metrics import split_sentences, tag_regions
from radgaze import data as V
from radgaze.data import load_meta
from radgaze.retrieval import BiomedCLIP, ClinicalBERTConsensus, MLPScorer, SentenceLibrary


# ====================================================================================================
# build_library
# ====================================================================================================
def build_sentences(lib):
    src = pd.read_csv(os.path.join(C.DATA, "library", f"{lib}_reports.csv"))
    root = os.path.join(C.DATA, "library", lib)
    os.makedirs(root, exist_ok=True)
    src[["study_id"] + (["subject_id"] if "subject_id" in src else []) + ["findings"]].to_csv(
        f"{root}/reports.csv", index=False)
    freq, first = defaultdict(int), {}
    canon = {}
    for sid, rep in zip(src.study_id, src.findings):
        for s in split_sentences(str(rep)):
            k = " ".join(s.lower().split())
            freq[k] += 1
            if k not in canon:
                canon[k], first[k] = s, str(sid)
    rows = [dict(text=canon[k], freq=freq[k], src_study=first[k] if freq[k] == 1 else "", regions=tag_regions(canon[k]))
            for k in canon]
    df = pd.DataFrame(rows)
    df = df[df.text.str.len() < 400].reset_index(drop=True)
    df.to_parquet(f"{root}/sentences.parquet")
    print(f"[{lib}] {len(src)} reports -> {len(df)} unique sentences;"
          f" region coverage:\n{df.explode('regions').regions.value_counts()}")


def embed(lib, weights):
    from radgaze.retrieval import BiomedCLIP
    root = os.path.join(C.DATA, "library", lib)
    enc = BiomedCLIP(weights)
    s = pd.read_parquet(f"{root}/sentences.parquet")
    np.save(f"{root}/sentence_emb.npy", enc.texts(s.text.tolist(), context_length=96).astype(np.float16))
    r = pd.read_csv(f"{root}/reports.csv")
    np.save(f"{root}/report_emb.npy", enc.texts(r.findings.astype(str).tolist()).astype(np.float16))
    print(f"[{lib}] embedded {len(s)} sentences, {len(r)} reports")


# ====================================================================================================
# train_retrieval
# ====================================================================================================
# Step 6: train the image-to-text retrieval.
LIB = {"egd": "mimic", "iu": "iu"}
CTX = 96


def norm(t):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())


def make_pairs(ds, split, vam):
    """Pairs as metadata only (crops are rendered on the fly): ds, key, region, vam, text, crop id."""
    df = load_meta(ds)
    df = df[(df.split == split) & (df.findings.str.len() > 5)]
    pairs = []
    for r in tqdm(df.itertuples(), total=len(df), desc=f"pairs {ds}/{split}", mininterval=10):
        seen = set()
        for s in split_sentences(r.findings):
            for reg in tag_regions(s):
                k = (norm(s), reg)
                if k in seen:
                    continue
                seen.add(k)
                pairs.append(dict(ds=ds, key=r.key, region=reg, vam=vam, text=s, crop=f"{ds}/{r.key}/{reg}"))
    return pairs


class Crops(Dataset):
    """Renders the G-CXR region crop for each item (pairs or unique crops) and applies the CLIP preprocess."""
    def __init__(self, items, preprocess):
        self.items, self.pre = items, preprocess

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p = self.items[i]
        g = V.gcxr(V.load_img512(p["ds"], p["key"]), V.load_vam(p["ds"], p["key"], p["vam"]))
        if p["region"] != "Global":
            boxes = V.region_boxes(V.load_masks(p["ds"], p["key"]))
            if p["region"] in boxes:
                g = V.crop(g, boxes[p["region"]])
        return self.pre(V.to_pil(g).resize((224, 224))), i


@torch.no_grad()
def embed_crops(enc, items, bs=128):
    dl = DataLoader(Crops(items, enc.preprocess), bs, num_workers=12)
    out = []
    for x, _ in tqdm(dl, desc="embed crops", leave=False, mininterval=10):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(F.normalize(enc.model.encode_image(x.cuda()).float(), dim=-1).cpu())
    return torch.cat(out).numpy()


def queries(pairs):
    """Unique crops with their sets of true (normalised) sentences."""
    gt, first = defaultdict(set), {}
    for p in pairs:
        gt[p["crop"]].add(norm(p["text"]))
        first.setdefault(p["crop"], p)
    crops = list(first)
    return [first[c] for c in crops], [gt[c] for c in crops]


def pair_recall(enc, va):
    q, gts = queries(va)
    fi = embed_crops(enc, q)
    texts = sorted({norm(p["text"]): p["text"] for p in va}.items())
    ft = enc.texts([t for _, t in texts], context_length=CTX)
    keys = np.array([k for k, _ in texts])
    order = np.argsort(-(fi @ ft.T), 1)[:, :10]
    hits = np.array([[keys[j] in g for j in row] for row, g in zip(order, gts)])
    return [round(float(np.cumsum(hits, 1)[:, k - 1].clip(0, 1).mean()), 4) for k in (1, 5, 10)]


def finetune_clip(enc, tr, va, out, epochs, bs, lr):
    m = enc.model
    m.set_grad_checkpointing(True)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=0.1)
    dl = DataLoader(Crops(tr, enc.preprocess), bs, shuffle=True, num_workers=14, drop_last=True,
                    persistent_workers=True, prefetch_factor=4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(dl), pct_start=0.05)
    best = pair_recall(enc, va)
    print(f"[clip] init val pair R@1/5/10 = {best}", flush=True)
    torch.save(m.state_dict(), out)
    for ep in range(epochs):
        m.train()
        tl, n = 0, 0
        for x, idx in tqdm(dl, desc=f"clip ep{ep}", mininterval=30):
            b = [tr[i] for i in idx.tolist()]
            t = enc.tok([p["text"] for p in b], context_length=CTX).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fi = F.normalize(m.encode_image(x.cuda()).float(), dim=-1)
                ft = F.normalize(m.encode_text(t).float(), dim=-1)
                logits = m.logit_scale.exp() * fi @ ft.T
            crop = np.array([p["crop"] for p in b]); txt = np.array([norm(p["text"]) for p in b])
            pos = torch.tensor((crop[:, None] == crop[None]) | (txt[:, None] == txt[None]), device="cuda").float()
            loss = 0.5 * ((-(pos / pos.sum(1, keepdim=True)) * F.log_softmax(logits, 1)).sum(1).mean() +
                          (-(pos.T / pos.T.sum(1, keepdim=True)) * F.log_softmax(logits.T, 1)).sum(1).mean())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            with torch.no_grad():
                m.logit_scale.clamp_(0, 4.6052)
            tl += loss.item(); n += 1
        m.eval()
        r = pair_recall(enc, va)
        print(f"[clip] ep{ep} loss={tl / n:.4f} val pair R@1/5/10={r}", flush=True)
        if r[1] >= best[1]:
            best = r
            torch.save(m.state_dict(), out)
    m.eval()
    return best


def hard_negatives(lib, fi, items, gts, n_hard, n_rand, rng):
    """3 FAISS neighbours (same region pool) that are not true sentences of the crop + 3 random from the pool."""
    neg = [None] * len(items)
    by_reg = defaultdict(list)
    for i, p in enumerate(items):
        by_reg[p["region"] if p["region"] in lib.index else "Global"].append(i)
    for reg, ids in by_reg.items():
        ix, pool = lib.index[reg]
        _, I = ix.search(lib.aug_q(fi[ids]), 30)
        for i, row in zip(ids, I):
            cand = [pool[j] for j in row if norm(lib.df.text.iloc[pool[j]]) not in gts[i]]
            neg[i] = cand[:n_hard] + list(rng.choice(pool, n_rand))
    return np.array(neg)


def train_mlp(enc, lib, tr, va, out, epochs=10, n_hard=3, n_rand=3, max_pairs=150000):
    rng = np.random.default_rng(0)
    if len(tr) > max_pairs:
        tr = [tr[i] for i in rng.choice(len(tr), max_pairs, replace=False)]

    def build(pairs):
        gt = defaultdict(set)
        for p in pairs:
            gt[p["crop"]].add(norm(p["text"]))
        fi = embed_crops(enc, pairs)
        fpos = enc.texts([p["text"] for p in pairs], context_length=CTX)
        lpos = np.array([logf.get(norm(p["text"]), 0.0) for p in pairs], np.float32)
        neg = hard_negatives(lib, fi, pairs, [gt[p["crop"]] for p in pairs], n_hard, n_rand, rng)
        return (torch.from_numpy(fi), torch.from_numpy(fpos), torch.from_numpy(lib.emb[neg]),
                torch.from_numpy(lpos), torch.from_numpy(lib.logf[neg]))

    logf = {}
    for t, l in zip(lib.df.text, lib.logf):
        logf[norm(t)] = max(logf.get(norm(t), 0.0), float(l))

    Xtr, Xva = build(tr), build(va)
    mlp = MLPScorer(Xtr[0].shape[1]).cuda()
    opt = torch.optim.AdamW(mlp.parameters(), 1e-3, weight_decay=1e-4)
    best = 1e9

    def run(X, train):
        fi, fp, fn, lp, ln = X
        idx = torch.randperm(len(fi)) if train else torch.arange(len(fi))
        tot = 0
        for i in range(0, len(fi), 512):
            j = idx[i:i + 512]
            a, b, c = fi[j].cuda().float(), fp[j].cuda().float(), fn[j].cuda().float()
            pos = mlp(a, b, lp[j].cuda())
            neg = mlp(a.unsqueeze(1).expand_as(c), c, ln[j].cuda())
            loss = F.binary_cross_entropy_with_logits(pos, torch.ones_like(pos)) + \
                F.binary_cross_entropy_with_logits(neg, torch.zeros_like(neg))
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(j)
        return tot / len(fi)

    for ep in range(epochs):
        mlp.train(); tl = run(Xtr, True)
        mlp.eval()
        with torch.no_grad():
            vl = run(Xva, False)
        print(f"[mlp] ep{ep} train={tl:.4f} val={vl:.4f}", flush=True)
        if vl < best:
            best = vl
            torch.save(mlp.state_dict(), out)
    mlp.load_state_dict(torch.load(out))
    return mlp.eval()


@torch.no_grad()
def library_recall(enc, lib, mlp, va):
    """Retrieval over the full reference library exactly as in step 7: region-pool FAISS top-100 -> MLP top-5 ->
    ClinicalBERT consensus. A hit = any of the crop's true sentences (normalised text match)."""
    q, gts = queries(va)
    fi = embed_crops(enc, q)
    cons = ClinicalBERTConsensus()
    fa, ml, cb = [], [], []
    for p, f, g in tqdm(list(zip(q, fi, gts)), desc="library recall", mininterval=10):
        cand = lib.search(p["region"], f, k=100)
        texts = [norm(lib.df.text.iloc[c]) for c in cand]
        fa.append(([t in g for t in texts[:10]] + [False] * 10)[:10])   # small IU pools can hold < 10
        s = mlp(torch.from_numpy(f).cuda()[None].expand(len(cand), -1), torch.from_numpy(lib.emb[cand]).cuda(),
                torch.from_numpy(lib.logf[cand]).cuda())
        top = cand[torch.argsort(s, descending=True)[:5].cpu().numpy()]
        ml.append(any(norm(lib.df.text.iloc[c]) in g for c in top))
        t5 = [lib.df.text.iloc[c] for c in top]
        cb.append(norm(t5[cons.choose(t5)]) in g)
    fa = np.cumsum(np.array(fa), 1).clip(0, 1)
    return dict(library_R1=float(fa[:, 0].mean()), library_R5=float(fa[:, 4].mean()),
                library_R10=float(fa[:, 9].mean()), pipeline_mlp_hit5=float(np.mean(ml)),
                pipeline_final_hit1=float(np.mean(cb)), n_queries=len(q))


def train_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", choices=["egd", "iu"], required=True)
    ap.add_argument("--extra", nargs="*", default=None, help="extra training datasets (default: mimx for egd)")
    ap.add_argument("--init", default=None, help="initial BiomedCLIP weights")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--skip_clip", action="store_true", help="reuse saved biomedclip.pt (re-embed + MLP only)")
    a = ap.parse_args()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    extra = a.extra if a.extra is not None else (["mimx"] if a.ds == "egd" else [])
    epochs = a.epochs or (3 if extra else 5)
    od = os.path.join(C.OUT, f"retrieval_{a.ds}")
    os.makedirs(od, exist_ok=True)
    tr = make_pairs(a.ds, "train", "gaze" if a.ds == "egd" else "gradcam")
    for e in extra:
        tr += make_pairs(e, "train", "gradcam")
    va = make_pairs(a.ds, "val", "gradcam")
    print(f"pairs train={len(tr)} (crops {len({p['crop'] for p in tr})}) val={len(va)} "
          f"(crops {len({p['crop'] for p in va})}) extra={extra}", flush=True)
    w = f"{od}/biomedclip.pt"
    res = dict(args=vars(a), n_train_pairs=len(tr), n_val_pairs=len(va))
    if not a.skip_clip:
        enc = BiomedCLIP(a.init)
        res["clip_best_pair_recall"] = finetune_clip(enc, tr, va, w, epochs, a.bs, a.lr)
        del enc
        torch.cuda.empty_cache()
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "retrieval.py"), "library", "--stage", "embed",
                    "--lib", LIB[a.ds], "--weights", w], check=True)
    enc = BiomedCLIP(w)
    res["val_pair_recall"] = pair_recall(enc, va)
    lib = SentenceLibrary(os.path.join(C.DATA, "library", LIB[a.ds]), beta=C.FREQ_PRIOR[a.ds])
    mlp = train_mlp(enc, lib, tr, va, f"{od}/mlp.pt")
    res.update(library_recall(enc, lib, mlp, va))
    print("RESULT", json.dumps(res), flush=True)
    json.dump(res, open(f"{od}/results.json", "w"), indent=1)


def library_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sentences", "embed"], required=True)
    ap.add_argument("--lib", choices=["mimic", "iu"], required=True)
    ap.add_argument("--weights", default=None)
    a = ap.parse_args()
    build_sentences(a.lib) if a.stage == "sentences" else embed(a.lib, a.weights)


STAGES = {"library": library_main, "train": train_main}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        sys.exit(f"usage: python {sys.argv[0]} {{library|train}} [options]")
    STAGES[sys.argv.pop(1)]()

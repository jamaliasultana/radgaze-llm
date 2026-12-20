import os
import faiss
import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from torch.utils.data import DataLoader, Dataset
from . import config as C
from .data import load_meta
from . import data as V


# ====================================================================================================
# retrieval
# ====================================================================================================
class BiomedCLIP:
    def __init__(self, weights=None, device="cuda"):
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(C.BIOMEDCLIP)
        self.tok = open_clip.get_tokenizer(C.BIOMEDCLIP)
        if weights:
            self.model.load_state_dict(torch.load(weights, map_location="cpu"))
        self.model.to(device).eval()
        self.dev = device

    @torch.no_grad()
    def images(self, pils, bs=64):
        out = []
        for i in range(0, len(pils), bs):
            x = torch.stack([self.preprocess(p) for p in pils[i:i + bs]]).to(self.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(F.normalize(self.model.encode_image(x).float(), dim=-1).cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def texts(self, texts, bs=256, context_length=256):
        out = []
        for i in range(0, len(texts), bs):
            t = self.tok(list(texts[i:i + bs]), context_length=context_length).to(self.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(F.normalize(self.model.encode_text(t).float(), dim=-1).cpu())
        return torch.cat(out).numpy()


class MLPScorer(nn.Module):
    """S(f_I, f_T, log freq) = MLP([f_I, f_T, f_I * f_T, log(freq)/10]) -> logit."""
    def __init__(self, d=512, h=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * d + 1, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, h // 2), nn.GELU(),
                                 nn.Linear(h // 2, 1))

    def forward(self, fi, ft, lf):
        return self.net(torch.cat([fi, ft, fi * ft, lf.unsqueeze(-1) / 10], -1)).squeeze(-1)


class ClinicalBERTConsensus:
    """Chooses T_final among top-k candidates: the one with highest mean cosine similarity to the others."""
    def __init__(self, device="cuda"):
        self.tok = AutoTokenizer.from_pretrained(C.CLINICALBERT)
        self.model = AutoModel.from_pretrained(C.CLINICALBERT).to(device).eval()
        self.dev = device
        self.cache = {}

    @torch.no_grad()
    def embed(self, texts):
        miss = [t for t in texts if t not in self.cache]
        if miss:
            b = self.tok(miss, padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.dev)
            h = self.model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1)
            e = F.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu().numpy()
            for t, v in zip(miss, e):
                self.cache[t] = v
        return np.stack([self.cache[t] for t in texts])

    def rank(self, cands):
        """Candidates ordered by mean ClinicalBERT cosine similarity to the others (consensus first)."""
        if len(cands) == 1:
            return [0]
        e = self.embed(cands)
        s = e @ e.T
        np.fill_diagonal(s, 0)
        return [int(i) for i in np.argsort(-s.sum(1))]

    def choose(self, cands):
        if len(cands) == 1:
            return 0
        e = self.embed(cands)
        s = e @ e.T
        np.fill_diagonal(s, 0)
        return int(s.sum(1).argmax())


class SentenceLibrary:
    """Region-tagged unique sentences from a reference report library, with per-region FAISS (inner product) indices."""
    def __init__(self, root, beta=0.0):
        self.df = pd.read_parquet(os.path.join(root, "sentences.parquet"))
        self.emb = np.load(os.path.join(root, "sentence_emb.npy")).astype(np.float32)
        self.logf = np.log(self.df.freq.values.astype(np.float32))
        self.beta = beta
        # IP over [emb, beta*logf] . [q, 1] = cos + beta*log(freq)
        aug = np.concatenate([self.emb, beta * self.logf[:, None]], 1).astype(np.float32)
        self.index = {}
        for reg in C.REGIONS + ["Global"]:
            ids = np.where(self.df.regions.apply(lambda rs: reg in rs))[0]
            if len(ids) == 0:
                continue
            ix = faiss.IndexFlatIP(aug.shape[1])
            ix.add(aug[ids])
            self.index[reg] = (ix, ids)

    def search(self, reg, q, k=100):
        if reg not in self.index:
            reg = "Global"
        ix, ids = self.index[reg]
        D, I = ix.search(self.aug_q(q)[None], min(k, len(ids)))
        return ids[I[0]]

    @staticmethod
    def aug_q(q):
        return np.concatenate([q, np.ones(q.shape[:-1] + (1,), q.dtype)], -1).astype(np.float32)


class ReportLibrary:
    """Whole-report FAISS index used for RAG."""
    def __init__(self, root):
        self.df = pd.read_csv(os.path.join(root, "reports.csv"))
        self.emb = np.load(os.path.join(root, "report_emb.npy")).astype(np.float32)
        self.ix = faiss.IndexFlatIP(self.emb.shape[1])
        self.ix.add(self.emb)

    def search(self, q, k=3, exclude_subject=None, exclude_study=None):
        D, I = self.ix.search(q[None].astype(np.float32), k + 50)
        out = []
        for i in I[0]:
            r = self.df.iloc[i]
            if exclude_study is not None and str(r.study_id) == str(exclude_study):
                continue
            if exclude_subject is not None and "subject_id" in r and str(r.subject_id) == str(exclude_subject):
                continue
            out.append(r.findings)
            if len(out) == k:
                break
        return out


# ====================================================================================================
# knn
# ====================================================================================================
# Image-to-image nearest-neighbour retrieval.
DB = {"egd": [("mimx", None), ("egd", "train")], "iu": [("iu", "train")]}


class _Imgs(Dataset):
    def __init__(self, ds, keys, proc):
        self.ds, self.keys, self.proc = ds, keys, proc

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        return self.proc(images=V.to_pil(V.load_img512(self.ds, self.keys[i])), return_tensors="pt")["pixel_values"][0]


def raddino_embeddings(ds, feat="cls"):
    if feat != "cls":  # gaze-weighted pooling (scripts/14_gaze_predictor.py pool); 'cls+gaze' = concat
        g = np.load(os.path.join(C.ds_dir(ds), f"raddino_gz{C.GZ_TAG}.npy")).astype(np.float32)
        if feat == "gaze":
            return g
        c = raddino_embeddings(ds).astype(np.float32)
        x = np.concatenate([c / np.linalg.norm(c, axis=1, keepdims=True), g / np.linalg.norm(g, axis=1, keepdims=True)], 1)
        return x / np.linalg.norm(x, axis=1, keepdims=True)
    f = os.path.join(C.ds_dir(ds), "raddino.npy")
    keys = load_meta(ds).key.tolist()
    if os.path.exists(f):
        e = np.load(f)
        if len(e) == len(keys):
            return e
    from transformers import AutoImageProcessor, AutoModel
    m = AutoModel.from_pretrained("microsoft/rad-dino").cuda().eval()
    proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x in DataLoader(_Imgs(ds, keys, proc), 128, num_workers=12):
            out.append(F.normalize(m(pixel_values=x.cuda()).pooler_output.float(), dim=-1).cpu())
    e = torch.cat(out).numpy().astype(np.float16)
    np.save(f, e)
    del m
    torch.cuda.empty_cache()
    return e


def _pid(df, ds):
    if ds == "egd":
        return df.patient_id.astype(str)
    if ds == "mimx":
        return df.subject_id.astype(str)
    return df.key.astype(str)          # IU-Xray: no patient id, one study per id


class NeighbourIndex:
    def __init__(self, ds, feat="cls"):
        parts, embs = [], []
        for d, split in DB[ds]:
            df = load_meta(d)
            e = raddino_embeddings(d, feat)
            sel = (df.split == split).to_numpy(copy=True) if split else np.ones(len(df), bool)
            sel &= (df.findings.str.len() > 5).values
            parts.append(pd.DataFrame(dict(findings=df.findings[sel].values, pid=_pid(df, d)[sel].values)))
            embs.append(e[sel].astype(np.float32))
        self.db = pd.concat(parts, ignore_index=True)
        self.ix = faiss.IndexFlatIP(embs[0].shape[1])
        self.ix.add(np.concatenate(embs))
        qdf = load_meta(ds)
        self.q = dict(zip(qdf.key, raddino_embeddings(ds, feat).astype(np.float32)))
        self.qpid = dict(zip(qdf.key, _pid(qdf, ds)))

    def neighbours(self, key, k):
        """Findings of the k nearest database studies, excluding the query's own patient."""
        _, I = self.ix.search(self.q[key][None], k + 60)
        own = self.qpid[key]
        return [self.db.findings.iloc[i] for i in I[0] if self.db.pid.iloc[i] != own][:k]

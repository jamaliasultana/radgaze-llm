"""Post-processing
  rewrite : MIMIC-style phrasing (same CheXbert labels)
  fillin  : findings fill-in
  run     : rewrite (tau .95, lam .1) then fill-in (k 1.25) for one run"""

import argparse
import collections
import json
import os
import re
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from radgaze import config as C
from radgaze.data import load_meta
from radgaze.metrics import ce_metrics, chexbert_raw, nlg_metrics
from radgaze.metrics import split_sentences
from radgaze.retrieval import BiomedCLIP
from radgaze.metrics import TARGETS as CONDITIONS, ce_metrics, chexbert_raw, nlg_metrics

norm = lambda s: " ".join(s.lower().split())
LAT = re.compile(r"\b(left|right|bilateral|both|bibasilar)\b")
lat = lambda s: frozenset(LAT.findall(s.lower()))
CACHE = os.path.join(C.OUT, "rephrase_lib.npz")
TAUS = [0.8, 0.9, 0.95, 0.97, 0.98, 0.99]
LAMS = [0.0, 0.02, 0.05, 0.1]


def library(enc):
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        return list(z["text"]), z["cnt"], z["lab"], z["emb"]
    df = load_meta("egd")
    cnt, first = collections.Counter(), {}
    for t in df[df.split == "train"].findings:
        for s in split_sentences(t):
            cnt[norm(s)] += 1
            first.setdefault(norm(s), s)
    text = [first[k] for k in cnt]
    lab = chexbert_raw(text)
    emb = enc.texts(text, context_length=96)
    c = np.array([cnt[norm(t)] for t in text], np.float32)
    np.savez(CACHE, text=np.array(text, dtype=object), cnt=c, lab=lab, emb=emb)
    return text, c, lab, emb


class Rewriter:
    def __init__(self, enc):
        self.enc = enc
        self.text, self.cnt, self.lab, self.emb = library(enc)
        self.lat = [lat(t) for t in self.text]
        self.key = collections.defaultdict(list)
        for i, (l, la) in enumerate(zip(self.lab, self.lat)):
            self.key[(tuple(l), la)].append(i)

    def prepare(self, reports):
        """Sentence split + CheXbert labels + embeddings once per run."""
        sents = [split_sentences(r) for r in reports]
        flat = [s for ss in sents for s in ss]
        lab = chexbert_raw(flat) if flat else np.zeros((0, 14), int)
        emb = self.enc.texts(flat, context_length=96) if flat else np.zeros((0, 512))
        out, i = [], 0
        for ss in sents:
            row = []
            for s in ss:
                cand = self.key.get((tuple(lab[i]), lat(s)), [])
                if cand:
                    cs = self.emb[cand] @ emb[i]
                    row.append((s, np.array(cand), cs))
                else:
                    row.append((s, None, None))
                i += 1
            out.append(row)
        return out

    def apply(self, prep, tau, lam):
        res, nrep, ntot = [], 0, 0
        for row in prep:
            seen, keep = set(), []
            for s, cand, cs in row:
                ntot += 1
                t = s
                if cand is not None:
                    ok = cs >= tau
                    if ok.any():
                        sc = np.where(ok, cs + lam * np.log(self.cnt[cand]), -9)
                        t = self.text[cand[int(sc.argmax())]]
                        nrep += norm(t) != norm(s)
                if norm(t) not in seen:
                    seen.add(norm(t)); keep.append(t)
            res.append(" ".join(keep))
        return res, nrep / max(ntot, 1)


def load(run, split):
    rows = [json.loads(l) for l in open(os.path.join(C.OUT, run, f"gen_{split}.jsonl"))]
    return [r["gt"] for r in rows], [r["final"] for r in rows], rows


def select_on_val(rw, run, grid):
    gv, hv, _ = load(run, "val")
    pv = rw.prepare(hv)
    base = nlg_metrics(gv, hv, "mimic")["BLEU_4"]
    for tau in TAUS:
        for lam in LAMS:
            r, frac = rw.apply(pv, tau, lam)
            grid[(tau, lam)] = (nlg_metrics(gv, r, "mimic")["BLEU_4"], frac)
            print(f"val tau {tau} lam {lam}: B-4 {grid[(tau, lam)][0]:.4f} (orig {base:.4f}) replaced {frac:.0%}", flush=True)
    tau, lam = max(grid, key=lambda k: grid[k][0])
    best = grid[(tau, lam)][0]
    grid["base"] = base
    if best <= base:
        print("no setting beats the original on val -> keep original")
        return 9.0, 0.0
    return tau, lam


def rewrite_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default="", help="run whose val output picks tau/lam (or give --tau/--lam)")
    ap.add_argument("--tau", type=float, default=None, help="fixed tau (skip the val grid)")
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    enc = BiomedCLIP(os.path.join(C.OUT, "retrieval_egd", "biomedclip.pt"))
    rw = Rewriter(enc)
    grid, base = {}, float("nan")
    if a.tau is not None:
        tau, lam = a.tau, a.lam
    else:
        tau, lam = select_on_val(rw, a.val, grid)
        base = grid.pop("base")
    gt, ht, rows = load(a.test, "test")
    rt, frac = rw.apply(rw.prepare(ht), tau, lam)
    m = nlg_metrics(gt, rt, "mimic")
    m.update(ce_metrics(gt, rt))
    m.update(chosen=dict(tau=tau, lam=lam, replaced=frac, val_B4=grid.get((tau, lam), (base,))[0], val_B4_orig=base))
    od = os.path.join(C.OUT, a.out)
    os.makedirs(od, exist_ok=True)
    json.dump(m, open(os.path.join(od, "results_test.json"), "w"), indent=1)
    with open(os.path.join(od, "gen_test.jsonl"), "w") as f:
        for r, t in zip(rows, rt):
            f.write(json.dumps(dict(key=r["key"], final=t, orig=r["final"], gt=r["gt"])) + "\n")
    print("TEST", a.out, {k: round(v, 3) for k, v in m.items() if isinstance(v, float)}, m["chosen"])


# ====================================================================================================
# append_findings
# ====================================================================================================
TEMPLATE = {
    "enlarged cardiomediastinum": "The cardiomediastinal silhouette is enlarged.",
    "cardiomegaly": "The heart is enlarged.",
    "lung opacity": "There is an opacity in the lung base.",
    "lung lesion": "A pulmonary nodule is seen.",
    "edema": "There is mild pulmonary edema.",
    "consolidation": "There is a consolidation in the lung base.",
    "pneumonia": "Opacity may reflect pneumonia.",
    "atelectasis": "There is bibasilar atelectasis.",
    "pneumothorax": "There is a small pneumothorax.",
    "pleural effusion": "There is a small pleural effusion.",
    "pleural other": "There is pleural thickening.",
    "fracture": "There is a rib fracture.",
    "support devices": "Support devices are in place.",
}
KEYWORDS = {
    "enlarged cardiomediastinum": r"cardiomediastinal|mediastin",
    "cardiomegaly": r"heart|cardiac|cardiomegaly",
    "lung opacity": r"opacit",
    "lung lesion": r"nodul|mass|lesion",
    "edema": r"edema|congestion",
    "consolidation": r"consolidat",
    "pneumonia": r"pneumonia",
    "atelectasis": r"atelecta",
    "pneumothorax": r"pneumothora",
    "pleural effusion": r"effusion",
    "pleural other": r"pleural thick",
    "fracture": r"fracture",
    "support devices": r"tube|line|catheter|device|pacer|wire",
}


def fillin_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--prompts", default="outputs/prompts_egd_fp.jsonl")
    ap.add_argument("--mode", default="replace", choices=["replace", "append"])
    ap.add_argument("--skip", default="", help="comma-separated labels never added")
    ap.add_argument("--k", type=float, default=1.25, help="fill in only if prob >= k * prompt threshold")
    ap.add_argument("--tag", default="")
    ap.add_argument("--clf", default="findings_clf", help="findings classifier dir under outputs/")
    a = ap.parse_args()
    fp = {}
    for l in open(a.prompts):
        r = json.loads(l)
        fp[r["key"]] = r.get("fp", [])

    P = np.load(os.path.join(C.OUT, a.clf, "pred_egd.npy"))
    th = json.load(open(os.path.join(C.OUT, a.clf, "thresholds.json")))
    prow = {k: i for i, k in enumerate(load_meta("egd").key)}
    rows = [json.loads(l) for l in open(f"outputs/{a.run}/gen_{a.split}.jsonl")]
    skip = {s.strip() for s in a.skip.split(",") if s.strip()}
    lab = chexbert_raw([x["final"] for x in rows])
    idx = {c.lower(): i for i, c in enumerate(CONDITIONS)}
    n_add = 0
    
    for x, y in zip(rows, lab):
        miss = [f for f in fp.get(x["key"], []) if f in TEMPLATE and f not in skip and y[idx[f]] != 1
                and P[prow[x["key"]], idx[f]] >= a.k * th[CONDITIONS[idx[f]]]]
        txt = x["final"]
        if miss and a.mode == "replace":
            sents = re.split(r"(?<=\.)\s+", txt)
            pat = "|".join(KEYWORDS[f] for f in miss)
            sents = [s for s in sents if not re.search(pat, s, re.I)]
            txt = " ".join(sents)
        if miss:
            txt = (txt + " " + " ".join(TEMPLATE[f] for f in miss)).strip()
            n_add += len(miss)
        x["final_pf"] = txt
    
    gts, res = [x["gt"] for x in rows], [x["final_pf"] for x in rows]
    ds = "iu" if "iu" in a.run else "mimic"
    m = nlg_metrics(gts, res, ds)
    m.update(ce_metrics(gts, res))
    m.update(n=len(rows), added=n_add, args=vars(a))
    od = f"outputs/{a.run}_pf{'' if a.mode == 'replace' else '_app'}{a.tag}"
    os.makedirs(od, exist_ok=True)
    
    with open(f"{od}/gen_{a.split}.jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    json.dump(m, open(f"{od}/results_{a.split}.json", "w"), indent=1)
    
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if k != "args"})


def run_main():
    """rewrite + fill-in for one generated run: outputs/<run> -> <run>_rwA -> <run>_rwA_pf_k1.25"""
    run = sys.argv[1]
    sys.argv = [sys.argv[0], "--test", run, "--out", f"{run}_rwA", "--tau", "0.95", "--lam", "0.1"]
    rewrite_main()
    sys.argv = [sys.argv[0], "--run", f"{run}_rwA", "--split", "test", "--k", "1.25", "--tag", "_k1.25"]
    fillin_main()
    rows = [json.loads(l) for l in open(os.path.join(C.OUT, f"{run}_rwA_pf_k1.25", "gen_test.jsonl"))]
    if len(rows) == 1:
        print("\nFinal report:", rows[0]["final_pf"], "\nGround truth:", rows[0]["gt"], sep="\n")


STAGES = {"rewrite": rewrite_main, "fillin": fillin_main, "run": run_main}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        sys.exit(f"usage: python {sys.argv[0]} {{rewrite|fillin|run}} [options]")
    STAGES[sys.argv.pop(1)]()

"""Per case:
  cp  : GCN-predicted diagnosis
  ap  : [(region, T_final)] for important regions (mean VAM >= 75th pct of 14 regions). Default (--ap knn, chosen on
        val): candidates = region-tagged sentences of the AP_K nearest RAD-DINO image neighbours' reports, T_final =
        argmax finetuned-BiomedCLIP cos(crop, sentence) + 0.02*log(count among neighbours).
        --ap library: FAISS over the whole sentence library (cos + beta*log freq), top result
        MLP top-5 -> ClinicalBERT consensus.
  gp  : [(region, level)] level = max patch level inside region on the 15x15 G-CXR grid,
        thresholds = (50,75,90)th pct of train-set relative patch intensities
Neighbours / references never come from the query's own patient.
VAM: train split -> expert gaze (EGD) ; val/test (and all of IU) -> GCN Grad-CAM.
Train-time retrieval excludes the case's own study / patient from the libraries.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from radgaze import config as C
from radgaze import data as V
from radgaze.data import load_meta
from radgaze.retrieval import NeighbourIndex
from radgaze.metrics import split_sentences, tag_regions
from radgaze.retrieval import BiomedCLIP, ClinicalBERTConsensus, MLPScorer, ReportLibrary, SentenceLibrary

LIB = {"egd": "mimic", "iu": "iu"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", choices=["egd", "iu"], required=True)
    ap.add_argument("--topn", type=int, default=100)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--beta", type=float, default=None, help="override config.FREQ_PRIOR")
    ap.add_argument("--out", default=None, help="override output jsonl")
    ap.add_argument("--splits", nargs="+", default=None, help="only these splits")
    ap.add_argument("--select", choices=["top", "pr"], default="top",
                    help="top: top-scoring search result (cos + beta*log freq, higher val recall); "
                         "pr: MLP top-k -> ClinicalBERT consensus")
    ap.add_argument("--ap", choices=["knn", "library"], default="knn")
    ap.add_argument("--rag", choices=["knn", "text"], default="knn")
    ap.add_argument("--ap_k", type=int, default=None)
    ap.add_argument("--vam", choices=["pr", "gaze", "gazepred", "gradcam", "gradcam_null", "gradcam_nogaze"], default="pr",
                    help="pr: expert gaze on train, Grad-CAM on val/test; gazepred: predicted gaze on every split; "
                         "gradcam: Grad-CAM on every split")
    ap.add_argument("--gdir", default="gcxr", help="G-CXR output folder under data/<ds>/")
    ap.add_argument("--gcn_tag", default="", help="Cp from data/<ds>/gcn_pred<tag>.csv (e.g. _null: no gaze at test)")
    ap.add_argument("--keys", default=None, help="only build these keys (txt, one per line); Gp thresholds from EGD-source rows")
    ap.add_argument("--knn_feat", choices=["cls", "gaze", "cls+gaze"], default="cls")
    a = ap.parse_args()
    
    ds = a.ds
    rd = os.path.join(C.OUT, f"retrieval_{ds}")
    libroot = os.path.join(C.DATA, "library", LIB[ds])
    enc = BiomedCLIP(f"{rd}/biomedclip.pt")
    mlp = MLPScorer().cuda().eval()
    mlp.load_state_dict(torch.load(f"{rd}/mlp.pt"))
    slib, rlib = SentenceLibrary(libroot, beta=C.FREQ_PRIOR[ds] if a.beta is None else a.beta), ReportLibrary(libroot)
    cbert = ClinicalBERTConsensus()
    nbr = NeighbourIndex(ds, a.knn_feat) if "knn" in (a.ap, a.rag) else None
    ap_k = a.ap_k or C.AP_K[ds]
    df = load_meta(ds)
    preds = pd.read_csv(os.path.join(C.ds_dir(ds), f"gcn_pred{a.gcn_tag}.csv")).set_index("key")
    gdir = os.path.join(C.ds_dir(ds), a.gdir)
    os.makedirs(gdir, exist_ok=True)

    def vam_source(split):
        if a.vam != "pr":
            return a.vam
        return "gaze" if (ds == "egd" and split == "train") else "gradcam"

    # percentile thresholds for Gp levels from pooled train-set region-mean patch intensities
    tr = df[df.split == "train"]
    if a.keys and "src" in df:
        tr = tr[tr.src == "egd"]
    vals = []
    for k in tqdm(tr.key.sample(min(500, len(tr)), random_state=0), desc="thresholds"):
        v = V.load_vam(ds, k, vam_source("train"))
        m = V.load_masks(ds, k)
        bx = V.region_boxes(m)
        gr = V.patch_grid(V.gcxr(V.load_img512(ds, k), v))
        s = 512 / C.GP_GRID
        for reg in [x for x in V.important_regions(v, m)[0] if x in bx]:
            x0, y0, x1, y1 = bx[reg]
            vals.append(gr[int(y0 // s):int(np.ceil(y1 / s)), int(x0 // s):int(np.ceil(x1 / s))].mean())
    thr = np.percentile(vals, C.LEVEL_PCTS)
    print("Gp thresholds (p50,p75,p90):", thr)

    out = []
    run_df = df if a.splits is None else df[df.split.isin(a.splits)]
    if a.keys:
        run_df = run_df[run_df.key.isin(set(open(a.keys).read().split()))]
    
    for r in tqdm(run_df.itertuples(), total=len(run_df), desc=f"prompts {ds}"):
        src = vam_source(r.split)
        img = V.load_img512(ds, r.key)
        vam = V.load_vam(ds, r.key, src)
        g = V.gcxr(img, vam)
        V.to_pil(g).save(f"{gdir}/{r.key}.png")
        masks = V.load_masks(ds, r.key)
        boxes = V.region_boxes(masks)
        regs, inten = V.important_regions(vam, masks)
        regs = [x for x in regs if x in boxes]
        own_study = str(r.study_id) if ds == "egd" else str(r.key)
        own_subj = str(r.patient_id) if ds == "egd" else None
        is_train = r.split == "train"
        grid = V.patch_grid(g)

        # --- anatomy-specific retrieval
        crops = [V.to_pil(V.crop(g, boxes[x])).resize((224, 224)) for x in regs]
        fimg = enc.images(crops + [V.to_pil(g)])
        ap_list, used = [], set()
        if nbr is not None:
            nb_reports = nbr.neighbours(r.key, max(ap_k, C.RAG_K))
            pool = {}
            for rep in nb_reports[:ap_k]:
                for s in split_sentences(rep):
                    for rg in tag_regions(s):
                        pool.setdefault(rg, {}).setdefault(" ".join(s.lower().split()), [s, 0])[1] += 1
        
        for reg, fi in zip(regs, fimg[:-1]):
            if a.ap == "knn":
                cands = pool.get(reg) or pool.get("Global") or {}
                opts = [v for k, v in cands.items() if k not in used] or list(cands.values())
                if opts:
                    te = enc.texts([o[0] for o in opts], context_length=96)
                    sc = te @ fi + 0.02 * np.log(np.array([o[1] for o in opts], np.float32))
                    t_final = opts[int(sc.argmax())][0]
                    used.add(" ".join(t_final.lower().split()))
                    ap_list.append([reg, t_final])
                    continue        # no neighbour sentence for this region -> fall back to the library below
            cand = slib.search(reg, fi, a.topn)
            if is_train:  # do not retrieve sentences that only occur in this case's own report
                cand = [c for c in cand if slib.df.src_study.iloc[c] != own_study]
            cand = [c for c in cand if " ".join(slib.df.text.iloc[c].lower().split()) not in used]
            if not cand:
                continue
            if a.select == "top":
                t_final = slib.df.text.iloc[cand[0]]
                used.add(" ".join(t_final.lower().split()))
                ap_list.append([reg, t_final])
                continue
            with torch.no_grad():
                ft = torch.from_numpy(slib.emb[cand]).float().cuda()
                lf = torch.from_numpy(slib.logf[cand]).float().cuda()
                s = mlp(torch.from_numpy(fi).float().cuda().expand_as(ft), ft, lf).cpu().numpy()
            top = [cand[i] for i in np.argsort(-s)[:a.topk]]
            texts = slib.df.text.iloc[top].tolist()
            t_final = texts[cbert.choose(texts)]
            used.add(" ".join(t_final.lower().split()))
            ap_list.append([reg, t_final])
        gp_list = [[reg, C.LEVELS[V.region_level(grid, boxes[reg], thr)]] for reg in regs]

        # --- report-level RAG
        if a.rag == "knn":
            cands = nb_reports[:C.RAG_K]
            rag = [cands[i] for i in cbert.rank(cands)[:3]]
        else:
            rag = rlib.search(fimg[-1], k=3, exclude_study=own_study if is_train else None,
                              exclude_subject=own_subj if is_train else None)
        out.append(dict(key=r.key, split=r.split, label=r.label if ds == "egd" else None,
                        cp=preds.loc[r.key, "pred"], vam_source=src, regions=regs,
                        region_intensity={C.REGIONS[i]: (None if np.isnan(v) else round(float(v), 4))
                                          for i, v in enumerate(inten)},
                        ap=ap_list, gp=gp_list, rag=rag, gt=r.findings, gt_clean=r.clean))
    with open(a.out or os.path.join(C.OUT, f"prompts_{ds}.jsonl"), "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print("saved", len(out))


if __name__ == "__main__":
    main()

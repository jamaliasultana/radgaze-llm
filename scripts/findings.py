"""14-label findings classifier.
  label : CheXbert labels of the reports (egd, mimx)
  train : classifier on RAD-DINO embeddings
  add   : add the predicted-findings line to the prompts"""

import os
import sys
import numpy as np
import json
import torch
import torch.nn as nn
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from radgaze import config as C
from radgaze.data import load_meta
from radgaze.metrics import chexbert_raw
from radgaze.metrics import TARGETS


# ====================================================================================================
# label_reports
# ====================================================================================================
def label_main():
    for ds in sys.argv[1:] or ["egd", "mimx"]:
        out = os.path.join(C.ds_dir(ds), "chexbert.npy")
        if os.path.exists(out):
            continue
        df = load_meta(ds)
        col = "findings" if "findings" in df else "gt"
        lab = chexbert_raw(df[col].fillna("").astype(str).tolist(), bs=128)
        np.save(out, lab.astype(np.uint8))
        print(ds, lab.shape, "positives/label", (lab == 1).mean(0).round(3))


# ====================================================================================================
# findings_classifier
# ====================================================================================================
# 14-label findings classifier (CheXbert label space) on frozen RAD-DINO image embeddings.
# Train: mimx (100k extra MIMIC train studies, CheXbert labels of their reports; positive == 1).
FEAT = os.environ.get("FEAT", "cls")  # cls | gaze (gaze-weighted RAD-DINO, scripts/14)
FF = "raddino.npy" if FEAT == "cls" else f"raddino_gz{C.GZ_TAG}.npy"
OD = os.path.join(C.OUT, ("findings_clf" if FEAT == "cls" else "findings_clf_gz") + C.GZ_TAG)


def f1(y, p):
    tp = (y & p).sum(); fp = (~y & p).sum(); fn = (y & ~p).sum()
    return 2 * tp / max(1, 2 * tp + fp + fn), tp / max(1, tp + fp), tp / max(1, tp + fn)


def train_main():
    os.makedirs(OD, exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)
    Xm = np.load(os.path.join(C.ds_dir("mimx"), FF)).astype(np.float32)
    Ym = (np.load(os.path.join(C.ds_dir("mimx"), "chexbert.npy")) == 1).astype(np.float32)
    Xe = np.load(os.path.join(C.ds_dir("egd"), FF)).astype(np.float32)
    Ye = np.load(os.path.join(C.ds_dir("egd"), "chexbert.npy")) == 1
    meta = load_meta("egd"); sp = meta.split.values
    # thresholds from EGD train rows only (egdx also holds REFLACX train rows)
    trm = (sp == "train") & ((meta.src.values == "egd") if "src" in meta else True)
    perm = np.random.permutation(len(Xm)); ho = perm[:5000]; tr = perm[5000:]
    net = nn.Sequential(nn.Linear(768, 1024), nn.GELU(), nn.Dropout(0.3), nn.Linear(1024, 14)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    Xt, Yt = torch.tensor(Xm[tr]).cuda(), torch.tensor(Ym[tr]).cuda()
    Xh, Yh = torch.tensor(Xm[ho]).cuda(), torch.tensor(Ym[ho]).cuda()
    lossf = nn.BCEWithLogitsLoss()
    best, state = 1e9, None
    for ep in range(30):
        net.train()
        for i in torch.randperm(len(Xt)).split(512):
            opt.zero_grad(); lossf(net(Xt[i]), Yt[i]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            hl = lossf(net(Xh), Yh).item()
        if hl < best:
            best, state = hl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():
        Pe = torch.sigmoid(net(torch.tensor(Xe).cuda())).cpu().numpy()
        Ph = torch.sigmoid(net(Xh)).cpu().numpy()
    # per-label thresholds on EGD train (labels with too few EGD positives fall back to the mimx hold-out)
    th, res = {}, {}
    for j, t in enumerate(TARGETS):
        y, p = Ye[trm, j], Pe[trm, j]
        if y.sum() < 10:
            y, p = Ym[ho, j] > 0, Ph[:, j]
        grid = np.linspace(0.02, 0.9, 89)
        th[t] = float(grid[int(np.argmax([f1(y, p >= g)[0] for g in grid]))])
    T = np.array([th[t] for t in TARGETS])
    for s in ["train", "val", "test"]:
        y, p = Ye[sp == s], Pe[sp == s] >= T
        res[s] = dict(zip(["micro_f1", "micro_p", "micro_r"], [float(v) for v in f1(y.ravel(), p.ravel())]))
    np.save(f"{OD}/pred_egd.npy", Pe)
    json.dump(th, open(f"{OD}/thresholds.json", "w"), indent=1)
    json.dump(dict(holdout_bce=best, egd=res), open(f"{OD}/results.json", "w"), indent=1)
    print("thresholds", {k: round(v, 2) for k, v in th.items()})
    print(json.dumps(res, indent=1))


# ====================================================================================================
# add_findings
# ====================================================================================================
def add_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clf", default="findings_clf")
    ap.add_argument("--inp", default="prompts_egd.jsonl")
    ap.add_argument("--out", default="prompts_egd_fp.jsonl")
    a = ap.parse_args()
    OD = os.path.join(C.OUT, a.clf)
    P = np.load(f"{OD}/pred_egd.npy")
    th = json.load(open(f"{OD}/thresholds.json"))
    row = {k: i for i, k in enumerate(load_meta("egd").key)}
    n = 0
    with open(os.path.join(C.OUT, a.out), "w") as f:
        for l in open(os.path.join(C.OUT, a.inp)):
            r = json.loads(l)
            p = P[row[r["key"]]]
            fp = [t.lower() for j, t in enumerate(TARGETS) if t != "No Finding" and p[j] >= th[t]]
            r["fp"] = sorted(fp, key=lambda t: -p[TARGETS.index(next(x for x in TARGETS if x.lower() == t))])
            f.write(json.dumps(r) + "\n"); n += 1
    print("wrote", n)


STAGES = {"label": label_main, "train": train_main, "add": add_main}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        sys.exit(f"usage: python {sys.argv[0]} {{label|train|add}} [options]")
    STAGES[sys.argv.pop(1)]()

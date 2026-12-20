"""Step 2 RadGaze GCN built on the RET-GNN implementation."""
import argparse
import json
import os
import sys

import numpy as np
import random
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader
from torchmetrics.functional.image import structural_similarity_index_measure as ssim
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from radgaze import config as C
from radgaze.data import RetGNNDataset
from radgaze.gcn import RadGazeGCN, grad_cam, BoundedLambda


def evaluate(model, loader, dev, use_gaze=True):
    model.eval()
    ys, ps = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in loader:
            logits, _, _ = model(b["img"].to(dev), b["gaze"].to(dev) if use_gaze else None)
            ps.append(torch.softmax(logits.float(), 1).cpu()); ys.append(b["y"])
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    pr = p.argmax(1)
    return dict(acc=accuracy_score(y, pr), prec=precision_score(y, pr, average="macro", zero_division=0),
                sens=recall_score(y, pr, average="macro"), f1=f1_score(y, pr, average="macro"),
                auc=roc_auc_score(y, p, multi_class="ovr"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gaze_dropout", type=float, default=0.2)
    ap.add_argument("--no_ssim", action="store_true")
    ap.add_argument("--no_gaze", action="store_true", help="image-only GCN")
    ap.add_argument("--name", default="retgnn")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"
    out = os.path.join(C.OUT, a.name)
    os.makedirs(out, exist_ok=True)
    tr = DataLoader(RetGNNDataset(["train", "val"], train=True), a.bs, shuffle=True, num_workers=8, pin_memory=True)
    te = DataLoader(RetGNNDataset("test"), a.bs, num_workers=8)

    model = RadGazeGCN(gaze_mode="add", gaze_dropout=a.gaze_dropout, use_gaze=not a.no_gaze,
                       drop_path=0.0, dropout=0.0).to(dev)        # RET-GNN: drop_path 0, dropout 0
    print("loaded %d/%d tensors from pViG-Ti" % model.load_pvig(C.PVIG_TI_CKPT))
    lam = BoundedLambda().to(dev)
    opt = torch.optim.AdamW(list(model.parameters()) + list(lam.parameters()), lr=a.lr)
    use_ssim = not (a.no_ssim or a.no_gaze)
    best_acc, best_auc, hist = -1, -1, []
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = dict(cls=0., att=0., lam=0., acc=0.)
        n = 0
        for b in tqdm(tr, desc=f"ep{ep}", leave=False):
            img, g, y = b["img"].to(dev), b["gaze"].to(dev), b["y"].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, att_logits, A = model(img, g)
                l_cls = F.cross_entropy(logits.float(), y) + 0.5 * F.cross_entropy(att_logits.float(), y)
            if use_ssim:
                cam = grad_cam(A, att_logits.float(), y, create_graph=True, out_size=(56, 56))
                l_att = 1 - ssim(cam, g.unsqueeze(1), data_range=1.0)
                lv = lam()
                loss = (1 - lv) * l_cls + lv * l_att
            else:
                loss, l_att, lv = l_cls, torch.zeros(()), torch.zeros(())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            k = len(y); n += k
            tot["cls"] += l_cls.item() * k; tot["att"] += float(l_att) * k; tot["lam"] += float(lv) * k
            tot["acc"] += (logits.argmax(1) == y).sum().item()
        tot = {kk: v / n for kk, v in tot.items()}
        tm = evaluate(model, te, dev, use_gaze=not a.no_gaze)
        tm0 = evaluate(model, te, dev, use_gaze=False)
        rec = dict(epoch=ep, **tot, **{f"test_{kk}": v for kk, v in tm.items()}, test_null_acc=tm0["acc"])
        hist.append(rec)
        if tm["acc"] >= best_acc:   # RET-GNN: "if test_acc >= best" -> save acc-best model
            best_acc = tm["acc"]
            torch.save({"model": model.state_dict(), "lam": lam.state_dict(), "epoch": ep}, f"{out}/best.pt")
        if tm["auc"] >= best_auc:   # RET-GNN also keeps an auc-best model
            best_auc = tm["auc"]
            torch.save({"model": model.state_dict(), "lam": lam.state_dict(), "epoch": ep}, f"{out}/best_auc.pt")
        print(json.dumps({kk: round(v, 4) if isinstance(v, float) else v for kk, v in rec.items()}), flush=True)
    torch.save({"model": model.state_dict(), "lam": lam.state_dict(), "epoch": a.epochs}, f"{out}/final.pt")
    res = {}
    for tag, f in [("acc_best", "best.pt"), ("auc_best", "best_auc.pt")]:
        ck = torch.load(f"{out}/{f}", map_location=dev)
        model.load_state_dict(ck["model"])
        res[tag] = dict(epoch=ck["epoch"], test_with_gaze=evaluate(model, te, dev, not a.no_gaze),
                        test_null_gaze=evaluate(model, te, dev, False))
    print(json.dumps(res, indent=1))
    json.dump(dict(result=res, history=hist, args=vars(a)), open(f"{out}/results.json", "w"), indent=1)


if __name__ == "__main__":
    main()

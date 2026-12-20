"""Anatomy and attention maps.
  segment : PSPNet 14-region masks
  vam     : RET-GNN prediction + Grad-CAM VAM"""

import argparse
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
from PIL import Image
from tqdm import tqdm
import pandas as pd
from torchvision.transforms import v2 as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from radgaze import config as C
from radgaze.data import load_meta
from radgaze.data import MEAN, STD, load_meta, patch_gaze
from radgaze.gcn import RadGazeGCN, grad_cam


# ====================================================================================================
# segment_regions
# ====================================================================================================
@torch.no_grad()
def segment_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", nargs="+", default=["egd", "iu"])
    a = ap.parse_args()
    model = xrv.baseline_models.chestx_det.PSPNet().cuda().eval()
    assert list(model.targets) == C.REGIONS, model.targets
    for ds in a.ds:
        df = load_meta(ds)
        od = os.path.join(C.ds_dir(ds), "seg224")
        os.makedirs(od, exist_ok=True)
        keys = [k for k in df.key if not os.path.exists(f"{od}/{k}.npy")]
        for i in tqdm(range(0, len(keys), 16), desc=f"pspnet {ds}"):
            batch = keys[i:i + 16]
            x = np.stack([np.asarray(Image.open(f"{C.ds_dir(ds)}/img512/{k}.png"), np.float32) for k in batch])
            x = torch.from_numpy(xrv.datasets.normalize(x, 255))[:, None].cuda()
            m = torch.sigmoid(model(x)) > 0.5
            m = F.interpolate(m.float(), size=224, mode="nearest").bool().cpu().numpy()
            for k, mk in zip(batch, m):
                np.save(f"{od}/{k}.npy", np.packbits(mk, axis=-1))


# ====================================================================================================
# infer_vam
# ====================================================================================================
GEO = T.Compose([T.Resize(256, antialias=True), T.CenterCrop(224)])
NORM = T.Normalize(MEAN, STD)


def crop_box(W, H):
    """Normalised (x0,y0,x1,y1) of torchvision Resize(256)+CenterCrop(224) on a W x H image."""
    s = 256 / min(W, H)
    w, h = int(W * s) if W > H else 256, int(H * s) if H > W else 256
    left, top = int(round((w - 224) / 2.0)), int(round((h - 224) / 2.0))
    return left / w, top / h, (left + 224) / w, (top + 224) / h


def back_map(cam224, box, n=224):
    x0, y0, x1, y1 = [int(round(v * n)) for v in box]
    canvas = np.zeros((n, n), np.float32)
    canvas[y0:y1, x0:x1] = np.asarray(Image.fromarray(cam224).resize((x1 - x0, y1 - y0), Image.BILINEAR))
    return canvas


def load(ds, key):
    if ds == "egd":
        img = np.asarray(Image.open(f"{C.ds_dir('egd')}/gnn_img/{key}.png"), np.float32) / 255.
        gp = f"{C.ds_dir('egd')}/gnn_gaze/{key}.npy"     
        gz = np.load(gp).astype(np.float32) / 255. if os.path.exists(gp) else np.zeros_like(img)
    else:   # iu / mimx: squashed 512x512, no gaze
        img = np.asarray(Image.open(f"{C.ds_dir(ds)}/img512/{key}.png"), np.float32) / 255.
        gz = np.zeros_like(img)
    H, W = img.shape
    x = GEO(torch.from_numpy(np.stack([img, gz])))
    return NORM(x[:1].repeat(3, 1, 1)), patch_gaze(x[1]), crop_box(W, H)


def vam_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(C.OUT, "retgnn", "best.pt"))
    ap.add_argument("--tag", default="", help="suffix for output dirs")
    ap.add_argument("--null_gaze", action="store_true", help="no gaze at test")
    ap.add_argument("--ds", nargs="+", default=["egd", "iu"], help="egd / iu / mimx")
    a = ap.parse_args()
    model = RadGazeGCN(gaze_mode="add", drop_path=0.0, dropout=0.0).cuda()
    miss = model.load_state_dict(torch.load(a.ckpt, map_location="cuda")["model"], strict=False)
    print("missing", len(miss.missing_keys), "unexpected", len(miss.unexpected_keys))
    model.eval()
    for ds in a.ds:
        od = os.path.join(C.ds_dir(ds), f"vam224{a.tag}")
        os.makedirs(od, exist_ok=True)
        keys = load_meta(ds).key.tolist()
        rows = []
        for i in tqdm(range(0, len(keys), 8), desc=f"vam {ds}"):
            ks = keys[i:i + 8]
            items = [load(ds, k) for k in ks]
            img = torch.stack([t[0] for t in items]).cuda()
            gz = torch.stack([t[1] for t in items]).cuda() if (ds == "egd" and not a.null_gaze) else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, att_logits, A = model(img, gz)
            prob = torch.softmax(logits.float(), 1)
            pred = prob.argmax(1)
            cam = grad_cam(A, att_logits.float(), pred, out_size=(224, 224), fallback=True).detach().cpu().numpy()
            for k, it, p, pr, c in zip(ks, items, pred.tolist(), prob.tolist(), cam):
                np.save(f"{od}/{k}.npy", back_map(c[0], it[2]).astype(np.float16))
                rows.append(dict(key=k, pred=C.CLASSES[p], **{f"p_{n}": v for n, v in zip(C.CLASSES, pr)}))
        pd.DataFrame(rows).to_csv(os.path.join(C.ds_dir(ds), f"gcn_pred{a.tag}.csv"), index=False)


STAGES = {"segment": segment_main, "vam": vam_main}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        sys.exit(f"usage: python {sys.argv[0]} {{segment|vam}} [options]")
    STAGES[sys.argv.pop(1)]()

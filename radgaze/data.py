"""Datasets and image utilities (G-CXR, region boxes, gaze-level grid)."""

import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T
from . import config as C


# ====================================================================================================
# data
# ====================================================================================================
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_meta(dataset):
    df = pd.read_csv(os.path.join(C.ds_dir(dataset), "meta.csv"))
    if dataset == "egd":
        df["key"] = df.dicom_id
        df["y"] = df.label.map({c: i for i, c in enumerate(C.CLASSES)}).fillna(-1).astype(int)
    elif dataset == "mimx":                      
        df["key"] = df.dicom_id
        df["y"] = -1
    else:
        df["key"] = df.id
        df["y"] = -1
    df["findings"] = df.findings.fillna("")
    return df


class CXRDataset(Dataset):
    """Returns img (3,224,224 normalised), gaze (1,224,224 in [0,1], zeros if unavailable), label, key."""

    def __init__(self, dataset, split, train=False, size=224):
        df = load_meta(dataset)
        self.df = df[df.split.isin([split] if isinstance(split, str) else split)].reset_index(drop=True)
        self.dataset, self.train = dataset, train
        if train:  # random resizing, cropping to 224x224, up to 5 deg rotation (applied jointly to gaze)
            self.geo = T.Compose([T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
                                  T.RandomRotation(5)])
        else:
            self.geo = T.Resize((size, size), antialias=True)
        self.norm = T.Normalize(MEAN, STD)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = np.asarray(Image.open(os.path.join(C.ds_dir(self.dataset), "img512", f"{r.key}.png")), np.float32) / 255.
        gp = os.path.join(C.ds_dir(self.dataset), "gaze512", f"{r.key}.npy")
        has_gaze = os.path.exists(gp)
        gaze = np.load(gp).astype(np.float32) if has_gaze else np.zeros_like(img)
        x = self.geo(torch.from_numpy(np.stack([img, gaze])))
        im = self.norm(x[:1].repeat(3, 1, 1))
        g = x[1:2]
        if has_gaze and g.max() > 0:
            g = g / g.max()
        return dict(img=im, gaze=g, has_gaze=torch.tensor(has_gaze), y=torch.tensor(int(r.y)), key=r.key)


def patch_gaze(g):
    """RET-GNN getPatchGaze: 56x56 node map, g[i,j] = sum of gaze[max(0,4i-7):min(223,4i+7), max(0,4j-7):min(223,4j+7)],
    then min-max normalised. g: (224,224) tensor."""
    cs = torch.zeros(225, 225, dtype=torch.float64)
    cs[1:, 1:] = g.double().cumsum(0).cumsum(1)
    i = torch.arange(56)
    a, b = (4 * i - 7).clamp(min=0), (4 * i + 7).clamp(max=223)
    out = cs[b][:, b] - cs[a][:, b] - cs[b][:, a] + cs[a][:, a]
    out = out.float()
    if out.max() - out.min() != 0:
        out = (out - out.min()) / (out.max() - out.min())
    return out


class RetGNNDataset(Dataset):
    """EGD with RET-GNN preprocessing (read_data.py): joint RandomRotation(5) / RandomResizedCrop(224) / hflip for
    train, Resize(256)+CenterCrop(224) for test; gaze -> 56x56 patch map. Returns img, gaze56, gaze224, y, key."""

    def __init__(self, split, train=False):
        df = load_meta("egd")
        self.df = df[df.split.isin([split] if isinstance(split, str) else split)].reset_index(drop=True)
        if train:
            self.geo = T.Compose([T.RandomRotation(5), T.RandomResizedCrop(224, antialias=True), T.RandomHorizontalFlip()])
        else:
            self.geo = T.Compose([T.Resize(256, antialias=True), T.CenterCrop(224)])
        self.norm = T.Normalize(MEAN, STD)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = np.asarray(Image.open(os.path.join(C.DATA, "egd", "gnn_img", f"{r.key}.png")), np.float32) / 255.
        gz = np.load(os.path.join(C.DATA, "egd", "gnn_gaze", f"{r.key}.npy")).astype(np.float32) / 255.
        x = self.geo(torch.from_numpy(np.stack([img, gz])))
        return dict(img=self.norm(x[:1].repeat(3, 1, 1)), gaze=patch_gaze(x[1]), gaze224=x[1:2],
                    y=torch.tensor(int(r.y)), key=r.key)


# ====================================================================================================
# vision_utils
# ====================================================================================================
def load_img512(ds, key):
    return np.asarray(Image.open(os.path.join(C.ds_dir(ds), "img512", f"{key}.png")), np.float32) / 255.


def load_masks(ds, key):
    """14 x 224 x 224 bool PSPNet masks."""
    packed = np.load(os.path.join(C.ds_dir(ds), "seg224", f"{key}.npy"))
    return np.unpackbits(packed, axis=-1)[..., :224].astype(bool)


_GP = None


def load_vam(ds, key, source):
    if source == "gazepred":  
        global _GP
        if _GP is None or _GP[0] != ds:
            from .data import load_meta
            _GP = (ds, dict(zip(load_meta(ds).key, np.load(os.path.join(C.ds_dir(ds), f"gaze_pred37{C.GZ_TAG}.npy")))))
        g = np.asarray(Image.fromarray(_GP[1][key].astype(np.float32)).resize((224, 224), Image.BILINEAR))
    elif source == "gaze":
        g = np.load(os.path.join(C.ds_dir(ds), "gaze512", f"{key}.npy")).astype(np.float32)
        g = np.asarray(Image.fromarray(g).resize((224, 224), Image.BILINEAR))
    else:
        sub = "vam224" + source[len("gradcam"):]  # gradcam -> vam224 ; gradcam_nogaze -> vam224_nogaze
        g = np.load(os.path.join(C.ds_dir(ds), sub, f"{key}.npy")).astype(np.float32)
    return g / max(g.max(), 1e-6)


def gcxr(img512, vam224):
    """Gaze-Infused CXR: element-wise product of the CXR with its VAM (upsampled to 512)."""
    v = np.asarray(Image.fromarray(vam224.astype(np.float32)).resize((512, 512), Image.BILINEAR))
    return np.clip(img512 * v, 0, 1)


def to_pil(arr):
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).convert("RGB")


def region_boxes(masks, scale=512 / 224, min_px=20):
    """{region: (x0,y0,x1,y1)} in 512 coords for non-empty masks."""
    out = {}
    for r, m in zip(C.REGIONS, masks):
        if m.sum() < min_px:
            continue
        ys, xs = np.where(m)   # robust extents: ignore stray mask pixels
        x0, x1 = np.percentile(xs, [1, 99]); y0, y1 = np.percentile(ys, [1, 99])
        out[r] = (int(x0 * scale), int(y0 * scale), int((x1 + 1) * scale), int((y1 + 1) * scale))
    return out


def crop(arr512, box, pad=8):
    x0, y0, x1, y1 = box
    return arr512[max(0, y0 - pad):min(512, y1 + pad), max(0, x0 - pad):min(512, x1 + pad)]


def region_intensity(vam224, masks):
    """Mean VAM intensity inside each region mask (NaN for empty regions)."""
    return np.array([vam224[m].mean() if m.sum() > 0 else np.nan for m in masks])


def important_regions(vam224, masks, pct=C.REGION_PCT):
    """Regions whose attention intensity >= pct-th percentile of the 14 region intensities."""
    inten = region_intensity(vam224, masks)
    valid = ~np.isnan(inten)
    if valid.sum() == 0:
        return [], inten
    thr = np.percentile(inten[valid], pct)
    order = np.argsort(-np.nan_to_num(inten, nan=-1))
    cap = int(np.ceil(valid.sum() * (100 - pct) / 100))   # ties cannot exceed the top (100-pct)% of regions
    return [C.REGIONS[i] for i in order if valid[i] and inten[i] >= thr][:cap], inten


def patch_grid(gcxr512, n=C.GP_GRID):
    """Relative patch intensity on an n x n grid of the G-CXR (divided by the max patch)."""
    h = 512 // n * n
    g = gcxr512[:h, :h].reshape(n, h // n, n, h // n).mean((1, 3))
    return g / max(g.max(), 1e-6)


def levels_from_grid(grid, thresholds):
    """Map relative patch intensities to the 4 levels using (p50, p75, p90) thresholds."""
    return np.digitize(grid, thresholds)  # 0..3


def region_level(grid, box, thresholds, n=C.GP_GRID):
    """Level of a region = mean relative patch intensity of the 15x15 patches it covers, mapped by the thresholds."""
    x0, y0, x1, y1 = box
    s = 512 / n
    sub = grid[int(y0 // s):int(np.ceil(y1 / s)), int(x0 // s):int(np.ceil(x1 / s))]
    return int(np.digitize(sub.mean(), thresholds)) if sub.size else 0

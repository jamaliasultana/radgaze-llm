"""Data preparation.
  egd    : EGD metadata, 512px images, gaze heatmaps, MIMIC report library
  retgnn : RET-GNN gaze/image inputs
  mimx   : 100k extra MIMIC-CXR-JPG train studies (retrieval)"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from radgaze import config as C
from radgaze.metrics import mimic_findings, clean
from radgaze.metrics import clean


# ====================================================================================================
# prepare_data
# ====================================================================================================
# Step 1: build metadata, 512px images, expert-gaze duration heatmaps, and reference-report libraries.
#
# Outputs (under data/):
#   egd/meta.csv            dicom_id, study_id, patient_id, label, split(train/val/test), findings, clean
#   egd/img512/<dicom>.png  512x512 grayscale CXR
#   egd/gaze512/<dicom>.npy 512x512 float16 gaze heatmap in [0,1]  (sum_T T * Gaussian, sigma=2.5% diag)
#   iu/meta.csv, iu/img512/<id>.png
#   library/mimic_reports.csv  MIMIC-CXR train-split findings, excluding EGD val/test patients
#   library/iu_reports.csv     IU-Xray train-split reports
Image.MAX_IMAGE_PIXELS = None
S = 512


def mimic_txt(subject_id, study_id):
    sid = str(int(subject_id))
    return os.path.join(C.MIMIC_REPORTS, f"p{sid[:2]}", f"p{sid}", f"s{int(study_id)}.txt")


def read_findings(subject_id, study_id):
    f = mimic_txt(subject_id, study_id)
    if not os.path.exists(f):
        return ""
    with open(f) as fh:
        return mimic_findings(fh.read())


def gaze_heatmap(fx, W, H):
    """Duration matrix g[u,v]=T accumulated at 512x512, then Gaussian-smoothed (sigma = 2.5% of diag)."""
    g = np.zeros((S, S), np.float64)
    u = np.clip((fx["X_ORIGINAL"].values / W * S).astype(int), 0, S - 1)
    v = np.clip((fx["Y_ORIGINAL"].values / H * S).astype(int), 0, S - 1)
    ok = (fx["X_ORIGINAL"].values >= 0) & (fx["X_ORIGINAL"].values < W) & \
         (fx["Y_ORIGINAL"].values >= 0) & (fx["Y_ORIGINAL"].values < H)
    np.add.at(g, (v[ok], u[ok]), fx["FPOGD"].values[ok])
    sigma = 0.025 * np.hypot(W, H)
    g = gaussian_filter(g, sigma=(sigma * S / H, sigma * S / W))
    if g.max() > 0:
        g = (g - g.min()) / (g.max() - g.min())
    return g.astype(np.float16)


def prep_egd():
    out = os.path.join(C.DATA, "egd")
    os.makedirs(f"{out}/img512", exist_ok=True)
    os.makedirs(f"{out}/gaze512", exist_ok=True)
    df = pd.read_csv(C.EGD_SPLIT_CSV)                  # dicom_id, label, split (train / val / test)
    ms = pd.read_csv(f"{C.EGD_ROOT}/master_sheet.csv")[["dicom_id", "study_id", "patient_id"]]
    df = df.merge(ms, on="dicom_id", how="left")
    assert df.study_id.notna().all()
    df["src"] = [C.mimic_jpg(r.patient_id, r.study_id, r.dicom_id) for r in df.itertuples()]
    test_pat = set(df[df.split == "test"].patient_id)
    leak = df[(df.split != "test") & df.patient_id.isin(test_pat)]
    print(f"[egd] train/val cases sharing a patient with test: {len(leak)}")

    df["findings"] = [read_findings(r.patient_id, r.study_id) for r in df.itertuples()]
    print("[egd] empty findings:", (df.findings.str.len() < 5).sum())
    df["clean"] = [clean(t, "mimic") if len(t) > 4 else "" for t in df.findings]

    fx_all = pd.read_csv(f"{C.EGD_ROOT}/fixations.csv", usecols=["DICOM_ID", "FPOGD", "X_ORIGINAL", "Y_ORIGINAL"])
    fx_groups = dict(tuple(fx_all.groupby("DICOM_ID")))

    def work(r):
        im = Image.open(r.src).convert("L")
        W, H = im.size
        ip, gp = f"{out}/img512/{r.dicom_id}.png", f"{out}/gaze512/{r.dicom_id}.npy"
        if not os.path.exists(ip):
            im.resize((S, S), Image.BICUBIC).save(ip)
        if not os.path.exists(gp):
            np.save(gp, gaze_heatmap(fx_groups[r.dicom_id], W, H))
        return W, H, len(fx_groups[r.dicom_id])

    with ThreadPoolExecutor(16) as ex:
        res = list(tqdm(ex.map(work, df.itertuples()), total=len(df), desc="egd imgs+gaze"))
    df["W"], df["H"], df["n_fix"] = zip(*res)
    df.drop(columns="src").to_csv(f"{out}/meta.csv", index=False)
    print(df.groupby(["split", "label"]).size().unstack())
    return df


def prep_iu():
    out = os.path.join(C.DATA, "iu")
    os.makedirs(f"{out}/img512", exist_ok=True)
    ann = json.load(open(f"{C.IU_ROOT}/annotation.json"))
    rows = []
    for split, items in ann.items():
        for it in items:
            rows.append(dict(id=it["id"], split=split, findings=it["report"],
                             src=f"{C.IU_ROOT}/split_images/{split}/{it['id']}/0.png"))
    df = pd.DataFrame(rows)
    df["clean"] = [clean(t, "iu") for t in df.findings]

    def work(r):
        ip = f"{out}/img512/{r.id}.png"
        if not os.path.exists(ip):
            Image.open(r.src).convert("L").resize((S, S), Image.BICUBIC).save(ip)

    with ThreadPoolExecutor(16) as ex:
        list(tqdm(ex.map(work, df.itertuples()), total=len(df), desc="iu imgs"))
    df.drop(columns="src").to_csv(f"{out}/meta.csv", index=False)
    print(df.split.value_counts())
    df[df.split == "train"][["id", "findings"]].rename(columns={"id": "study_id"}).to_csv(
        C.p(C.DATA, "library", "iu_reports.csv"), index=False)


def prep_mimic_library(egd):
    sp = pd.read_csv(C.MIMIC_SPLIT_CSV)
    sp = sp[sp.split == "train"].drop_duplicates("study_id")
    excl = set(egd[egd.split.isin(["val", "test"])].patient_id.astype(int))
    sp = sp[~sp.subject_id.isin(excl)]
    print(f"[library] MIMIC train studies after excluding {len(excl)} EGD val/test patients: {len(sp)}")
    with ThreadPoolExecutor(32) as ex:
        fnd = list(tqdm(ex.map(lambda r: read_findings(r[0], r[1]), zip(sp.subject_id, sp.study_id)),
                        total=len(sp), desc="mimic reports"))
    sp = sp.assign(findings=fnd)
    sp = sp[sp.findings.str.len() > 10][["study_id", "subject_id", "findings"]]
    sp.to_csv(C.p(C.DATA, "library", "mimic_reports.csv"), index=False)
    print(f"[library] kept {len(sp)} reports")


# ====================================================================================================
# prepare_retgnn
# ====================================================================================================
# Outputs: data/egd/gnn_img/<dicom>.png, data/egd/gnn_gaze/<dicom>.npy

Image.MAX_IMAGE_PIXELS = None
SHORT = 512

def prep_retgnn():
    meta = pd.read_csv(os.path.join(C.DATA, "egd", "meta.csv"))
    fx = pd.read_csv(f"{C.EGD_ROOT}/fixations.csv", usecols=["DICOM_ID", "Time (in secs)", "X_ORIGINAL", "Y_ORIGINAL"])
    groups = dict(tuple(fx.groupby("DICOM_ID", sort=False)))
    oi, og = os.path.join(C.DATA, "egd", "gnn_img"), os.path.join(C.DATA, "egd", "gnn_gaze")
    os.makedirs(oi, exist_ok=True); os.makedirs(og, exist_ok=True)
    def work(r):
        src = C.mimic_jpg(r.patient_id, r.study_id, r.dicom_id)
        im = Image.open(src).convert("L")
        W, H = im.size
        s = SHORT / min(W, H)
        w, h = round(W * s), round(H * s)
        im.resize((w, h), Image.BICUBIC).save(f"{oi}/{r.dicom_id}.png")
        g = np.zeros((h, w), np.float32)
        d = groups[r.dicom_id]
        t = d["Time (in secs)"].values
        dt = np.concatenate([t[:1], np.diff(t)])            # RET-GNN: first = timestamp, then differences
        xs = np.clip((d["X_ORIGINAL"].values * s).astype(int), 0, w - 1)
        ys = np.clip((d["Y_ORIGINAL"].values * s).astype(int), 0, h - 1)
        for x, y, v in zip(xs, ys, dt):                      # overwrite semantics as in RET-GNN (gaze[y,x] = t)
            g[y, x] = v
        g = np.log(g + 0.01)
        g = ((g - g.min()) / (g.max() - g.min()) * 255).astype(np.uint8)
        np.save(f"{og}/{r.dicom_id}.npy", g)

    with ThreadPoolExecutor(16) as ex:
        list(tqdm(ex.map(work, meta.itertuples()), total=len(meta)))


# ====================================================================================================
# prepare_mimic_extra
# ====================================================================================================
JPG = os.path.join(os.path.dirname(C.MIMIC_SPLIT_CSV), "files")
META = os.path.join(os.path.dirname(C.MIMIC_SPLIT_CSV), "mimic-cxr-2.0.0-metadata.csv.gz")


def prep_mimx():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100000)
    a = ap.parse_args()
    out = C.ds_dir("mimx")
    os.makedirs(f"{out}/img512", exist_ok=True)

    lib = pd.read_csv(os.path.join(C.DATA, "library", "mimic_reports.csv"))   # train split, EGD val/test excluded
    egd = pd.read_csv(os.path.join(C.DATA, "egd", "meta.csv"))
    lib = lib[~lib.study_id.isin(set(egd.study_id))]
    md = pd.read_csv(META, usecols=["dicom_id", "study_id", "ViewPosition"])
    md = md[md.ViewPosition.isin(["PA", "AP"])]
    md["pa"] = (md.ViewPosition == "PA").astype(int)
    md = md.sort_values(["study_id", "pa", "dicom_id"], ascending=[True, False, True]).drop_duplicates("study_id")
    df = lib.merge(md[["dicom_id", "study_id", "ViewPosition"]], on="study_id")
    print(f"eligible studies with a frontal image: {len(df)}")
    df = df.sample(n=min(a.n, len(df)), random_state=C.SEED).reset_index(drop=True)
    df["split"] = "train"
    df["clean"] = [clean(t, "mimic") for t in df.findings]

    def work(r):
        ip = f"{out}/img512/{r.dicom_id}.png"
        if os.path.exists(ip):
            return True
        sid = str(int(r.subject_id))
        src = os.path.join(JPG, f"p{sid[:2]}", f"p{sid}", f"s{int(r.study_id)}", f"{r.dicom_id}.jpg")
        try:
            im = Image.open(src)
            im.draft("L", (1024, 1024))          # fast JPEG decode at reduced scale
            im.convert("L").resize((512, 512), Image.BICUBIC).save(ip)
            return True
        except Exception as e:
            print("fail", src, e)
            return False

    df = df.sort_values(["subject_id", "study_id"]).reset_index(drop=True)
    with ThreadPoolExecutor(8) as ex:
        ok = list(tqdm(ex.map(work, df.itertuples()), total=len(df), desc="mimx img512"))
    df = df[ok]
    df.to_csv(f"{out}/meta.csv", index=False)
    print(f"saved {len(df)} studies ({df.ViewPosition.value_counts().to_dict()}), "
          f"{df.subject_id.nunique()} patients")


def prep_all_egd():
    egd = prep_egd()
    if os.path.exists(C.IU_ROOT):  # IU-Xray is optional for the MIMIC results
        prep_iu()
    prep_mimic_library(egd)


STAGES = {"egd": prep_all_egd, "retgnn": prep_retgnn, "mimx": prep_mimx}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        sys.exit(f"usage: python {sys.argv[0]} {{egd|retgnn|mimx}} [options]")
    STAGES[sys.argv.pop(1)]()

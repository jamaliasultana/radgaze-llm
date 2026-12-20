"""Report-generation LLM.
  train    : QLoRA training
  generate : two-pass generation + metrics"""

import argparse
import dataclasses
import json
import math
import os
import random
import sys
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from radgaze import config as C
from radgaze.llm import build_inputs, load_image, load_model
from radgaze.llm import PromptCfg, pass1_target, pass1_user, pass2_target, pass2_user
from radgaze.llm import generate, load_image, load_model
from radgaze.metrics import ce_metrics, nlg_metrics
from radgaze.llm import extract_report, pass1_user, pass2_user


# ====================================================================================================
# train_llm
# ====================================================================================================
# Step 8: QLoRA finetuning of Llama-3.2-11B-Vision by minimising the report NLL.
def cfg_from_args(a):
    return PromptCfg(use_global=not a.no_global, use_gaze=not a.no_gaze_prompt, use_anatomy=not a.no_anatomy,
                     cot=not a.no_cot, rag=not a.no_rag, react=not a.no_react, use_ref=not a.no_ref,
                     use_findings=not a.no_findings)


def add_cfg_args(ap):
    ap.add_argument("--two_view", action="store_true", help="IU: frontal|lateral composite image input")
    ap.add_argument("--gdir", default="gcxr", help="G-CXR image folder under data/<ds>/")
    for f in ["no_global", "no_gaze_prompt", "no_anatomy", "no_cot", "no_rag", "no_react", "no_ref", "no_findings"]:
        ap.add_argument(f"--{f}", action="store_true")


def make_examples(recs, cfg, ds):
    ex = []
    for r in recs:
        if len(r["gt"].strip()) < 5:
            continue
        ex.append((ds, r["key"], pass1_user(r, cfg), pass1_target(r, cfg)))
        if cfg.react:
            draft = r["rag"][0] if r["rag"] else "No acute cardiopulmonary process."
            ex.append((ds, r["key"], pass2_user(r, cfg, draft), pass2_target(r, cfg)))
    return ex


def train_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", choices=["egd", "iu", "joint"], required=True)
    ap.add_argument("--prompts", default=None, help="prompts jsonl (default outputs/prompts_<ds>.jsonl)")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--name", default=None)
    ap.add_argument("--rank", type=int, default=16, help="LoRA rank (alpha = 2 x rank)")
    ap.add_argument("--ref_drop", type=float, default=0.0,
                    help="probability of hiding the RAG reference reports in a training example (forces use of the other prompts)")
    ap.add_argument("--init", default=None, help="LoRA adapter to continue from (e.g. MIMIC adapter for IU)")
    add_cfg_args(ap)
    a = ap.parse_args()
    cfg = cfg_from_args(a)
    C.IU_TWO_VIEW = a.two_view
    C.GCXR_DIR = a.gdir
    random.seed(0); torch.manual_seed(0)
    name = a.name or f"llm_{a.ds}_{cfg.tag}"
    od = os.path.join(C.OUT, name)
    os.makedirs(od, exist_ok=True)
    tr, va, tr_nr = [], [], []
    cfg_nr = dataclasses.replace(cfg, rag=False)
    for ds in (["egd", "iu"] if a.ds == "joint" else [a.ds]):
        recs = [json.loads(l) for l in open(a.prompts or os.path.join(C.OUT, f"prompts_{ds}.jsonl"))]
        tr += make_examples([r for r in recs if r["split"] == "train"], cfg, ds)
        if a.ref_drop > 0:
            tr_nr += make_examples([r for r in recs if r["split"] == "train"], cfg_nr, ds)
        va += make_examples([r for r in recs if r["split"] == "val"], cfg, ds)[:60 if a.ds != "joint" else 30]
    print(f"[{name}] train examples={len(tr)} val examples={len(va)}")

    model, proc = load_model(adapter=a.init, train=True, r=a.rank, alpha=2 * a.rank)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = math.ceil(len(tr) * a.epochs / a.accum)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    def nll(ex):
        ds, key, u, t = ex
        enc = build_inputs(proc, load_image(ds, key), u, t).to(model.device)
        return model(**enc).loss

    @torch.no_grad()
    def val_loss():
        model.eval()
        l = sum(nll(e).item() for e in va) / max(1, len(va))
        model.train()
        return l

    log = open(f"{od}/train_log.jsonl", "a")
    best, step, micro = 1e9, 0, 0
    order = []
    n_micro = int(len(tr) * a.epochs)
    while len(order) < n_micro:
        order += random.sample(range(len(tr)), len(tr))
    order = order[:n_micro]
    model.train()
    run = 0.0
    for i, idx in enumerate(tqdm(order, desc="qlora")):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ex = tr_nr[idx] if (tr_nr and random.random() < a.ref_drop) else tr[idx]
            loss = nll(ex) / a.accum
        loss.backward()
        run += loss.item()
        if (i + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                log.write(json.dumps(dict(step=step, loss=run / 20, lr=sched.get_last_lr()[0])) + "\n"); log.flush()
                run = 0.0
            if step % max(1, steps // 6) == 0 or step == steps:
                vl = val_loss()
                log.write(json.dumps(dict(step=step, val_nll=vl)) + "\n"); log.flush()
                print(f"step {step}/{steps} val_nll={vl:.4f}", flush=True)
                if vl < best:
                    best = vl
                    model.save_pretrained(f"{od}/adapter")
    json.dump(dict(cfg=cfg.__dict__, best_val_nll=best, args=vars(a)), open(f"{od}/meta.json", "w"), indent=1)


# ====================================================================================================
# generate
# ====================================================================================================


def ds_name(ds):
    return "iu" if ds == "iu" else "mimic"


def mbr_select(cands, ds):
    """Minimum-Bayes-risk choice: the candidate with the highest mean BLEU-2+BLEU-4 against the other candidates."""
    from pycocoevalcap.bleu.bleu import Bleu
    from radgaze.metrics import clean
    cl = [clean(c, ds) or "." for c in cands]
    best, bs = 0, -1.0
    for i, h in enumerate(cl):
        sc = 0.0
        for j, r in enumerate(cl):
            if i != j:
                b, _ = Bleu(4).compute_score({0: [r]}, {0: [h]}, verbose=0)
                sc += b[1] + b[3]
        if sc > bs:
            best, bs = i, sc
    return cands[best]


def generate_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", choices=["egd", "iu"], required=True)
    ap.add_argument("--adapter", default=None, help="LoRA dir; None = zero-shot base model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--key", default="", help="dicom_id: generate the report for this one image only")
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--rep", type=float, default=1.0)
    ap.add_argument("--max_new", type=int, default=320)
    ap.add_argument("--ce", action="store_true")
    ap.add_argument("--mbr", type=int, default=0, help="final pass: greedy + N samples, pick MBR (BLEU consensus)")
    ap.add_argument("--nrng", type=int, default=0, help="no_repeat_ngram_size (0 = off)")
    ap.add_argument("--min_report", type=int, default=0, help="min report tokens before EOS is allowed")
    add_cfg_args(ap)
    a = ap.parse_args()
    cfg = cfg_from_args(a)
    C.IU_TWO_VIEW = a.two_view
    C.GCXR_DIR = a.gdir
    od = os.path.join(C.OUT, a.out)
    os.makedirs(od, exist_ok=True)
    recs = [json.loads(l) for l in open(a.prompts or os.path.join(C.OUT, f"prompts_{a.ds}.jsonl"))]
    recs = [r for r in recs if r["split"] == a.split and len(r["gt"].strip()) >= 5]
    if a.key:
        recs = [r for r in recs if r["key"] == a.key]
        if not recs:
            sys.exit(f"{a.key} not in the {a.split} split of the prompts file")
    if a.limit:
        recs = recs[:a.limit]
    path = f"{od}/gen_{a.split}.jsonl"
    done = {json.loads(l)["key"]: json.loads(l) for l in open(path)} if os.path.exists(path) else {}
    model, proc = load_model(adapter=a.adapter)
    with open(path, "a") as f:
        for r in tqdm(recs, desc=a.out):
            if r["key"] in done:
                continue
            img = load_image(a.ds, r["key"])
            raw1 = generate(model, proc, img, pass1_user(r, cfg), a.max_new, a.beams, a.rep,
                            a.min_report, "Report:", a.nrng)
            draft = extract_report(raw1)
            o = dict(key=r["key"], raw1=raw1, draft=draft, final=draft, gt=r["gt"])
            if cfg.react:
                raw2 = generate(model, proc, img, pass2_user(r, cfg, draft), a.max_new, a.beams, a.rep,
                                a.min_report, "Final report:", a.nrng, a.mbr)
                if a.mbr:
                    cands = [extract_report(x, final=True) or draft for x in raw2]
                    o["cands"] = cands
                    o["final"] = mbr_select(cands + [draft], ds_name(a.ds))
                    raw2 = raw2[0]
                else:
                    o["final"] = extract_report(raw2, final=True) or draft
                o["raw2"] = raw2
            done[r["key"]] = o
            f.write(json.dumps(o) + "\n"); f.flush()
    rows = [done[r["key"]] for r in recs]
    if a.key:
        print("Generated report:", rows[0]["final"], "\nGround truth:", rows[0]["gt"], sep="\n")
        return
    gts, res = [x["gt"] for x in rows], [x["final"] for x in rows]
    ds = "iu" if a.ds == "iu" else "mimic"
    m = nlg_metrics(gts, res, ds)
    if cfg.react:
        m["draft"] = nlg_metrics(gts, [x["draft"] for x in rows], ds)
    if a.ce:
        m.update(ce_metrics(gts, res))
    m.update(n=len(rows), cfg=cfg.__dict__, args=vars(a))
    json.dump(m, open(f"{od}/results_{a.split}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in m.items() if k not in ("args",)}, indent=1))


STAGES = {"train": train_main, "generate": generate_main}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        sys.exit(f"usage: python {sys.argv[0]} {{train|generate}} [options]")
    STAGES[sys.argv.pop(1)]()

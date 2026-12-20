"""Prompt construction and the Llama-3.2-Vision QLoRA model (loading, inputs, generation)."""

from dataclasses import dataclass
import os
import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, MllamaForConditionalGeneration
from . import config as C


# ====================================================================================================
# prompts
# ====================================================================================================
# Three-prong structured prompt R_p with CoT, RAG and ReAct variants + training targets.
#
# R_p = "The chest X-ray has been diagnosed as C_p. Generate a detailed radiology report based on the following
#        findings: A_p, and impression: G_p."
# Flags switch each prompt part on or off.
SYSTEM = "You are an expert radiologist. Write the FINDINGS section of a chest X-ray report."


@dataclass
class PromptCfg:
    use_global: bool = True     # C_p
    use_gaze: bool = True       # G_p
    use_anatomy: bool = True    # A_p
    cot: bool = True
    rag: bool = True
    react: bool = True
    use_ref: bool = True        # reference-report library (A_p retrieval + RAG); False -> no references
    use_findings: bool = True   # predicted-findings line (only if the record has "fp")

    @property
    def tag(self):
        f = lambda b: "1" if b else "0"
        return (f"G{f(self.use_global)}Z{f(self.use_gaze)}A{f(self.use_anatomy)}"
                f"_cot{f(self.cot)}rag{f(self.rag)}react{f(self.react)}ref{f(self.use_ref)}")


def _ap(rec, cfg):
    if not cfg.use_ref:  # no reference library: anatomy prompt lists the salient regions only
        return "; ".join(rec["regions"]) or "no salient region"
    return " ".join(f"{reg}: {s}" for reg, s in rec["ap"]) or "no salient region"


def _gp(rec):
    return "; ".join(f"{reg}: {lvl}" for reg, lvl in rec["gp"]) or "no high-priority region"


def _fp(rec, cfg):
    if not (cfg.use_findings and "fp" in rec):
        return ""
    return ", ".join(rec["fp"]) or "no acute finding"


def _rf(rec):
    """Region-level findings (scripts/16 FG-CXR region classifier, 07c); only if the record has "rf"."""
    if "rf" not in rec:
        return ""
    return "; ".join(rec["rf"]) or "no regional abnormality"


def core_prompt(rec, cfg):
    parts = []
    if cfg.use_global:
        parts.append(f"The chest X-ray has been diagnosed as {C.CLASS_TEXT[rec['cp']]}.")
    if _fp(rec, cfg):
        parts.append(f"An image classifier predicts these findings: {_fp(rec, cfg)}.")
    if _rf(rec):
        parts.append(f"A region classifier predicts: {_rf(rec)}.")
    body = "Generate a detailed radiology report"
    clauses = []
    if cfg.use_anatomy:
        clauses.append(f"based on the following findings: {_ap(rec, cfg)}")
    if cfg.use_gaze:
        clauses.append(f"impression: {_gp(rec)}")
    if clauses:
        body += " " + ", and ".join(clauses)
    parts.append(body + ".")
    return " ".join(parts)


def rag_block(rec, cfg):
    if not (cfg.rag and cfg.use_ref and rec["rag"]):
        return ""
    refs = "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(rec["rag"]))
    return f"\nReference reports from similar cases (for wording and grounding only):\n{refs}"


COT_INSTR = ("\nThink step by step: Step 1 - list the high-priority regions and their abnormality level. "
             "Step 2 - relate them to the diagnosis. Step 3 - write the final findings, one sentence per anatomical "
             "region (lungs, pleura, heart, mediastinum, bones). Answer in the format:\nReasoning: ...\nReport: ...")
PLAIN_INSTR = "\nAnswer with the report only, in the format:\nReport: ..."


def pass1_user(rec, cfg):
    return core_prompt(rec, cfg) + rag_block(rec, cfg) + (COT_INSTR if cfg.cot else PLAIN_INSTR)


def cot_reasoning(rec, cfg):
    """Deterministic step-wise reasoning target built only from prompt inputs (no GT leakage)."""
    s1 = "; ".join(f"{reg} ({lvl})" for reg, lvl in rec["gp"]) if cfg.use_gaze else ", ".join(rec["regions"])
    s2 = f"findings should be consistent with {C.CLASS_TEXT[rec['cp']]}" if cfg.use_global else "no prior diagnosis given"
    if _fp(rec, cfg):
        s2 += f"; check the predicted findings ({_fp(rec, cfg)})"
    if _rf(rec):
        s2 += f"; check the region findings ({_rf(rec)})"
    return f"Reasoning: Step 1 - {s1 or 'no salient region'}. Step 2 - {s2}. Step 3 - describe each region."


def pass1_target(rec, cfg):
    rep = " ".join(rec["gt"].split())
    return (cot_reasoning(rec, cfg) + "\n" if cfg.cot else "") + f"Report: {rep}"


def pass2_user(rec, cfg, draft):
    """ReAct-style self-refinement: Thought -> Action (check vs evidence) -> Observation -> Final."""
    ev = core_prompt(rec, cfg) + rag_block(rec, cfg)
    return (f"Evidence:\n{ev}\n\nDraft report:\n{draft}\n\n"
            "Refine the draft with Reason+Act: Thought - which draft statements are unsupported or missing given the "
            "evidence and image? Action - check each anatomical region. Observation - note corrections. Then give the "
            "corrected report.\nAnswer in the format:\nThought: ...\nFinal report: ...")


def pass2_target(rec, cfg):
    rep = " ".join(rec["gt"].split())
    return "Thought: verified each region against the evidence and corrected the draft.\nFinal report: " + rep


def extract_report(text, final=False):
    key = "Final report:" if final else "Report:"
    if key in text:
        text = text.split(key, 1)[1]
    for stop in ["\nThought:", "\nReasoning:", "<|eot_id|>"]:
        text = text.split(stop)[0]
    return " ".join(text.split()).strip()


# ====================================================================================================
# llm
# ====================================================================================================
# Llama-3.2-11B-Vision-Instruct with 4-bit QLoRA: multimodal prompt constructor M(.) + NLL training.
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def load_model(adapter=None, train=False, r=16, alpha=32, dropout=0.05):
    from peft import LoraConfig, PeftModel, get_peft_model
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = MllamaForConditionalGeneration.from_pretrained(C.LLAMA, quantization_config=bnb,
                                                           torch_dtype=torch.bfloat16, device_map={"": 0})
    proc = AutoProcessor.from_pretrained(C.LLAMA)
    if train:
        # Only the language model is LoRA-tuned: freeze everything, enable checkpointing, and make only the LM's
        # input embeddings require grad (the frozen vision tower then keeps no autograd graph -> much less memory).
        for prm in model.parameters():
            prm.requires_grad_(False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model.language_model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True))
        if adapter:
            model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
        else:
            model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                                                     target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
        model.print_trainable_parameters()
    elif adapter:
        model = PeftModel.from_pretrained(model, adapter)
        model.eval()
    return model, proc


def load_image(ds, key, size=560):
    if ds == "iu" and C.IU_TWO_VIEW:  # frontal Grad-CAM | lateral, 1120x560 (two Mllama tiles)
        return Image.open(os.path.join(C.ds_dir(ds), "gcxr2", f"{key}.png")).convert("RGB")
    return Image.open(os.path.join(C.ds_dir(ds), C.GCXR_DIR, f"{key}.png")).convert("RGB").resize((size, size))


def build_inputs(proc, image, user_text, target=None, max_len=1536):
    """M(R_p): chat-formatted image + text. If target is given, returns labels with prompt tokens masked."""
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": SYSTEM + "\n" + user_text}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True)
    if target is None:
        return proc(images=image, text=prompt, return_tensors="pt", add_special_tokens=False)
    full = prompt + target + "<|eot_id|>"
    enc = proc(images=image, text=full, return_tensors="pt", add_special_tokens=False)
    n_prompt = proc(images=image, text=prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].shape[1]
    labels = enc["input_ids"].clone()
    labels[:, :n_prompt] = -100
    if enc["input_ids"].shape[1] > max_len:  # truncate from the right (targets are short; prompts dominate)
        for k in ("input_ids", "attention_mask", "cross_attention_mask"):
            if k in enc:
                enc[k] = enc[k][:, :max_len]
        labels = labels[:, :max_len]
    enc["labels"] = labels
    return enc


@torch.no_grad()
class MinReportLen:
    """Block EOS until the text after `key` has at least `n` tokens (counters the short, mode-seeking greedy output)."""

    def __init__(self, tok, start, key, n, eos):
        self.tok, self.start, self.key, self.n, self.eos = tok, start, key, n, eos

    def __call__(self, input_ids, scores):
        for b in range(input_ids.shape[0]):  # per beam
            txt = self.tok.decode(input_ids[b, self.start:], skip_special_tokens=True)
            if self.key not in txt or len(self.tok(txt.split(self.key, 1)[1], add_special_tokens=False).input_ids) < self.n:
                scores[b, self.eos] = -float("inf")
        return scores


class NoRepeatGenerated:
    """no_repeat_ngram restricted to generated tokens (HF's version also blocks n-grams copied from the prompt)."""

    def __init__(self, start, n):
        self.start, self.n = start, n

    def __call__(self, input_ids, scores):
        for b in range(input_ids.shape[0]):
            g = input_ids[b, self.start:].tolist()
            if len(g) < self.n:
                continue
            prefix = tuple(g[-(self.n - 1):])
            for i in range(len(g) - self.n + 1):
                if tuple(g[i:i + self.n - 1]) == prefix:
                    scores[b, g[i + self.n - 1]] = -float("inf")
        return scores


def generate(model, proc, image, user_text, max_new_tokens=320, num_beams=1, repetition_penalty=1.0,
             min_report=0, key="Report:", nrng=0, n_samples=0, temperature=0.7):
    """Greedy/beam decode; if n_samples>0 returns [greedy] + n_samples nucleus samples (for MBR selection)."""
    from transformers import LogitsProcessorList
    enc = build_inputs(proc, image, user_text).to(model.device)
    lp = LogitsProcessorList()
    if nrng:
        lp.append(NoRepeatGenerated(enc["input_ids"].shape[1], nrng))
    if min_report:
        eos = model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        lp.append(MinReportLen(proc.tokenizer, enc["input_ids"].shape[1], key, min_report, eos))
    kw = dict(max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty,
              pad_token_id=proc.tokenizer.eos_token_id, logits_processor=lp)
    out = model.generate(**enc, num_beams=num_beams, do_sample=False, **kw)
    first = proc.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    if not n_samples:
        return first
    outs = [first]
    for _ in range(n_samples):  # one at a time: the logits processors assume batch rows = 1 sequence each
        o = model.generate(**enc, do_sample=True, temperature=temperature, top_p=0.9, **kw)
        outs.append(proc.decode(o[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return outs

# RadGaze-LLM

This repository is the code and weights for RadGaze-LLM: Anatomical Region-Grounded Radiology Report Generation via Learning From Expert Gaze for MIMIC dataset. 

## Method

The model runs in three stages: graph-based classification, retrieval and prompting, then report generation.

Classification and attention maps
1. GCN. A graph network trained on expert gaze (pViG-Ti with a GAT block and an attention head). We use the AUC-best checkpoint.
2. Outputs. The GCN predicts the diagnosis and produces a Grad-CAM visual attention map (VAM).
3. G-CXR image. The X-ray is weighted by the VAM.

Retrieval and prompts
4. Retriever. BiomedCLIP, fine-tuned on G-CXR region crop, report sentence.
5. Prompt. It has three parts:
   - Cp, the GCN diagnosis;
   - Gp, gaze levels for each anatomical region;
   - Ap, anatomy sentences chosen with BiomedCLIP.
6. Findings line. A 14-label classifier on RAD-DINO embeddings adds the line "An image classifier predicts these findings: …".

Report generation
7. LLM. Llama-3.2-11B-Vision-Instruct with QLoRA (r 16, 3 epochs). It writes a CoT+RAG draft, then a ReAct revision.

## Environment

```bash
conda env create -f environment.yml
conda activate radgaze_llm
hf auth login        # needs access to meta-llama/Llama-3.2-11B-Vision-Instruct (gated model)
```

## Data

All datasets need credentialed access on PhysioNet. 

| Variable | Dataset |
|---|---|
| `EGD_ROOT` | [Eye Gaze Data for Chest X-rays 1.0.0](https://physionet.org/content/egd-cxr/1.0.0/) (`master_sheet.csv`, `fixations.csv`) |
| `MIMIC_REPORTS` | [MIMIC-CXR 2.1.0](https://physionet.org/content/mimic-cxr/2.1.0/) `files/` folder (reports) |
| `MIMIC_SPLIT_CSV` | [MIMIC-CXR-JPG 2.1.0](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) `mimic-cxr-2.0.0-split.csv.gz` (its folder also needs `mimic-cxr-2.0.0-metadata.csv.gz` and `files/`) |
| `PVIG_TI_CKPT` | pViG-Ti ImageNet checkpoint `pvig_ti_78.5.pth.tar` ([Vision GNN](https://github.com/huawei-noah/Efficient-AI-Backbones)). Only needed to retrain the GCN. |
| `MIMX_DIR` | (optional) where to write the 100k extra MIMIC studies, about 75 GB. Default: `data/mimx`. |

## Run

```bash
bash run_with_weights.sh
bash run_full.sh
python scripts/postprocess.py run <run>    
```

## Inference

Test-set performance with the released weights (BLEU, ROUGE-L, METEOR and clinical efficacy on the 107 test images):

```bash
bash run_with_weights.sh
cat outputs/final_egd_fp_rwA_pf_k1.25/results_test.json
```

Report for one image (use any `dicom_id` from the test split in `splits/egd_split.csv`). Run steps 1–4 of `run_with_weights.sh` once first, which build the G-CXR images and prompts; then:

```bash
python scripts/report_llm.py generate --ds egd --split test --key <dicom_id> \
    --prompts outputs/prompts_egd_fp.jsonl --adapter outputs/llm_egd_fp/adapter \
    --out one_image --min_report 60 --nrng 6
python scripts/postprocess.py run one_image
```

The second command applies rewrite and fill-in, then prints the final report and the ground truth (also saved in `outputs/one_image_rwA_pf_k1.25/gen_test.jsonl`).

## Citation

Paper: [RadGaze-LLM: Anatomical Region-Grounded Radiology Report Generation via Learning From Expert Gaze](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=11515459) (ISBI 2026)

```bibtex
@inproceedings{sultana2026radgaze,
  title     = {{RadGaze-LLM}: Anatomical Region-Grounded Radiology Report Generation via Learning From Expert Gaze},
  author    = {Sultana, Jamalia and Qin, Ruwen and Yin, Zhaozheng},
  booktitle = {2026 IEEE 23rd International Symposium on Biomedical Imaging (ISBI)},
  pages     = {1--5},
  year      = {2026},
  month     = apr,
  publisher = {IEEE},
  doi       = {10.1109/ISBI61048.2026.11515459}
}
```

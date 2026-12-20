#!/bin/bash
set -e
cd "$(dirname "$0")"
PY=python
mkdir -p outputs logs
cp -r --update=none weights/* outputs/        # RET-GNN, BiomedCLIP retriever, findings-classifier predictions, LLM adapter

# 1. data
$PY scripts/prepare_data.py egd     > logs/prep_egd.log 2>&1
$PY scripts/prepare_data.py retgnn  > logs/prep_retgnn.log 2>&1
$PY scripts/prepare_data.py mimx    > logs/prep_mimx.log 2>&1
# 2. anatomy masks and RET-GNN prediction + Grad-CAM
$PY scripts/regions_vam.py segment --ds egd mimx > logs/segment.log 2>&1
$PY scripts/regions_vam.py vam --ckpt outputs/retgnn/best_auc.pt --ds egd mimx > logs/vam.log 2>&1
# 3. sentence library, embedded with the released BiomedCLIP
$PY scripts/retrieval.py library --stage sentences --lib mimic > logs/library.log 2>&1
$PY scripts/retrieval.py library --stage embed --lib mimic --weights outputs/retrieval_egd/biomedclip.pt >> logs/library.log 2>&1
# 4. prompts (Cp / Ap / Gp)
$PY scripts/build_prompts.py --ds egd  > logs/prompts.log 2>&1
$PY scripts/findings.py add           > logs/findings_add.log 2>&1
# 5. generate the test reports
$PY scripts/report_llm.py generate --ds egd --split test --ce --prompts outputs/prompts_egd_fp.jsonl \
    --adapter outputs/llm_egd_fp/adapter --out final_egd_fp --min_report 60 --nrng 6 > logs/generate.log 2>&1
# 6. post-processing
$PY scripts/postprocess.py run final_egd_fp

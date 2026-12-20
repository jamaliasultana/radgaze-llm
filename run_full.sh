#!/bin/bash
set -e
cd "$(dirname "$0")"
PY=python
mkdir -p outputs logs
# 1. data
$PY scripts/prepare_data.py egd     > logs/prep_egd.log 2>&1
$PY scripts/prepare_data.py retgnn  > logs/prep_retgnn.log 2>&1
$PY scripts/prepare_data.py mimx    > logs/prep_mimx.log 2>&1
# 2. RET-GNN (seed 4, AUC-best checkpoint), masks, Grad-CAM
$PY scripts/train_retgnn.py --seed 4 --epochs 100 --name retgnn > logs/train_retgnn.log 2>&1
$PY scripts/regions_vam.py segment --ds egd mimx > logs/segment.log 2>&1
$PY scripts/regions_vam.py vam --ckpt outputs/retgnn/best_auc.pt --ds egd mimx > logs/vam.log 2>&1
# 3. retrieval (BiomedCLIP finetune)
$PY scripts/retrieval.py library --stage sentences --lib mimic > logs/library.log 2>&1
$PY scripts/retrieval.py train --ds egd > logs/retrieval.log 2>&1
# 4. prompts, then the 14-label findings classifier and the findings line
$PY scripts/build_prompts.py --ds egd  > logs/prompts.log 2>&1
$PY scripts/findings.py label egd mimx > logs/findings_label.log 2>&1
$PY scripts/findings.py train          > logs/findings_train.log 2>&1
$PY scripts/findings.py add            > logs/findings_add.log 2>&1
# 5. LLM
FP="--prompts outputs/prompts_egd_fp.jsonl"
run() {  
  local n=$1 out=$2; shift 2
  $PY scripts/report_llm.py train --ds egd $FP --name $n "$@" > logs/train_$n.log 2>&1
  $PY scripts/report_llm.py generate --ds egd --split test --ce $FP --adapter outputs/$n/adapter --out $out \
      --min_report 60 --nrng 6 "$@" > logs/gen_$out.log 2>&1
  $PY scripts/postprocess.py run $out
}
run llm_egd_fp           final_egd_fp
run llm_egd_none      gen_egd_none       --no_cot --no_rag --no_react
run llm_egd_cot       gen_egd_cot        --no_rag --no_react
run llm_egd_cot_rag   gen_egd_cot_rag    --no_react
run llm_egd_cot_react gen_egd_cot_react  --no_rag

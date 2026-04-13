#!/usr/bin/env bash

set -euo pipefail

# Choose one checkpoint per vulnerability.
RE_MODEL="${RE_MODEL:-}"
TP_MODEL="${TP_MODEL:-}"
DE_MODEL="${DE_MODEL:-}"
OF_MODEL="${OF_MODEL:-}"

# Supports either a folder (default) or a .jsonl file.
EVAL_ROOT="${EVAL_ROOT:-Evaluation_Dataset}"

MODELS=()
if [[ -n "$RE_MODEL" ]]; then MODELS+=("$RE_MODEL"); fi
if [[ -n "$TP_MODEL" ]]; then MODELS+=("$TP_MODEL"); fi
if [[ -n "$DE_MODEL" ]]; then MODELS+=("$DE_MODEL"); fi
if [[ -n "$OF_MODEL" ]]; then MODELS+=("$OF_MODEL"); fi

if [[ ${#MODELS[@]} -eq 0 ]]; then
  echo "No models provided via RE_MODEL/TP_MODEL/DE_MODEL/OF_MODEL."
  echo "Example:" 
  echo '  RE_MODEL=checkpoint/for_dachuang/reentrancy_273_directlly_from_dataset_0.9876543209876543.pt \'
  echo '  TP_MODEL=checkpoint/for_dachuang/timestamp_349_directlly_from_dataset_0.8846153846153846.pt \'
  echo '  DE_MODEL=checkpoint/for_dachuang/delegatecall_196_directlly_from_dataset_0.9827586206896551.pt \'
  echo '  OF_MODEL=checkpoint/for_dachuang/integeroverflow_275_directlly_from_dataset_0.9146341463414634.pt \'
  echo '  EVAL_ROOT=Evaluation_Dataset/cleaned_smart_contract_vulnerabilities.jsonl \'
  echo "  bash run_evaluation.sh"
  exit 1
fi

python evaluate_checkpoints.py \
  --eval-root "$EVAL_ROOT" \
  --tokenizer microsoft/CodeGPT-small-java-adaptedGPT2 \
  --models "${MODELS[@]}"

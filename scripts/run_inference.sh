#!/usr/bin/env bash
# Collect every vote used in the paper (GPU). Each step resumes where it stopped: ids already written are skipped.
# Requirements: the Python packages of requirements.txt; the model weights under $MODELS (one folder per model, any depth,
# e.g. models/Qwen2.5-7B-Instruct, models/OLMo-2-1124-7B-Instruct, models/Qwen2.5-32B-Instruct, models/OLMo-2-0325-32B-Instruct,
# models/Qwen2.5-1.5B-Instruct, models/Qwen2.5-0.5B-Instruct for the known-answer tests); microsoft/deberta-large-mnli in $NLI.
# The DWIE documents must first be rebuilt with scripts/restore_dwie.py (the article text is not redistributed).
# One 32B model needs one 80 GB GPU. Run times on NVIDIA A800 GPUs are given in the paper (Section VII-F).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"; MODELS="$(realpath "${MODELS:-models}")"; NLI="$(realpath "${NLI:-models/deberta-large-mnli}")"; OUT="$(realpath -m "${OUT:-work/new_votes}")"
D="$(realpath work/data)"
[ -s "$D/P5/docsP5.json" ] || { echo "work/data/P5/docsP5.json missing: run scripts/restore_dwie.py first"; exit 1; }
mkdir -p "$OUT/p5" "$OUT/p4b" "$OUT/p6"
export P5_MODELS_ROOT="$MODELS" P4B_MODELS_ROOT="$MODELS" P6_MODELS_ROOTS="$MODELS" P5_NLI_DIR="$NLI" P4B_NLI_DIR="$NLI"
cd src
# 1. Known-answer tests of the scoring pipeline (Qwen2.5-0.5B), as before each run of the paper
$PY p5_run.py check --models Q0.5 --out "$OUT/p5/check" --data "$D/P5"
# 2. DWIE, Qwen-7B, OLMo-7B, Qwen-1.5B: similar entities for the entity intervention of Wang et al., then the strict, base,
#    renamed, Wang, and probe views, then the NLI verifier
$PY p5_run.py neigh --models Q7,O7,Q1.5 --out "$OUT/p5" --data "$D/P5" --neigh_dir "$OUT/p5"
$PY p5_run.py full  --models Q7,O7,Q1.5 --out "$OUT/p5" --data "$D/P5" --neigh_dir "$OUT/p5"
$PY p5_run.py nli   --models - --out "$OUT/p5" --data "$D/P5"
# 3. Re-DocRED, same three models and the NLI verifier
$PY p4b_run.py full --models Q7,O7,Q1.5 --out "$OUT/p4b" --data "$D/P4b"
$PY p4b_run.py nli  --models - --out "$OUT/p4b" --data "$D/P4b"
# 4. Second run: the two 32B models (all views) and the opinion prompt for the three smaller models
$PY p6_run.py neigh --models Q32,O32 --corpus P5 --views wang --out "$OUT/p6" --data "$D" --neigh_dir "$OUT/p6"
$PY p6_run.py full --models Q32,O32 --corpus P5  --views strict,base,ren,wang,probe,opin --out "$OUT/p6" --data "$D" --neigh_dir "$OUT/p6"
$PY p6_run.py full --models Q32,O32 --corpus P4b --views strict,base,ren,probe,opin      --out "$OUT/p6" --data "$D" --neigh_dir "$OUT/p6"
$PY p6_run.py full --models Q7,O7,Q1.5 --corpus P5  --views opin --out "$OUT/p6" --data "$D" --neigh_dir "$OUT/p6"
$PY p6_run.py full --models Q7,O7,Q1.5 --corpus P4b --views opin --out "$OUT/p6" --data "$D" --neigh_dir "$OUT/p6"
# 5. Analysis of the new votes
$PY p6_analyze.py --data "$D" --res6 "$OUT/p6" --res5 "$OUT/p5" --res4b "$OUT/p4b" --out "$OUT/analysis" --boot 2000

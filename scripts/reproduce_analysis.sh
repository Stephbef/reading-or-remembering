#!/usr/bin/env bash
# Reproduce every number, table and figure of the paper from the released votes (CPU only, about one minute).
#   1. unpack data and votes into work/
#   2. preregistered analysis (src/p6_analyze.py)  -> work/analysis/stats_p6.json, report_p6.md, marges_p6_*.npz
#   3. exploratory analyses (scripts/extra_analyses.py) -> work/extra_analyses.json
#   4. figures 3 and 4 (scripts/make_figures.py)  -> work/figures/
#   5. comparison with the released results in results/analysis/
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
$PY scripts/prepare_data.py --out work
(cd src && $PY p6_analyze.py --data ../work/data --res6 ../work/votes/p6 --res5 ../work/votes/p5 --res4b ../work/votes/p4b --out ../work/analysis --boot 2000)
$PY scripts/extra_analyses.py --src src --data work/data --analysis work/analysis --out work/extra_analyses.json
$PY scripts/make_figures.py --stats work/analysis/stats_p6.json --extra work/extra_analyses.json --out work/figures
$PY - <<'EOF'
import json
def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a))
    return a == b
for new, old in (("work/analysis/stats_p6.json", "results/analysis/stats_p6.json"), ("work/extra_analyses.json", "results/analysis/extra_analyses.json")):
    print(new, "identical to the released results" if same(json.load(open(new)), json.load(open(old))) else "DIFFERS from the released results")
EOF

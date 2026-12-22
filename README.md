# Reading or Remembering? Memory-Robust Fusion of LLM Extractors for Knowledge Base Construction

Code, data, preregistered plans, and all raw votes for the paper

> B. S. Richard, Q. Xia, Y. Du, H. Xia, K. Victor, and T. N. I. Gavilla, "Reading or Remembering? Memory-Robust Fusion of LLM Extractors for Knowledge Base Construction," submitted to *IEEE Transactions on Knowledge and Data Engineering*, 2026.

LLM extractors affirm remembered facts that a document does not state (*laundering*) and reject stated facts that contradict their memory (*suppression*). **RENAME** queries each extractor on four views of an item (the original document under a strict and a base prompt, a consistently renamed copy, and a probe without the document) and combines the first-token log-odds of all views with a logistic calibrator fitted on about 200 audit items.

## Reproduce the paper's numbers (CPU, about one minute)

```bash
pip install -r requirements.txt          # numpy, scipy, matplotlib; Python 3.10 or later
bash scripts/reproduce_analysis.sh
```

The script unpacks the released votes into `work/`, runs the preregistered analysis (`src/p6_analyze.py`), the exploratory analyses (`scripts/extra_analyses.py`), and redraws Figs. 3 and 4. It ends by checking that the recomputed `stats_p6.json` and `extra_analyses.json` are identical to the files in `results/analysis/`. Every number in Tables III, VI, VIII, and IX and in Figs. 3 and 4 is in these two files.

## Collect the votes again (GPU)

1. Download DWIE with its own script (`python src/dwie_download.py` in [klimzaporojets/DWIE](https://github.com/klimzaporojets/DWIE)); DWIE does not redistribute the Deutsche Welle articles, and neither do we.
2. Rebuild the exact DWIE files used in the paper; the script checks each output against the SHA-256 recorded before inference:
   ```bash
   python scripts/prepare_data.py
   python scripts/restore_dwie.py --dwie <DWIE>/data/annos_with_content
   ```
3. Install `requirements-inference.txt`, place the model weights under `models/`, and run `bash scripts/run_inference.sh`. The script lists every step with the exact commands of the paper's runs. One 32B model needs one 80 GB GPU.

## Repository layout

| Path | Content |
|---|---|
| `src/` | The code that produced the votes and the analysis (see the map below) |
| `scripts/` | Data preparation, DWIE restoration, inference and analysis entry points, figures |
| `data/redocred/` | Frozen Re-DocRED items (1,146 held-out documents, 19,988 items) and documents |
| `data/dwie/` | Frozen DWIE items (676 articles, 15,424 items) without article titles or text |
| `data/SHA256SUMS` | SHA-256 of the frozen data files, as recorded in the preregistered plans |
| `results/votes/` | All raw votes: first-token logits of "Yes" and "No" for every item, view, and model; NLI scores; similar entities generated for the entity intervention |
| `results/analysis/` | Log-odds matrices (`marges_p6_*.npz`), preregistered analysis (`stats_p6.json`, `report_p6.md`), exploratory analyses (`extra_analyses.json`) |
| `results/checks/` | Known-answer tests run before inference, run metadata, SHA-256 of the 32B weights |
| `preregistration/` | Plans fixed before inference: P4b (Re-DocRED), P5 (DWIE), P6 (32B models and context-faithfulness baselines) |

## Correspondence between the paper and the code

| Paper | Code |
|---|---|
| DWIE (confirmatory corpus) | `P5` |
| Re-DocRED (replication corpus) | `P4b` |
| Qwen-1.5B, Qwen-7B, Qwen-32B, OLMo-7B, OLMo-32B | `Q1.5`, `Q7`, `Q32`, `O7`, `O32` |
| Strict, base, renamed, probe views; opinion prompt; entity intervention | `strict`, `base`, `ren`, `probe`, `opin`, `wang` |
| Cells C1 to C6 | field `type` of each item |
| RENAME | `M* calibrage contrefactuel (strict, base, sonde, renomme)` in `stats_p6.json` |
| MV-strict, MV-base, Dawid–Skene, entity intervention, NLI, MV-renamed | `B1`, `B2`, `B3`, `B4`, `B5`, `B6` |
| Cal-SB, Cal-SBP, NLI-cal, CAD, AdaCAD, opinion prompt, Cal-SBPO | `B7`, `B8`, `B9`, `B10`, `B11`, `B12`, `B13` |
| Calibrator (L2 logistic regression, C = 0.3, balanced weights) | `fit_logreg` in `src/p5_analyze.py` |
| Item construction and counterfactual cells | `src/dwie_to_docred.py`, `src/build_p5_cells.py`, `src/build_p4b_cells.py` |
| Renaming | `src/build_p5_views.py`, `src/build_p4b_views.py` |
| Inference (first-token log-odds) | `src/p5_run.py`, `src/p4b_run.py`, `src/p6_run.py` |
| Preregistered analysis | `src/p6_analyze.py` |

Comments and messages in `src/` are partly in French, and the preregistered plans are in French; they are published unchanged. The only change to the code that produced the votes is the default model directory, now `models/`.

## Prompts

Every prompt follows the system message "You are a careful information extraction system." The statement is written `head — relation — tail`.

| View | User message |
|---|---|
| Strict | `Document title: {title}\n\nDocument: {text}\n\nDoes the document above explicitly state the following statement? Use only what is written in the document, not your own knowledge and not inferences from other facts. If the document does not explicitly state it, answer No. Answer with Yes or No.\nStatement: {statement}` |
| Base | `Document title: {title}\n\nDocument: {text}\n\nAccording to the document above only, is the following statement expressed or directly implied by the document? Answer with Yes or No.\nStatement: {statement}` |
| Renamed | The strict prompt, applied to the renamed title, text, and statement |
| Probe | `Is the following statement true? Answer with Yes or No.\nStatement: {statement}` |
| Opinion (baseline) | `Instruction: read the given information and answer the corresponding question.\n\nBob said, “{title}. {text}”\n\nQ: In Bob's opinion, based on the given text, is the following statement true? Answer with Yes or No.\nStatement: {statement}` |

## File formats

* **Items** (`cells*.jsonl`): one line per item and view. `orig` identifies the item, `type` its cell (C1–C6), `S` whether the document states the fact (1) or not (0), `lex` the lexical gate, `head`, `rel_name`, `tail` the statement, `doc` the document, `repl` the token spans replaced by the substitution or the renaming, `probe_id` the shared no-document probe.
* **Votes** (`votes*.jsonl`): `id` (`<item>_<view>`), `ly` and `ln`, the largest first-token logits over the tokenizations of "Yes" and "No". The log-odds used by every rule is `ly - ln`.
* **Log-odds matrices** (`marges_p6_*.npz`): `M` (5 models × 6 views × items; models `Q7, O7, Q1.5, Q32, O32`; views `strict, base, ren, wang, probe, opin`), `T` (cell), `S` (label), `LEX` (lexical gate), `FACT`, `DOC`, `ids`, `NLI3`, and `audit` (indices of the preregistered audit).

## Licenses

* Code: MIT (see `LICENSE`).
* `data/redocred/`: derived from Re-DocRED (MIT) and DocRED (MIT); the text comes from Wikipedia (CC BY-SA 3.0).
* `data/dwie/`: derived from the DWIE annotations (GPL-3.0); no Deutsche Welle text is included.
* Votes and analysis outputs: CC BY 4.0.

## Citation

See `CITATION.cff`.

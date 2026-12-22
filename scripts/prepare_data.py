#!/usr/bin/env python3
"""Unpack the released data and votes into work/, in the layout that the code in src/ expects.

    work/data/P5/   cellsP5.jsonl, cellsP6_opin.jsonl   (DWIE; titles removed, see README)
    work/data/P4b/  cellsB.jsonl, cellsP6_opin.jsonl, docsR4.json, docsD4.json   (Re-DocRED)
    work/votes/p5/  votes of Qwen-7B, OLMo-7B, Qwen-1.5B on DWIE, NLI scores, generated similar entities
    work/votes/p4b/ votes of the same three models on Re-DocRED, NLI scores
    work/votes/p6/  votes of all five models for the views added in the second run (32B models, opinion prompt)

The DWIE article text is not redistributed. Run scripts/restore_dwie.py to rebuild the exact DWIE files
(with titles and documents) from the DWIE download; analysis from the released votes does not need them.
Usage: python scripts/prepare_data.py [--out work]"""
import argparse, gzip, os, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def gunzip(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with gzip.open(src, "rb") as f, open(dst, "wb") as g:
        shutil.copyfileobj(f, g)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(ROOT, "work")); a = ap.parse_args()
    d, v = os.path.join(ROOT, "data"), os.path.join(ROOT, "results", "votes")
    # cells
    if not os.path.exists(os.path.join(a.out, "data", "P5", "docsP5.json")):     # keep the full files if restore_dwie.py has run
        gunzip(os.path.join(d, "dwie", "cellsP5_notitle.jsonl.gz"), os.path.join(a.out, "data", "P5", "cellsP5.jsonl"))
        gunzip(os.path.join(d, "dwie", "cellsP6_opin_notitle.jsonl.gz"), os.path.join(a.out, "data", "P5", "cellsP6_opin.jsonl"))
    for f in ("cellsB.jsonl", "cellsP6_opin.jsonl", "docsR4.json"):
        gunzip(os.path.join(d, "redocred", f + ".gz"), os.path.join(a.out, "data", "P4b", f))
    shutil.copy(os.path.join(d, "redocred", "docsD4.json"), os.path.join(a.out, "data", "P4b", "docsD4.json"))
    # votes
    for corpus, run, pattern in (("dwie", "p5", ("votesP5_", "nli", "neigh_Q7", "neigh_O7", "neigh_Q1.5")),
                                 ("redocred", "p4b", ("votesB_", "nli")),
                                 ("dwie", "p6", ("votesP6_", "neigh_Q32", "neigh_O32")),
                                 ("redocred", "p6", ("votesP6_",))):
        for f in sorted(os.listdir(os.path.join(v, corpus))):
            if f.startswith(pattern):
                gunzip(os.path.join(v, corpus, f), os.path.join(a.out, "votes", run, f[:-3]))
    print("data and votes written to", a.out)


if __name__ == "__main__":
    main()

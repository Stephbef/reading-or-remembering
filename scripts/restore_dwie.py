#!/usr/bin/env python3
"""Rebuild the exact DWIE files used in the paper from the DWIE download (needed for inference only).

DWIE (Zaporojets et al., 2021) distributes its annotations but not the Deutsche Welle articles; its script
src/dwie_download.py (https://github.com/klimzaporojets/DWIE) downloads the articles into data/annos_with_content.
This script converts that folder and runs the deterministic builders of src/:
    dwie_to_docred.py -> build_p5_cells.py -> build_p5_views.py -> opinion cells (copies of the strict cells),
then checks every output against the SHA-256 recorded before inference (data/SHA256SUMS).
Usage: python scripts/restore_dwie.py --dwie <DWIE>/data/annos_with_content [--out work]"""
import argparse, hashlib, json, os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def expected():
    out = {}
    for line in open(os.path.join(ROOT, "data", "SHA256SUMS")):
        h, name = line.split()
        out[name] = h
    return out


def run(args, cwd):
    r = subprocess.run([sys.executable] + args, cwd=cwd)
    if r.returncode:
        sys.exit(f"failed: {' '.join(args)}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dwie", required=True); ap.add_argument("--out", default=os.path.join(ROOT, "work"))
    a = ap.parse_args(); dwie = os.path.abspath(a.dwie); out = os.path.join(os.path.abspath(a.out), "data", "P5")
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        conv, cells = os.path.join(tmp, "docred"), os.path.join(tmp, "cells")
        run(["dwie_to_docred.py", dwie, conv], SRC)
        run(["build_p5_cells.py", conv, os.path.join(conv, "rel_info.json"), cells], SRC)
        run(["build_p5_views.py", "--cells", os.path.join(cells, "cells.jsonl"), "--docs", os.path.join(cells, "docs.json"),
             "--src", conv, "--out", out], SRC)
    # opinion cells: one per item, a copy of the strict cell rendered with the opinion prompt of Zhou et al. (2023)
    with open(os.path.join(out, "cellsP5.jsonl")) as f, open(os.path.join(out, "cellsP6_opin.jsonl"), "w") as g:
        for line in f:
            c = json.loads(line)
            if c.get("corpus") == "R" and c.get("kind") == "vote" and c.get("view") == "strict":
                c.update(id=c["orig"] + "_opin", view="opin", prompt="opin")
                g.write(json.dumps(c, ensure_ascii=False) + "\n")
    exp, ok = expected(), True
    for name in ("cellsP5.jsonl", "cellsP6_opin.jsonl", "docsP5.json"):
        got = sha(os.path.join(out, name)); good = got == exp[f"dwie/{name}"]; ok &= good
        print(f"{name}: {'identical to the frozen file' if good else 'DIFFERENT from the frozen file (' + got + ')'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

"""Repeat a sample of training runs from scratch and compare their scores with the stored ones.

    python code/repro_spot_check.py <scratch_dir>       (needs the data of shared/download_data.py and CS_WORKDIR)

For each run of SAMPLE the script prepares a scratch copy of the package (code and result files) and a scratch
cache in which the score file of that run is missing and every other input is a link to $CS_WORKDIR/.cache, runs
code/run_bow.py (stage e1) for its domain, which repeats exactly the missing runs, and compares the new scores of
every model and evaluation set with the stored file. Nothing in the package or in $CS_WORKDIR is changed.
Writes results/repro_spot_check.csv: one row per run, model and evaluation set, with the largest absolute difference
of the scores and the number of documents whose predicted class (threshold 0.5) differs.
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
W = os.environ["CS_WORKDIR"]
SRC = os.path.join(W, ".cache")
# (domain, file of scores/curve): sizes and seeds spread over the design; each file holds every bag-of-words model
SAMPLE = [("tweets", "tweets__n500__s0__g1__none.npz"), ("tweets", "tweets__n2000__s3__g1__none.npz"),
          ("yelp", "yelp__n1000__s1__g1__none.npz"), ("amazon20", "amazon20__n200__s2__g1__none.npz"),
          ("amazon", "amazon__n5000__s4__g1__none.npz")]


def link_tree(src, dst, skip):
    """dst mirrors src by links, except the entries of skip (paths relative to src), which stay absent."""
    os.makedirs(dst, exist_ok=True)
    for e in os.listdir(src):
        rel = os.path.relpath(os.path.join(src, e), SRC)
        if rel in skip:
            continue
        if any(s.startswith(rel + os.sep) for s in skip):
            link_tree(os.path.join(src, e), os.path.join(dst, e), skip)
        else:
            os.symlink(os.path.join(src, e), os.path.join(dst, e))


def main(scratch):
    rows = []
    for dom in dict.fromkeys(d for d, _ in SAMPLE):
        files = [f for d, f in SAMPLE if d == dom]
        root = os.path.join(scratch, dom, "pkg")
        work = os.path.join(scratch, dom, "work")
        shutil.rmtree(os.path.join(scratch, dom), ignore_errors=True)
        shutil.copytree(os.path.join(ROOT, "code"), os.path.join(root, "code"), ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(os.path.join(ROOT, "results"), os.path.join(root, "results"))
        link_tree(SRC, os.path.join(work, ".cache"), {os.path.join("paperA", "scores", "curve", f) for f in files})
        env = dict(os.environ, CS_WORKDIR=work, DOMAIN=dom, STAGES="e1", PYTHONDONTWRITEBYTECODE="1")
        r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(root, "code", "run_bow.py")], env=env, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-3000:])
            raise SystemExit(f"run_bow.py failed for {dom}")
        for f in files:
            old = np.load(os.path.join(SRC, "paperA", "scores", "curve", f))
            new = np.load(os.path.join(work, ".cache", "paperA", "scores", "curve", f))
            for key in old.files:
                if key.startswith("oov__"):
                    continue
                a, b = old[key].astype(np.float64), new[key].astype(np.float64)
                mo, es = key.split("__", 1)
                rows.append({"file": f, "model": mo, "evalset": es, "n_docs": len(a), "max_abs_diff": float(np.abs(a - b).max()),
                             "class_changes": int(((a >= 0.5) != (b >= 0.5)).sum())})
        print(dom, "repeated:", ", ".join(files), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "results", "repro_spot_check.csv"), index=False)
    by = out.groupby("model").agg(max_abs_diff=("max_abs_diff", "max"), class_changes=("class_changes", "sum"), sets=("evalset", "count"))
    print(by.to_string())
    print("runs:", len(SAMPLE), "| score vectors compared:", len(out), "| identical vectors:", int((out.max_abs_diff == 0).sum()))


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]))

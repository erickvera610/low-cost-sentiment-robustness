"""Prepare the inputs that are shared between the processes of Paper A.

For every domain (the three study domains and the two short-text controls):
  results/data_card.csv           sizes, class proportions and lengths of every split
  .cache/paperA/evaltok_<d>.pkl   token lists and labels of the evaluation sets (cross-domain runs)
  .cache/paperA/enc_<d>.pkl       what the encoder runs need: texts in the forms 'orig' and
                                  'joined' (training pool, validation documents, evaluation
                                  sets), labels, index sets and the perturbed stress subsets
  results/deletion_encoder.csv    token counts of the perturbations of the encoder's stress tests
The encoder's stress tests use one fixed training set per domain, the first 20,000
documents of the pool; rare-word removal uses the document frequencies of that set.
Run once before code/run_bow.py and code/run_minilm.py.
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_A_DIR"], "code")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import sa_data as SD  # noqa: E402
import sa_experiments as SE  # noqa: E402

W = os.environ["CS_WORKDIR"]
DATA = os.path.join(W, ".cache", "data")
A_RES = os.path.join(ROOT, "results")
A_CACHE = os.path.join(W, ".cache", "paperA")
os.makedirs(A_RES, exist_ok=True)
os.makedirs(A_CACHE, exist_ok=True)
t0 = time.time()
cards, drows = [], []
for name in SE.ALL_DOMAINS:
    d = SE.Domain(name, DATA)
    cards.append(SE.card(d))
    main = name in SD.DOMAINS
    if main:
        pickle.dump({e: (tok, y) for e, (tok, y) in d.eval_sets.items()}, open(os.path.join(A_CACHE, f"evaltok_{name}.pkl"), "wb"))
    vi = d.val_idx(SE.REF_N)
    out = {"ytr": d.ytr, "yva": d.yva[vi], "labels": {e: y for e, (_, y) in d.eval_sets.items()},
           "stress": {e: d.stress[e] for e in d.eval_sets} if main else {}, "fixed_idx": d.fixed_idx(),
           "texts": {"orig": {"train": d.texts("train", "orig"), "val": [d.texts("val", "orig")[i] for i in vi]}}}
    for e in d.eval_sets:
        out["texts"]["orig"][e] = d.texts(e, "orig")
    if main:
        out["texts"]["joined"] = {"train_fixed": [" ".join(d.tr_tok[i]) for i in d.fixed_idx()],
                                  "val": [" ".join(d.va_tok[i]) for i in vi]}
        tr_docs = [d.tr_tok[i] for i in d.fixed_idx()]
        dfreq = SD.doc_freq(tr_docs)
        vocab = set(dfreq)
        stress = {}
        for e, (tok, _) in d.eval_sets.items():
            out["texts"]["joined"][e] = [" ".join(t) for t in tok]
            sdocs = [tok[i] for i in d.stress[e]]
            sets = {}
            for p in SE.DROPOUT_P:
                for pat in SE.SEEDS:  # the five dropout patterns of the bag-of-words runs
                    sets[f"wd_{p}_s{pat}"] = SD.word_dropout(sdocs, p, pat)
            for k in SE.RARE_K:
                sets[f"rare_{k}"] = SD.remove_rare(sdocs, dfreq, k)
                sets[f"rareseen_{k}"] = [[t for t in toks if not (0 < dfreq.get(t, 0) < k)] for toks in sdocs]
            sets["unseen"] = [[t for t in toks if t in vocab] for toks in sdocs]
            for key, docs in sets.items():
                stress[f"stress_{e}_{key}"] = [" ".join(t) for t in docs]
                drows.append(dict(SE.deletion_stats(sdocs, docs, vocab), domain=name, part=f"stress_{e}", perturbation=key))
        out["stress_texts"] = stress
    pickle.dump(out, open(os.path.join(A_CACHE, f"enc_{name}.pkl"), "wb"))
    print(name, "prepared", round(time.time() - t0), "s", flush=True)
    del d, out
pd.DataFrame(cards).to_csv(os.path.join(A_RES, "data_card.csv"), index=False)
pd.DataFrame(drows).to_csv(os.path.join(A_RES, "deletion_encoder.csv"), index=False)
print(pd.DataFrame(cards).to_string())
print("ALL DONE", round(time.time() - t0), "s")

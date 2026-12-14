"""Frozen-encoder reference of Paper A (all-MiniLM-L6-v2 + logistic regression).

    DOMAIN=yelp STAGE=encode python code/run_minilm.py   # embeddings of one domain (cached)
    STAGE=heads python code/run_minilm.py                # heads and scores, all domains

Run code/prep_domains.py first; the stage 'heads' needs the embeddings of every domain.
Only the logistic-regression head is trained. Variants of the encoder input:
  256orig    the model's default limit of 256 word pieces and the normalised original
             text (with punctuation, emoji, # and @): the variant of the learning curves
             and of the cross-domain evaluation
  256joined  256 word pieces and the word tokens of the bag-of-words models joined by
             spaces: the stress tests, whose perturbations are defined on these tokens
  128joined  128 word pieces and joined tokens: the setting of the first version of the
             study, kept for the ablation of the two choices
The learning curves use the training samples of the bag-of-words runs. The ablation and
the stress tests use one fixed training set per domain (the first 20,000 documents of
the pool) and are not repeated over training samples; the train-and-test stress setting
is not run for the encoder.
Outputs: results/runs_minilm.csv, results/tuning_minilm.csv, results/selected_minilm.json,
results/encode_log.csv (encoding cost), word-piece counts and scores in
$CS_WORKDIR/.cache/paperA (emb2/, scores/).
"""
import json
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
import sa_models as SM  # noqa: E402

W = os.environ["CS_WORKDIR"]
A_RES = os.path.join(ROOT, "results")
A_CACHE = os.path.join(W, ".cache", "paperA")
EMB = os.path.join(A_CACHE, "emb2")
os.makedirs(EMB, exist_ok=True)
MODEL_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
VARIANTS = {"256orig": (256, "orig"), "256joined": (256, "joined"), "128joined": (128, "joined")}
stage = os.environ.get("STAGE", "heads")
t0 = time.time()


def epath(domain, variant, part):
    return os.path.join(EMB, f"{domain}__{variant}__{part}.npy")


def load_enc(domain):
    return pickle.load(open(os.path.join(A_CACHE, f"enc_{domain}.pkl"), "rb"))


# ------------------------------------------------------------------ stage: encode
if stage == "encode":
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(int(os.environ.get("SA_TORCH_THREADS", "1")))
    name = os.environ["DOMAIN"]
    main = name in SD.DOMAINS
    P = load_enc(name)
    path = os.path.join(W, ".cache", "hf", "models--sentence-transformers--all-MiniLM-L6-v2", "snapshots", MODEL_REV)
    model = SentenceTransformer(path, device="cpu")
    LOG = os.path.join(A_RES, "encode_log.csv")

    def encode(variant, part, texts):
        out = epath(name, variant, part)
        if os.path.exists(out):
            return
        limit, form = VARIANTS[variant]
        model.max_seq_length = limit
        w0, c0 = time.time(), time.process_time()
        e = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False,
                         convert_to_numpy=True).astype(np.float32)
        wall, cpu = time.time() - w0, time.process_time() - c0
        np.save(out + ".tmp.npy", e)
        os.replace(out + ".tmp.npy", out)
        pd.DataFrame([{"domain": name, "variant": variant, "part": part, "n_docs": len(texts), "max_seq_length": limit,
                       "wall_seconds": wall, "cpu_seconds": cpu}]).to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)
        print(name, variant, part, len(texts), "docs", round(wall), "s", flush=True)

    def wordpieces(form, part, texts):
        """Number of word pieces of every document (without the two special tokens)."""
        out = os.path.join(EMB, f"{name}__wp__{form}__{part}.npy")
        if not os.path.exists(out):
            tok = model.tokenizer
            counts = []
            for i in range(0, len(texts), 2000):
                ids = tok(texts[i:i + 2000], add_special_tokens=False, truncation=False)["input_ids"]
                counts += [len(x) for x in ids]
            np.save(out, np.asarray(counts, dtype=np.int32))

    T = P["texts"]
    evalsets = list(P["labels"])
    # the order puts the parts that every later step needs first
    for part in ["val"] + evalsets + ["train"]:
        encode("256orig", part, T["orig"][part])
    for part in evalsets + ["train"]:
        wordpieces("orig", part, T["orig"][part])
    if main:
        for variant in ("256joined", "128joined"):
            for part in ["val"] + evalsets + ["train_fixed"]:
                encode(variant, part, T["joined"][part])
        for part in evalsets:
            wordpieces("joined", part, T["joined"][part])
        for key, texts in P["stress_texts"].items():
            encode("256joined", key, texts)
    print(name, "ENCODE DONE", round(time.time() - t0), "s", flush=True)
    sys.exit(0)

# ------------------------------------------------------------------ stage: heads
assert stage == "heads", stage
OUT = os.path.join(A_RES, "runs_minilm.csv")
TUNE = os.path.join(A_RES, "tuning_minilm.csv")
SEL = os.path.join(A_RES, "selected_minilm.json")
RETUNE = os.path.join(A_RES, "retune_minilm.csv")
COLS = ["experiment", "domain", "n", "seed", "model", "ngram", "level", "config", "n_train", "n_val", "n_features",
        "fit_seconds", "fit_cpu", "n_iter", "pred_cpu", "n_test"]
RCOLS = ["experiment", "domain", "n", "seed", "ngram", "model", "level", "config", "val_macro_f1", "seconds", "extended"]
GRID = SM.GRIDS["MiniLM-LR"]
P = {n: load_enc(n) for n in SE.ALL_DOMAINS}
for n in P:  # the texts are not needed here
    P[n].pop("texts", None)
    P[n].pop("stress_texts", None)


def E(domain, variant, part):
    return np.load(epath(domain, variant, part))


def sp(exp, domain, n, seed, level="none"):
    return SE.score_path(A_CACHE, exp, domain, n, seed, "emb", level)


def train_idx(domain, n, seed):
    ytr = P[domain]["ytr"]
    return np.arange(len(ytr)) if n == "full" else SD.subsample(pd.DataFrame({"label": ytr}), n, seed)


def fit(cfg, xtr, ytr):
    return SM.fit_score("MiniLM-LR", cfg, 0, ytr, None, emb={"tr": xtr})


def row(exp, domain, n, seed, cfg, info, n_train, n_val, level="none", pred_cpu=np.nan, n_test=0):
    return dict(info, experiment=exp, domain=domain, n=n, seed=seed, model="MiniLM-LR", ngram="emb", level=level,
                config=json.dumps(cfg), n_train=n_train, n_val=n_val, n_features=384, pred_cpu=pred_cpu, n_test=n_test)


sel = json.load(open(SEL)) if os.path.exists(SEL) else {}
for name in SE.ALL_DOMAINS:
    main = name in SD.DOMAINS
    lab = P[name]
    ytr, yva = lab["ytr"], lab["yva"]
    xtr, xva = E(name, "256orig", "train"), E(name, "256orig", "val")
    xev = {e: E(name, "256orig", e) for e in lab["labels"]}
    assert len(xtr) == len(ytr) and len(xva) == len(yva)
    # ---- selection of C at the reference setting (training sample of seed 0), with grid extension
    if name not in sel or "256orig" not in sel[name]:
        idx = train_idx(name, SE.REF_N, 0)
        cfg, _, _, rows = SE.tune_model("MiniLM-LR", GRID, 0, ytr[idx], yva, {"tr": xtr[idx]}, {"emb": xva},
                                        tag={"domain": name, "variant": "256orig"})
        pd.DataFrame(rows).to_csv(TUNE, mode="a", header=not os.path.exists(TUNE), index=False)
        sel.setdefault(name, {})["256orig"] = cfg
        json.dump(sel, open(SEL, "w"), indent=1)
    best = sel[name]["256orig"]
    # ---- E1 learning curves (+ E5 at the reference size), class weights for the tweets, re-tuned heads
    sizes = SE.SMALL_SIZES + SE.SIZES + (["full"] if name != "tweets" else [])  # the tweet pool has 20,000 documents
    for seed in SE.SEEDS:
        for n in sizes:
            idx = train_idx(name, n, seed)
            small = n in SE.SMALL_SIZES
            k = 0 if small else SE.val_n(len(ytr) if n == "full" else n, len(yva))
            variants = [("curve", best)]
            if name == "tweets" and not small and n != "full":
                variants.append(("curve_balanced", dict(best, balanced=True)))
            for exp, cfg in variants:
                if os.path.exists(sp(exp, name, n, seed)):
                    continue
                pred, info = fit(cfg, xtr[idx], ytr[idx])
                scores = {}
                c1 = time.process_time()
                scores[("MiniLM-LR", "test")] = pred({"emb": xev["test"]}).astype(np.float32)
                pred_cpu = time.process_time() - c1
                for e in xev:
                    scores[("MiniLM-LR", e)] = pred({"emb": xev[e]}).astype(np.float32)
                if k:
                    scores[("MiniLM-LR", "val")] = pred({"emb": xva[:k]}).astype(np.float32)
                if exp == "curve" and n == SE.REF_N and main:
                    for o in SD.DOMAINS:
                        if o != name:
                            for e in P[o]["labels"]:
                                scores[("MiniLM-LR", f"xdom_{o}_{e}")] = pred({"emb": E(o, "256orig", e)}).astype(np.float32)
                SE.save_scores(scores, {}, sp(exp, name, n, seed))
                SE.append([row(exp, name, n, seed, cfg, info, len(idx), k, pred_cpu=pred_cpu, n_test=len(xev["test"]))], OUT, cols=COLS)
            if main and not small and n != "full" and not os.path.exists(sp("curve_retuned", name, n, seed)):
                cfg, pred, info, rows = SE.tune_model("MiniLM-LR", GRID, seed, ytr[idx], yva[:k], {"tr": xtr[idx]}, {"emb": xva[:k]},
                                                      tag={"domain": name, "n": n, "seed": seed, "ngram": "emb", "experiment": "curve_retuned", "level": "none"})
                scores = {("MiniLM-LR", e): pred({"emb": xev[e]}).astype(np.float32) for e in xev}
                scores[("MiniLM-LR", "val")] = pred({"emb": xva[:k]}).astype(np.float32)
                SE.save_scores(scores, {}, sp("curve_retuned", name, n, seed))
                SE.append([row("curve_retuned", name, n, seed, cfg, info, len(idx), k)], OUT, cols=COLS)
                SE.append(rows, RETUNE, cols=RCOLS)
    print(name, "curves done", round(time.time() - t0), "s", flush=True)
    if not main:
        continue
    # ---- ablation of the encoder input and stress tests: one fixed training set
    fixed = lab["fixed_idx"]
    for variant in VARIANTS:
        part = "train" if variant == "256orig" else "train_fixed"
        xf = E(name, variant, part)
        xf = xf[fixed] if variant == "256orig" else xf
        xv = E(name, variant, "val")
        key = f"fixed_{variant}"
        if key not in sel[name]:
            cfg, _, _, rows = SE.tune_model("MiniLM-LR", GRID, 0, ytr[fixed], yva, {"tr": xf}, {"emb": xv},
                                            tag={"domain": name, "variant": key})
            pd.DataFrame(rows).to_csv(TUNE, mode="a", header=not os.path.exists(TUNE), index=False)
            sel[name][key] = cfg
            json.dump(sel, open(SEL, "w"), indent=1)
        cfg = sel[name][key]
        if not os.path.exists(sp("enc_ablation", name, SE.REF_N, 0, variant)):
            pred, info = fit(cfg, xf, ytr[fixed])
            scores = {("MiniLM-LR", e): pred({"emb": E(name, variant, e)}).astype(np.float32) for e in lab["labels"]}
            scores[("MiniLM-LR", "val")] = pred({"emb": xv}).astype(np.float32)
            SE.save_scores(scores, {}, sp("enc_ablation", name, SE.REF_N, 0, variant))
            SE.append([row("enc_ablation", name, SE.REF_N, 0, cfg, info, len(fixed), len(yva), level=variant)], OUT, cols=COLS)
        if variant == "256joined" and not os.path.exists(sp("enc_stress", name, SE.REF_N, 0, "stress")):
            pred, info = fit(cfg, xf, ytr[fixed])
            scores = {}
            enc_keys = [os.path.basename(f)[len(f"{name}__256joined__"):-4] for f in sorted(os.listdir(EMB))
                        if f.startswith(f"{name}__256joined__stress_")]
            for e in lab["labels"]:
                scores[("MiniLM-LR", f"stress_{e}_clean")] = pred({"emb": E(name, variant, e)[lab["stress"][e]]}).astype(np.float32)
            for k_ in enc_keys:
                scores[("MiniLM-LR", k_)] = pred({"emb": E(name, variant, k_)}).astype(np.float32)
            SE.save_scores(scores, {}, sp("enc_stress", name, SE.REF_N, 0, "stress"))
            SE.append([row("enc_stress", name, SE.REF_N, 0, cfg, info, len(fixed), len(yva), level="stress")], OUT, cols=COLS)
    print(name, "ablation and stress done", round(time.time() - t0), "s", flush=True)
print("HEADS ALL DONE", round(time.time() - t0), "s", flush=True)

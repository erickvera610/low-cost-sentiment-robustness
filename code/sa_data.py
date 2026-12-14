"""Data loading for Paper A: reliability of sentiment classifiers under data
scarcity and vocabulary change, across three review/opinion domains.

Domains (none of them IMDb, SST-2 or Rotten Tomatoes):
  * yelp    : Yelp Review Polarity (Zhang et al., 2015), business reviews
  * amazon  : Amazon Review Polarity (Zhang et al., 2015), product reviews
  * tweets  : TweetEval sentiment (Barbieri et al., 2020), positive vs negative

For yelp and amazon a balanced pool of 55,000 training documents is drawn once
(fixed data seed): 50,000 form the training pool and 5,000 the validation set;
10,000 balanced test documents are drawn from the official test split. For
tweets the official train/validation/test splits are used after removing
neutral tweets.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

DATA_SEED = 2026
DOMAINS = ["yelp", "amazon", "tweets"]
_TOKEN = re.compile(r"\w+(?:'\w+)?")


def normalise(text: str) -> str:
    return text.replace("\\n", " ").replace('\\"', '"').replace("\n", " ")


def tokenize(text: str) -> list[str]:
    """Lowercased word tokens; keeps clitics such as don't and isn't intact.

    Everything that is not matched by the pattern is discarded: punctuation,
    emoji, emoticons and the signs # and @ (the word after them is kept).
    """
    return _TOKEN.findall(normalise(text).lower())


def first_tokens_text(text: str, k: int) -> str:
    """The normalised, lowercased text cut after its k-th word token (punctuation inside the cut is kept)."""
    low = normalise(text).lower()
    end = None
    for i, m in enumerate(_TOKEN.finditer(low)):
        if i == k - 1:
            end = m.end()
            break
    return low if end is None else low[:end]


def _balanced_sample(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    parts = []
    for lab in (0, 1):
        sub = df[df.label == lab]
        parts.append(sub.iloc[rng.choice(len(sub), n // 2, replace=False)])
    return pd.concat(parts).sample(frac=1.0, random_state=int(rng.integers(1 << 31)))


def _load_domain_pandas(name: str, data_dir: str) -> dict:
    """Original loader (reads whole parquet files into pandas). Kept to test that
    load_domain returns identical data; it needs about 3 GB for amazon."""
    """Return dict with 'train', 'val', 'test' DataFrames (columns text, label)."""
    rng = np.random.default_rng(DATA_SEED)
    if name == "yelp":
        d = os.path.join(data_dir, "fancyzhx__yelp_polarity")
        tr = pd.read_parquet(os.path.join(d, "plain_text__train-00000-of-00001.parquet"))
        te = pd.read_parquet(os.path.join(d, "plain_text__test-00000-of-00001.parquet"))
    elif name == "amazon":
        d = os.path.join(data_dir, "fancyzhx__amazon_polarity")
        tr = pd.read_parquet(os.path.join(d, "amazon_polarity__train-00000-of-00004.parquet"))
        te = pd.read_parquet(os.path.join(d, "amazon_polarity__test-00000-of-00001.parquet"))
        for df in (tr, te):
            df["text"] = df["title"].fillna("") + ". " + df["content"].fillna("")
    elif name == "tweets":
        d = os.path.join(data_dir, "cardiffnlp__tweet_eval")
        out = {}
        for split, f in (("train", "train"), ("val", "validation"), ("test", "test")):
            df = pd.read_parquet(os.path.join(d, f"sentiment__{f}-00000-of-00001.parquet"))
            df = df[df.label != 1].copy()  # drop neutral
            df["label"] = (df["label"] == 2).astype(int)
            out[split] = df[["text", "label"]].reset_index(drop=True)
        return out
    else:
        raise ValueError(name)
    pool = _balanced_sample(tr[["text", "label"]], 55_000, rng).reset_index(drop=True)
    test = _balanced_sample(te[["text", "label"]], 10_000, rng).reset_index(drop=True)
    return {"train": pool.iloc[:50_000].reset_index(drop=True),
            "val": pool.iloc[50_000:].reset_index(drop=True),
            "test": test}



def _rows(path: str, columns: list[str], rows: np.ndarray) -> pd.DataFrame:
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=columns).take(pa.array(np.asarray(rows, dtype=np.int64)))
    return t.to_pandas()


def _labels(path: str) -> np.ndarray:
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=["label"]).column("label").to_numpy()


def load_domain(name: str, data_dir: str) -> dict:
    """Return dict with 'train', 'val', 'test' DataFrames (columns text, label).

    Memory-light version of _load_domain_pandas with identical output: the
    balanced samples depend only on the labels and the random generator, so
    the rows are chosen from the label column alone and only their texts are
    read. The equality with the original loader is tested in check_loader().
    """
    rng = np.random.default_rng(DATA_SEED)
    if name == "tweets":
        return _load_domain_pandas(name, data_dir)
    if name == "yelp":
        d = os.path.join(data_dir, "fancyzhx__yelp_polarity")
        ftr = os.path.join(d, "plain_text__train-00000-of-00001.parquet")
        fte = os.path.join(d, "plain_text__test-00000-of-00001.parquet")
    elif name == "amazon":
        d = os.path.join(data_dir, "fancyzhx__amazon_polarity")
        ftr = os.path.join(d, "amazon_polarity__train-00000-of-00004.parquet")
        fte = os.path.join(d, "amazon_polarity__test-00000-of-00001.parquet")
    else:
        raise ValueError(name)
    out = []
    for f, n in ((ftr, 55_000), (fte, 10_000)):
        lab = pd.DataFrame({"row": np.arange(len(lab_ := _labels(f))), "label": lab_})
        sel = _balanced_sample(lab, n, rng).reset_index(drop=True)
        if name == "yelp":
            txt = _rows(f, ["text"], sel["row"].to_numpy())["text"]
        else:
            t = _rows(f, ["title", "content"], sel["row"].to_numpy())
            txt = t["title"].fillna("") + ". " + t["content"].fillna("")
        out.append(pd.DataFrame({"text": txt.to_numpy(), "label": sel["label"].to_numpy()}))
    pool, test = out
    return {"train": pool.iloc[:50_000].reset_index(drop=True),
            "val": pool.iloc[50_000:].reset_index(drop=True),
            "test": test}


def check_loader(name: str, data_dir: str) -> bool:
    """True if load_domain and _load_domain_pandas return the same texts and labels."""
    a, b = load_domain(name, data_dir), _load_domain_pandas(name, data_dir)
    return all(a[k]["label"].tolist() == b[k]["label"].tolist() and a[k]["text"].tolist() == b[k]["text"].tolist()
               for k in ("train", "val", "test"))


def subsample(train: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    """Stratified (class-proportional) subsample of n training indices."""
    rng = np.random.default_rng(10_000 + seed)
    y = train["label"].to_numpy()
    idx = []
    for lab in (0, 1):
        cls = np.flatnonzero(y == lab)
        k = int(round(n * len(cls) / len(y)))
        idx.append(rng.choice(cls, min(k, len(cls)), replace=False))
    out = np.concatenate(idx)
    rng.shuffle(out)
    return out


# ----------------------------------------------------------------------------
# Vocabulary perturbations (operate on token lists)
# ----------------------------------------------------------------------------
def word_dropout(docs: list[list[str]], p: float, seed: int) -> list[list[str]]:
    rng = np.random.default_rng(20_000 + seed)
    out = []
    for toks in docs:
        keep = rng.random(len(toks)) >= p
        kept = [t for t, k in zip(toks, keep) if k]
        out.append(kept)
    return out


def doc_freq(docs: list[list[str]]) -> dict:
    df = {}
    for toks in docs:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    return df


def remove_rare(docs: list[list[str]], df: dict, k: int) -> list[list[str]]:
    """Remove tokens whose training document frequency is below k (unseen -> 0)."""
    return [[t for t in toks if df.get(t, 0) >= k] for toks in docs]

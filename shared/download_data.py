"""Download the pinned public data of the study and check the SHA-256 digests.

Usage:  python download_data.py <work_dir> <part> [<part> ...]
Files are written to <work_dir>/.cache/data (datasets) and <work_dir>/.cache/hf (models),
the layout that the experiment scripts expect (they read the environment variable
CS_WORKDIR, which must point to <work_dir>). Digests and versions are those of the
files used for the reported results and are listed in the manifest files next to
this script.

Parts
  hf        Hugging Face datasets at pinned revisions (hf_manifest.json)
  minilm    the sentence encoder all-MiniLM-L6-v2 at a pinned revision
"""
import hashlib
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
work = sys.argv[1]
parts = set(sys.argv[2:])
if not parts:
    raise SystemExit(__doc__)
DATA = os.path.join(work, ".cache", "data")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, out, digest):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if not os.path.exists(out) or sha256(out) != digest:
        print("downloading", url, flush=True)
        urllib.request.urlretrieve(url, out)
    got = sha256(out)
    if got != digest:
        raise SystemExit(f"checksum mismatch for {out}: {got} != {digest}")


if "hf" in parts:
    man = json.load(open(os.path.join(HERE, "hf_manifest.json")))
    for key, v in man.items():
        owner, name, path = key.split("/", 2)
        url = f"https://huggingface.co/datasets/{owner}/{name}/resolve/{v['revision']}/{path}"
        out = os.path.join(DATA, f"{owner}__{name}", path.replace("/", "__"))
        fetch(url, out, v["sha256"])
    json.dump(man, open(os.path.join(DATA, "hf_manifest.json"), "w"), indent=1)

if "minilm" in parts:
    from huggingface_hub import snapshot_download
    snapshot_download("sentence-transformers/all-MiniLM-L6-v2", revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                      cache_dir=os.path.join(work, ".cache", "hf"),
                      allow_patterns=["*.json", "*.txt", "model.safetensors", "modules.json", "1_Pooling/*"])

print("done")

#!/usr/bin/env python3
"""Download the 25 packaged models (five tar files, one per official split, about 1.5 GB each) from this repository's GitHub release,
check each SHA-256 and unpack into ./weights/ (next to the config and tokenizer that are already in the repository).

    python fetch_weights.py              # all five splits
    python fetch_weights.py --splits 0   # only split seed_0 (enough for `python verify.py --splits 0` if your verify.py supports it)
"""
import argparse, hashlib, tarfile, urllib.request, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
REL = "https://github.com/ai3inc/pepbench-nc-hemolytic/releases/download/v1.0.0"
SHA = {'weights_seed_0.tar': 'aa684195000b0b1b1d021cca31b190e870548bfdddcdf73ea35c5e201ce42d55', 'weights_seed_1.tar': '6c50e2247d873c6e149ab982775c27e1bb22e93e32aa668e775cac2a7629e343', 'weights_seed_2.tar': 'd25001a7cac2a189f4161fece08bf0e87e6ccfcb983254ef99dc0f130ceb6d76', 'weights_seed_3.tar': 'e9fad05023aaa03601b2bf31973590ada917e9f52399e80bc3dcd646827d9061', 'weights_seed_4.tar': '1bd5830316fad665202d605846a07f076d388d891e9b81a17b7732e4e9235b7b'}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", nargs="*", type=int, default=[0, 1, 2, 3, 4]); a = ap.parse_args()
    cache = HERE / "assets"; cache.mkdir(exist_ok=True)
    for k in a.splits:
        name = f"weights_seed_{k}.tar"; tar = cache / name
        if not tar.exists():
            print("downloading", name, flush=True)
            urllib.request.urlretrieve(f"{REL}/{name}", tar)
        h = hashlib.sha256()
        with open(tar, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
        if h.hexdigest() != SHA[name]:
            sys.exit(f"{name}: SHA-256 mismatch (got {h.hexdigest()[:16]}..., want {SHA[name][:16]}...); delete assets/{name} and retry")
        with tarfile.open(tar) as t:
            t.extractall(HERE / "weights", filter="data")
        print("ok", name, flush=True)
    print("weights are in", HERE / "weights")

if __name__ == "__main__":
    main()

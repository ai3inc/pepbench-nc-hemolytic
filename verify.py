#!/usr/bin/env python3
"""One-command verification of the nc-hemolytic benchmark model.

    python verify.py                      # all 25 models (5 splits x 5 seeds), GPU if present
    python verify.py --members 1          # quick: one model per split (single-model numbers)
    python verify.py --device cpu

What it does
  1. downloads PepBenchmark `nc-hemolytic` (PepBenchData-50) from the public Hugging Face
     dataset jiahuizhang/PepBenchData at a pinned revision and checks the file hashes,
  2. loads each split's checkpoints (fp16 safetensors, cast to fp32 for scoring),
  3. scores the split's official test rows, and prints test ROC-AUC per split and mean +/- sd.

The benchmark number is the 5-model seed ensemble per split (percentile-rank average), the
unit in which the recorded 99.26 was produced. Single-model numbers are printed as well.
Needs: python>=3.9, torch, transformers, safetensors, numpy, pandas.
"""
import os as _os
_os.environ.setdefault("USE_HUB_KERNELS", "NO")  # no third-party kernel code from the Hub; plain PyTorch ops
import argparse, hashlib, json, os, sys, urllib.request
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = "jiahuizhang/PepBenchData"
REV = "2b5dec29c8300587978fe677979453ea5c777f78"
CELL = "PepBenchData-50/nc-hemolytic"
FILES = {  # sha1 of the bytes used in the recorded runs and in this one
    "fasta.csv": "f209fc291d45182d95eea64d11d3bd1e8cd96d2d",
    "label.csv": "d69c9264f6498560aa7ced1a1d10d2d75896a1ba",
    "ecfp_split.json": "d196100c8640e3a61124e362bc5889d1db21a5cb",
}
MAXLEN = 128
SPLITS = [f"seed_{i}" for i in range(5)]


def fetch_pepbench(dest):
    """Download the three files this benchmark needs from the public source; verify sha1."""
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    for name, want in FILES.items():
        p = dest / name
        if not p.exists() or hashlib.sha1(p.read_bytes()).hexdigest() != want:
            url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{CELL}/{name}"
            print(f"[data] downloading {url}", flush=True)
            with urllib.request.urlopen(url, timeout=120) as r:
                p.write_bytes(r.read())
        got = hashlib.sha1(p.read_bytes()).hexdigest()
        if got != want:
            sys.exit(f"[data] {name}: sha1 {got} != expected {want}. The public file changed; "
                     f"the numbers below would not be comparable. Stop.")
    return dest


def load_cell(data_dir):
    import pandas as pd
    d = Path(data_dir)
    lab = pd.read_csv(d / "label.csv", dtype=str)
    fa = pd.read_csv(d / "fasta.csv", dtype=str)
    y = lab.feature.astype(int).values
    seqs = [str(s).strip().upper() for s in fa.feature.values]
    sp = json.loads((d / "ecfp_split.json").read_text())
    return seqs, y, sp


def auc(yy, ss):
    """ROC-AUC with average ranks for ties (same function as the recorded runs)."""
    from collections import defaultdict
    yy = np.asarray(yy); ss = np.asarray(ss, float)
    if yy.sum() == 0 or yy.sum() == len(yy): return float("nan")
    o = np.argsort(ss); r = np.empty(len(ss)); r[o] = np.arange(1, len(ss) + 1)
    d = defaultdict(list)
    for i, v in enumerate(ss): d[v].append(i)
    for v, ix in d.items():
        if len(ix) > 1:
            m = float(np.mean([r[i] for i in ix]))
            for i in ix: r[i] = m
    n1 = float((yy == 1).sum()); n0 = len(yy) - n1
    return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pct(v):
    return np.interp(v, np.sort(v), np.linspace(0, 1, len(v)))


def load_member(member_dir, config_path, device):
    """Build the ESM-2 150M classifier and load a member's fp16 shards (cast to fp32)."""
    import torch
    from safetensors.torch import load_file
    from transformers import EsmConfig, EsmForSequenceClassification
    member_dir = Path(member_dir)
    idx = json.loads((member_dir / "model.safetensors.index.json").read_text())
    model = EsmForSequenceClassification(EsmConfig.from_pretrained(str(Path(config_path).parent)))
    sd = {}
    for shard in sorted(set(idx["weight_map"].values())):
        sd.update(load_file(str(member_dir / shard)))
    sd = {k: v.float() for k, v in sd.items()}
    res = model.load_state_dict(sd, strict=False)
    bad = [k for k in res.missing_keys if "inv_freq" not in k and "position_ids" not in k]
    if bad or res.unexpected_keys:
        sys.exit(f"[load] unexpected checkpoint mismatch: missing {bad[:5]} unexpected {res.unexpected_keys[:5]}")
    return model.to(device).eval()


def score(model, tok, seqs, rows, device, batch=32):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            ix = rows[i:i + batch]
            t = tok([seqs[j] for j in ix], truncation=True, max_length=MAXLEN,
                    padding="max_length", return_tensors="pt").to(device)
            lg = model(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).logits.float()
            out.append(torch.softmax(lg, -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(HERE / "weights"))
    ap.add_argument("--data", default=str(HERE / "pepbench_data"))
    ap.add_argument("--members", type=int, default=5, help="models per split to use (1..5)")
    ap.add_argument("--splits", nargs="*", default=SPLITS, help="subset of seed_0..seed_4 (default: all five)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", default=None, help="write the numbers to this file")
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    W = Path(a.weights)
    fetch_pepbench(a.data)
    seqs, y, sp = load_cell(a.data)
    print(f"[cell] {len(y)} rows, {int(y.sum())} positive; splits {sorted(sp)}; device {dev}", flush=True)
    tok = AutoTokenizer.from_pretrained(str(W / "tokenizer"))
    res = {"ensemble": {}, "single_model_member0": {}, "members": {}}
    for name in a.splits:
        te = np.array(sp[name]["test"])
        mem = sorted(p for p in (W / name).iterdir() if p.is_dir())[:a.members]
        if not mem:
            sys.exit(f"[weights] no members under {W/name}")
        ps = []
        for m in mem:
            model = load_member(m, W / "config.json", dev)
            ps.append(score(model, tok, seqs, te, dev)); del model
        per = [auc(y[te], p) * 100 for p in ps]
        ens = auc(y[te], np.mean([pct(p) for p in ps], axis=0)) * 100
        res["ensemble"][name] = ens; res["single_model_member0"][name] = per[0]
        res["members"][name] = per
        print(f"[{name}] test n={len(te)} | ensemble of {len(ps)}: {ens:.2f} | single models: "
              + " ".join(f"{v:.2f}" for v in per), flush=True)
    e = np.array(list(res["ensemble"].values())); s0 = np.array(list(res["single_model_member0"].values()))
    print(f"\nROC-AUC x100 over the {len(e)} official splits (mean +/- sd, ddof=1)")
    print(f"  ensemble of {a.members} models per split : {e.mean():.2f} +/- {e.std(ddof=1):.2f}")
    print(f"  one model per split (first member)   : {s0.mean():.2f} +/- {s0.std(ddof=1):.2f}")
    print("recorded by AI3 (ensemble, 2026-11-29): 99.26 +/- 0.44")
    res["summary"] = {"ensemble_mean": e.mean(), "ensemble_sd": e.std(ddof=1),
                      "single_mean": s0.mean(), "single_sd": s0.std(ddof=1), "members_used": a.members}
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()

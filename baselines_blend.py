#!/usr/bin/env python3
"""Reproduced ECFP4 baselines (C634 code) and the frozen-ESM + blend arm (C632/C633 code) on the
same five official splits, plus the paired split-by-split comparison (C634b logic).

Reads the tuned scores written by train_ncft.py (scores_seed_k.npz). Not part of the packaged model:
the baselines and the frozen arm exist only so the comparison can be paired.

    python baselines_blend.py --data /workspace/data --out /workspace/out
"""
import os as _os
_os.environ.setdefault("USE_HUB_KERNELS", "NO")  # no third-party kernel code from the Hub; plain PyTorch ops
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import fetch_pepbench, load_cell, auc, pct, SPLITS, REPO, REV, CELL  # noqa
import urllib.request

SEEDS = (20261127, 11, 23, 37, 41)
N_TREES = 500
NBITS, RADIUS = 2048, 2
E150, REV150, LAYER = "facebook/esm2_t30_150M_UR50D", "a695f6045e2e", 30
SMILES_SHA1 = "cce641dd30e447e11f051d419db8d9832906ac56"
RECORDED = {"lightgbm": [96.32, 94.8, 96.51, 96.47, 95.09], "xgboost": [96.42, 94.73, 96.75, 96.43, 95.21],
            "rf": [96.15, 93.78, 96.5, 95.58, 95.69]}


def get_smiles(data):
    p = Path(data) / "smiles.csv"
    if not p.exists() or hashlib.sha1(p.read_bytes()).hexdigest() != SMILES_SHA1:
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{CELL}/smiles.csv"
        with urllib.request.urlopen(url, timeout=120) as r: p.write_bytes(r.read())
    assert hashlib.sha1(p.read_bytes()).hexdigest() == SMILES_SHA1, "smiles.csv changed"
    import pandas as pd
    return [str(s) for s in pd.read_csv(p, dtype=str).feature.values]


def ecfp4(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    try:
        from rdkit.Chem import AllChem
        legacy = AllChem.GetMorganFingerprintAsBitVect
    except Exception:
        legacy = None
    gen = None
    if legacy is None:
        from rdkit.Chem import rdFingerprintGenerator
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=NBITS)
    X = np.zeros((len(smiles), NBITS), np.float32); bad = 0
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None: bad += 1; continue
        if legacy is not None:
            fp = legacy(m, RADIUS, nBits=NBITS)
            X[i] = np.frombuffer(fp.ToBitString().encode(), dtype=np.uint8) - ord("0")
        else:
            X[i] = gen.GetFingerprintAsNumPy(m)
    print(f"[ecfp4] {X.shape} unparsed {bad}", flush=True)
    return X, bad


def embed_frozen(seqs):
    """C632 `embed`: frozen ESM-2 150M, layer 30, mean over residues (no BOS/EOS), fp16 on GPU."""
    import torch
    from transformers import AutoTokenizer, EsmModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(E150, revision=REV150)
    m = EsmModel.from_pretrained(E150, revision=REV150, output_hidden_states=True).eval().to(dev)
    if dev == "cuda": m = m.half()
    out = np.zeros((len(seqs), m.config.hidden_size), np.float32)
    order = np.argsort([len(x) for x in seqs], kind="stable")
    with torch.no_grad():
        for i in range(0, len(order), 8):
            ix = order[i:i + 8]
            t = tok([seqs[j] for j in ix], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
            h = m(**t).hidden_states[LAYER].float()
            msk = t["attention_mask"].clone(); msk[:, 0] = 0
            msk[torch.arange(msk.shape[0]), t["attention_mask"].sum(1) - 1] = 0
            msk = msk.unsqueeze(-1).float()
            out[ix] = ((h * msk).sum(1) / msk.sum(1).clamp(min=1)).cpu().numpy()
    print(f"[frozen] {out.shape}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out)
    fetch_pepbench(a.data)
    seqs, y, sp = load_cell(a.data)
    from sklearn.ensemble import RandomForestClassifier
    import sklearn
    ver = {"sklearn": sklearn.__version__}
    X, bad = ecfp4(get_smiles(a.data))
    models = {}
    import lightgbm as lgb, xgboost as xgb
    ver.update(lightgbm=lgb.__version__, xgboost=xgb.__version__)
    models["lightgbm"] = lambda: lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=20261127)
    models["xgboost"] = lambda: xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6, verbosity=0, random_state=20261127, eval_metric="logloss")
    models["rf"] = lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=3, class_weight="balanced", random_state=20261127, n_jobs=-1)
    E = embed_frozen(seqs)
    per = {k: [] for k in models}; frozen_auc, blend_auc, tuned_auc = [], [], []
    for name in SPLITS:
        f = sp[name]; tr, te = np.array(f["train"]), np.array(f["test"])
        for k, mk in models.items():
            p = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            per[k].append(round(auc(y[te], p) * 100, 2))
        fr = [RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=3, class_weight="balanced", random_state=sd, n_jobs=-1)
              .fit(E[tr], y[tr]).predict_proba(E[te])[:, 1] for sd in SEEDS]
        frozen = np.mean([pct(r) for r in fr], axis=0)
        z = np.load(out / f"scores_{name}.npz")
        assert (z["test_rows"] == te).all()
        tuned = z["ensemble_fp32"]
        blend = (frozen + tuned) / 2.0
        frozen_auc.append(round(auc(y[te], frozen) * 100, 2))
        tuned_auc.append(round(auc(y[te], tuned) * 100, 2)); blend_auc.append(round(auc(y[te], blend) * 100, 2))
        np.savez_compressed(out / f"blend_{name}.npz", frozen=frozen, blend=blend)
        print(f"[{name}] " + " | ".join(f"{k} {per[k][-1]:.2f}" for k in per) +
              f" | frozen {frozen_auc[-1]:.2f} | tuned {tuned_auc[-1]:.2f} | blend {blend_auc[-1]:.2f}", flush=True)
    ms = lambda v: (round(float(np.mean(v)), 2), round(float(np.std(v, ddof=1)), 2))
    arms = {"tuned": tuned_auc, "blend": blend_auc}
    paired = {}
    for arm, e in arms.items():
        for b, bv in per.items():
            d = [round(x - z_, 2) for x, z_ in zip(e, bv)]
            paired[f"{arm}_vs_{b}"] = {"diffs": d, "mean": round(float(np.mean(d)), 2), "min": min(d), "all_positive": bool(all(x > 0 for x in d))}
    n_pos = sum(sum(x > 0 for x in v["diffs"]) for v in paired.values())
    n_tuned = sum(sum(x > 0 for x in v["diffs"]) for k, v in paired.items() if k.startswith("tuned"))
    res = {"baselines": {k: {"per_split": v, "mean": ms(v)[0], "sd": ms(v)[1], "recorded_C634_per_split": RECORDED[k],
                              "recorded_C634_mean": round(float(np.mean(RECORDED[k])), 2)} for k, v in per.items()},
           "frozen_esm150_rf": {"per_split": frozen_auc, "mean": ms(frozen_auc)[0], "sd": ms(frozen_auc)[1]},
           "tuned_ensemble_fp32": {"per_split": tuned_auc, "mean": ms(tuned_auc)[0], "sd": ms(tuned_auc)[1]},
           "blend": {"per_split": blend_auc, "mean": ms(blend_auc)[0], "sd": ms(blend_auc)[1]},
           "paired": paired, "paired_positive_of_30": n_pos, "paired_positive_of_15_tuned_only": n_tuned,
           "ecfp4_unparsed": bad, "versions": ver}
    (out / "baselines_blend.json").write_text(json.dumps(res, indent=1))
    print(f"[paired] positive {n_pos}/30 (tuned arm only {n_tuned}/15)", flush=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Assemble results.json from the pod outputs (fold_seed_k.json, scores_seed_k.npz, baselines_blend.json).
numpy only. Usage: python assemble_results.py <pod_out_dir> <results.json> [scores_dir]"""
import json, sys, datetime
from pathlib import Path
import numpy as np

REC_C633 = {"seed_0": 99.17, "seed_1": 99.85, "seed_2": 99.14, "seed_3": 99.49, "seed_4": 98.67}
REC_MEAN, REC_SD, TOL = 99.26, 0.44, 1.0


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    from collections import defaultdict
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    d = defaultdict(list)
    for i, v in enumerate(s): d[v].append(i)
    for v, ix in d.items():
        if len(ix) > 1:
            m = float(np.mean([r[i] for i in ix]))
            for i in ix: r[i] = m
    n1 = float((y == 1).sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y, s):
    """Average precision (step-wise, tie-aware; same definition as sklearn.average_precision_score)."""
    y = np.asarray(y); s = np.asarray(s, float)
    o = np.argsort(-s, kind="stable"); y, s = y[o], s[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]  # last index of each distinct threshold
    tp, fp = tp[last], fp[last]
    prec = tp / (tp + fp); rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def ms(v): return round(float(np.mean(v)), 2), round(float(np.std(v, ddof=1)), 2)


def main():
    pod, outp = Path(sys.argv[1]), Path(sys.argv[2])
    scores_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    per, e32, e16, all_members, m0 = {}, [], [], [], []
    versions = {}
    for k in range(5):
        name = f"seed_{k}"
        fj = json.loads((pod / f"fold_{name}.json").read_text())
        z = np.load(pod / f"scores_{name}.npz")
        y = z["y_test"]; versions = fj["versions"]
        mem = []
        for i, m in enumerate(fj["members"]):
            p32, p16 = z["member_probs_fp32"][i], z["member_probs_fp16"][i]
            mem.append({"seed": m["seed"], "auroc_fp32": round(auroc(y, p32) * 100, 2), "auprc_fp32": round(auprc(y, p32) * 100, 2),
                        "auroc_fp16_reloaded": round(auroc(y, p16) * 100, 2), "epochs_run": m["epochs_run"],
                        "best_epoch_index": m["best_epoch_index"], "best_valid_loss": m["best_valid_loss"]})
        if scores_dir is not None:  # row index + scores only: no sequence, no label
            scores_dir.mkdir(parents=True, exist_ok=True)
            with open(scores_dir / f"{name}_test_scores.csv", "w") as fh:
                fh.write("row_index," + ",".join(f"member_{i}_prob_fp32" for i in range(len(z["member_probs_fp32"]))) + ",ensemble_percentile_score_fp32\n")
                for j, r_ in enumerate(z["test_rows"]):
                    fh.write(f"{int(r_)}," + ",".join(f"{z['member_probs_fp32'][i][j]:.6f}" for i in range(len(z["member_probs_fp32"]))) + f",{z['ensemble_fp32'][j]:.6f}\n")
        a32, a16 = auroc(y, z["ensemble_fp32"]) * 100, auroc(y, z["ensemble_fp16"]) * 100
        per[name] = {"n_test": int(len(y)), "n_test_positive": int(y.sum()),
                     "ensemble_auroc_fp32": round(a32, 2), "ensemble_auprc_fp32": round(auprc(y, z["ensemble_fp32"]) * 100, 2),
                     "ensemble_auroc_fp16_reloaded": round(a16, 2), "ensemble_auprc_fp16_reloaded": round(auprc(y, z["ensemble_fp16"]) * 100, 2),
                     "recorded_C633_tuned_auroc": REC_C633[name], "members": mem, "train_seconds": fj["seconds"]}
        e32.append(a32); e16.append(a16); all_members += [m["auroc_fp32"] for m in mem]; m0.append(mem[0]["auroc_fp32"])
    mean32, sd32 = ms(e32); mean16, sd16 = ms(e16)
    acc = {"rule": "mean ensemble AUROC over the 5 splits within 1.0 of 99.26 (98.26 to 100.26), fp32 scores of the training run",
           "recorded": {"mean": REC_MEAN, "sd": REC_SD}, "measured_mean": mean32, "measured_sd": sd32,
           "difference_to_recorded": round(mean32 - REC_MEAN, 2), "accepted": bool(abs(mean32 - REC_MEAN) <= TOL),
           "fp16_reloaded_mean": mean16, "fp16_reloaded_sd": sd16, "fp16_minus_fp32_mean": round(mean16 - mean32, 3)}
    res = {"run": {"date": str(datetime.date.today()), "task": "PepBenchmark nc-hemolytic (PepBenchData-50), official ecfp_split seed_0..seed_4, test AUROC x100",
                   "base_model": "facebook/esm2_t30_150M_UR50D @ a695f6045e2e32885fa60af20c13cb35398ce30c", "versions": versions,
                   "unit": "5-model seed ensemble per split (percentile-rank average), 25 models in total"},
           "acceptance": acc, "per_split": per,
           "single_model": {"first_member_per_split_mean_sd": ms(m0), "all_25_models_mean_sd": ms(all_members),
                            "all_25_models_min_max": [min(all_members), max(all_members)]}}
    bb = pod / "baselines_blend.json"
    if bb.exists(): res["baselines_and_paired"] = json.loads(bb.read_text())
    res["recorded_external_cells_not_recomputed"] = {
        "source": "SOTA_CLAIM_2026-11-29.md section 6 (C636)",
        "E9_1926_peptides_trained_on_nc_hemolytic_finetune_auroc": 0.5903, "E9_per_seed": [0.6094, 0.5756, 0.5686, 0.5808, 0.5841],
        "E9_frozen_forest_trained_on_nc": 0.5901,
        "note": "quoted as recorded, not recomputed in this run"}
    outp.write_text(json.dumps(res, indent=1))
    print(json.dumps({"acceptance": acc, "per_split_ensemble_fp32": {k: v["ensemble_auroc_fp32"] for k, v in per.items()},
                      "single": res["single_model"]}, indent=1))


if __name__ == "__main__":
    main()

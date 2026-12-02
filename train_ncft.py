#!/usr/bin/env python3
"""Re-train the recorded nc-hemolytic fine-tune for ONE official split and save the weights.

The training loop is the 'tuned' arm of AI3's C633 script (closing_the_gap_with_the_finetune_arm),
copied without changes to the recipe: ESM-2 150M (rev a695f6045e2e), lr 5e-5, micro-batch 8 x
accumulation 8, <= 20 epochs, patience 5 on the split's valid loss, fp32, five model seeds
(20261127, 11, 23, 37, 41), percentile-rank average of the five test score vectors.
Additions (do not touch training): per-model fp16 safetensors shards (<= 99 MB), saved scores,
per-epoch validation loss, and a re-score of the packaged fp16 weights through verify.load_member.

    python train_ncft.py --fold seed_0 --out /workspace/out --data /workspace/data
"""
import os as _os
_os.environ.setdefault("USE_HUB_KERNELS", "NO")  # no third-party kernel code from the Hub; plain PyTorch ops
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import fetch_pepbench, load_cell, auc, pct, load_member, score, MAXLEN  # noqa

E150 = "facebook/esm2_t30_150M_UR50D"
REV150 = "a695f6045e2e"
SEEDS = (20261127, 11, 23, 37, 41)
BATCH, LR, EPOCHS, PATIENCE, ACCUM = 8, 5e-5, 20, 5, 8
SHARD_BYTES = 99_000_000


def save_fp16_shards(state, out_dir):
    """fp16 safetensors, parameters only (float tensors; rotary inv_freq is recomputed at load)."""
    import torch
    from safetensors.torch import save_file
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    keep = {k: v.to(torch.float16).contiguous() for k, v in state.items()
            if v.is_floating_point() and "inv_freq" not in k}
    dropped = sorted(set(state) - set(keep))
    shards, cur, cur_b = [], {}, 0
    for k, v in keep.items():
        b = v.numel() * 2
        if cur and cur_b + b > SHARD_BYTES:
            shards.append(cur); cur, cur_b = {}, 0
        cur[k] = v; cur_b += b
    if cur: shards.append(cur)
    wm, total = {}, 0
    for i, sh in enumerate(shards, 1):
        fn = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file(sh, str(out_dir / fn), metadata={"format": "pt"})
        for k, v in sh.items(): wm[k] = fn; total += v.numel() * 2
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total, "dtype": "float16"}, "weight_map": wm}, indent=1))
    return dropped, total, len(shards)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seeds", type=int, default=len(SEEDS), help="debug only; the recipe is 5")
    a = ap.parse_args()
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, EsmForSequenceClassification
    import transformers

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fetch_pepbench(a.data)
    seqs, y, sp = load_cell(a.data)
    f = sp[a.fold]
    tr, va, te = np.array(f["train"]), np.array(f["valid"]), np.array(f["test"])
    global EPOCHS
    if os.environ.get("NCFT_SMOKE"):  # plumbing test only, never used for results
        tr, va, te, EPOCHS = tr[:64], va[:32], te[:32], 1
    print(f"[{a.fold}] train {len(tr)} valid {len(va)} test {len(te)} | torch {torch.__version__} "
          f"transformers {transformers.__version__} | cuda {torch.cuda.is_available()}", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(E150, revision=REV150)

    class DS(Dataset):
        def __init__(self, idx): self.idx = list(idx)
        def __len__(self): return len(self.idx)
        def __getitem__(self, i):
            j = self.idx[i]
            t = tok(seqs[j], truncation=True, max_length=MAXLEN, padding="max_length",
                    return_tensors="pt")
            return t["input_ids"][0], t["attention_mask"][0], int(y[j])

    members, probs, probs16, t0 = [], [], [], time.time()
    for mi, sd in enumerate(SEEDS[:a.seeds]):
        torch.manual_seed(sd)
        mdl = EsmForSequenceClassification.from_pretrained(E150, revision=REV150, num_labels=2).to(dev)
        opt = torch.optim.AdamW(mdl.parameters(), lr=LR)
        dl_tr = DataLoader(DS(tr), batch_size=BATCH, shuffle=True)
        dl_va = DataLoader(DS(va), batch_size=BATCH)
        dl_te = DataLoader(DS(te), batch_size=BATCH)
        best, state, bad, vlosses, best_ep = float("inf"), None, 0, [], -1
        for ep in range(EPOCHS):
            mdl.train(); opt.zero_grad()
            for bi, (ids, am, yy) in enumerate(dl_tr):
                o = mdl(input_ids=ids.to(dev), attention_mask=am.to(dev), labels=yy.to(dev))
                (o.loss / ACCUM).backward()
                if (bi + 1) % ACCUM == 0:
                    opt.step(); opt.zero_grad()
            opt.step(); opt.zero_grad()
            mdl.eval(); vl, nb = 0.0, 0
            with torch.no_grad():
                for ids, am, yy in dl_va:
                    vl += float(mdl(input_ids=ids.to(dev), attention_mask=am.to(dev),
                                    labels=yy.to(dev)).loss); nb += 1
            vl /= max(1, nb); vlosses.append(round(vl, 5))
            if vl < best - 1e-4:
                best, bad, best_ep = vl, 0, ep
                del state
                state = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE: break
        if state is not None: mdl.load_state_dict(state)
        mdl.eval(); ps = []
        with torch.no_grad():
            for ids, am, _ in dl_te:
                lg = mdl(input_ids=ids.to(dev), attention_mask=am.to(dev)).logits.float()
                ps.append(torch.softmax(lg, -1)[:, 1].cpu().numpy())
        p = np.concatenate(ps)
        a32 = auc(y[te], p) * 100
        mdir = out / "weights" / a.fold / f"member_{mi}_seed_{sd}"
        dropped, total, nsh = save_fp16_shards(state, mdir)
        del mdl; torch.cuda.empty_cache() if dev == "cuda" else None
        # re-score the packaged fp16 weights through the same loader verify.py uses
        if mi == 0:
            cfg_dir = out / "weights"; cfg_dir.mkdir(exist_ok=True)
            EsmForSequenceClassification.config_class.from_pretrained(E150, revision=REV150, num_labels=2) \
                .save_pretrained(str(cfg_dir))
            tok.save_pretrained(str(cfg_dir / "tokenizer"))
        m16 = load_member(mdir, out / "weights" / "config.json", dev)
        p16 = score(m16, tok, seqs, te, dev); del m16
        a16 = auc(y[te], p16) * 100
        probs.append(p); probs16.append(p16)
        members.append({"member": mi, "seed": sd, "auroc_fp32": round(a32, 4), "auroc_fp16_reloaded": round(a16, 4),
                        "best_epoch_index": best_ep, "epochs_run": len(vlosses), "best_valid_loss": round(best, 5),
                        "valid_loss_per_epoch": vlosses, "shards": nsh, "fp16_bytes": total,
                        "tensors_not_saved": dropped, "max_abs_prob_diff_fp32_vs_fp16": float(np.abs(p - p16).max())})
        print(f"[{a.fold}] member {mi} seed {sd}: AUROC fp32 {a32:.2f} | fp16 reloaded {a16:.2f} | "
              f"epochs {len(vlosses)} (best {best_ep}) | {time.time()-t0:.0f}s", flush=True)

    ens32 = np.mean([pct(p) for p in probs], axis=0)
    ens16 = np.mean([pct(p) for p in probs16], axis=0)
    e32, e16 = auc(y[te], ens32) * 100, auc(y[te], ens16) * 100
    print(f"[{a.fold}] ENSEMBLE of {len(probs)}: fp32 {e32:.2f} | fp16 reloaded {e16:.2f}", flush=True)
    np.savez_compressed(out / f"scores_{a.fold}.npz", test_rows=te, y_test=y[te],
                        member_probs_fp32=np.array(probs), member_probs_fp16=np.array(probs16),
                        ensemble_fp32=ens32, ensemble_fp16=ens16)
    (out / f"fold_{a.fold}.json").write_text(json.dumps({
        "fold": a.fold, "n_train": len(tr), "n_valid": len(va), "n_test": len(te),
        "ensemble_auroc_fp32": round(e32, 4), "ensemble_auroc_fp16_reloaded": round(e16, 4),
        "members": members, "seconds": round(time.time() - t0),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "numpy": np.__version__}, "base_model": E150, "base_revision": REV150,
        "recipe": {"lr": LR, "micro_batch": BATCH, "accum": ACCUM, "max_epochs": EPOCHS,
                   "patience": PATIENCE, "maxlen": MAXLEN, "fp32": True, "seeds": list(SEEDS)}}, indent=1))
    print("[done]", flush=True)


if __name__ == "__main__":
    main()

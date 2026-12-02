# PROTOCOL: reproduce the nc-hemolytic 99.26 and package the weights

Written 2026-12-02, before any training job of this run was started. Recipe changes after this point are not allowed.

## Why this exists

AI3 recorded a ROC-AUC of 99.26 +/- 0.44 on the PepBenchmark `nc-hemolytic` task (fine-tuned ESM-2 150M, 5 official `ecfp_split` splits; best published model 96.3, LightGBM on ECFP4). The weights were never saved (`HANDOFF_SOTA_FINAL_2026-11-30.md` section 14: no `torch.save`, no `.pt` files). This run re-trains with the recorded recipe, saves the weights, and tests whether the recorded number comes back.

## Sources of the recipe (all read-only, in `~/projects/biotox-humanaxis`)

* `SOTA_CLAIM_2026-11-29.md` (claim, section 4 recipe line, section 6 external cell E9 = 0.5903)
* `scripts/c633_closing_the_gap_with_the_finetune_arm.py` + `results/C633_closing_the_gap_with_the_finetune_arm.json` (the 99.26 +/- 0.44, per split 99.17 / 99.85 / 99.14 / 99.49 / 98.67)
* `scripts/c634_the_papers_baseline_reproduced.py` + `results/C634_the_papers_baseline_reproduced.json` (LightGBM 95.84, XGBoost 95.91, RF 95.54 on ECFP4)
* `scripts/c634b_paired_split_by_split.py` (the paired comparison, "30 of 30")
* `scripts/c632_benchmark_parity_on_nc_hemolytic.py` (the frozen ESM arm used in the blend)
* `docs/C640_ONE_MODEL_CANNOT_SERVE_BOTH_CLAIMS_2026-11-29.md` (why this model is not the service model), `results/C602_*.json` (the other 150M recipe, on the `hemolytic` cell, not used here)

## Data

PepBenchmark data `PepBenchData-50/nc-hemolytic` from the public Hugging Face dataset `jiahuizhang/PepBenchData` (revision `2b5dec29c8300587978fe677979453ea5c777f78`): `fasta.csv`, `label.csv`, `smiles.csv`, `ecfp_split.json`. 3,904 rows, 1,992 positive. Official splits: the five `seed_0` to `seed_4` entries of `ecfp_split.json` (train 3,123 / valid 390 / test 391 each). SHA-1 of the four files, checked on 2026-12-02 against the copies used in the recorded runs (identical bytes): label d69c9264f6498560aa7ced1a1d10d2d75896a1ba, fasta f209fc291d45182d95eea64d11d3bd1e8cd96d2d, smiles cce641dd30e447e11f051d419db8d9832906ac56, ecfp_split d196100c8640e3a61124e362bc5889d1db21a5cb. The scripts assert these hashes.

## The recipe, as recorded (no tuning)

* Base model `facebook/esm2_t30_150M_UR50D`, revision `a695f6045e2e`, head `EsmForSequenceClassification(num_labels=2)`, fp32 training.
* AdamW (PyTorch defaults except lr), lr 5e-5, micro-batch 8, gradient accumulation 8 (effective 64), optimiser step every 8 micro-batches and once more at the end of each epoch, at most 20 epochs.
* Tokenisation: `max_length=128`, `padding="max_length"`, truncation.
* Early stopping on the split's own `valid` rows (never on test): cross-entropy loss, improvement threshold 1e-4, patience 5, best state kept.
* Five model seeds per split: 20261127, 11, 23, 37, 41 (`torch.manual_seed` before each model is created). Per split, each model scores the split's `test` rows with softmax P(class 1); each model's scores are converted to percentile ranks and the five rank vectors are averaged. That averaged vector is the recorded "tuned" score. AUROC (average ranks for ties) times 100.
* The benchmark unit is therefore a five-model seed ensemble per split (25 models for the five splits). Single-model results are reported too, but they are not what the recorded 99.26 is.
* Repetition protocol: the mean and sd (ddof=1) over the five official splits, as in the paper.

Changes I make, none of which touch training: one process per split instead of a loop over splits (so splits run on separate GPUs in parallel); after test scoring the best state is also written as fp16 safetensors (parameters only, no rotary `inv_freq`/integer buffers, shards of at most 100 MB) and the per-model scores, per-epoch validation loss and epoch counts are saved; the saved fp16 weights are re-loaded and re-scored to check that the packaged file gives the same AUROC. Library versions are whatever `pip` installs on the pod today (the recorded versions were not written down); they are recorded in `results.json`.

## Baselines and paired comparison (as the notes did)

* ECFP4 baselines: `c634` code unchanged (RDKit Morgan radius 2, 2048 bits, from `smiles.csv`; LightGBM 400 trees lr 0.05 31 leaves, XGBoost 400 trees lr 0.05 depth 6, RF 500 trees min leaf 3 balanced; `random_state` 20261127), re-run on the pod on the same five splits.
* Frozen arm and blend: ESM-2 150M frozen mean-pooled layer-30 embeddings + RF (500 trees, five seeds, percentile-averaged), blend = mean of the frozen and tuned score vectors, exactly as `c632`/`c633`. This arm is re-run only so the notes' count of 30 comparisons can be reproduced; it is not packaged.
* Paired comparison: per split, our AUROC minus the baseline's AUROC, for {tuned, blend} x {LightGBM, XGBoost, RF} x 5 splits = 30 differences (15 of them for the packaged tuned arm). Reported: number positive, smallest difference, mean difference. The comparison is against our own reproduced baselines, not against the paper's printed row (96.3 / 96.2 / 96.1).

## Acceptance rule

The reproduction is accepted if the mean tuned (five-model ensemble) AUROC over the five splits is within 1.0 of 99.26, that is between 98.26 and 100.26. The check uses the fp32 scores produced during training. The re-scored fp16 numbers are reported next to it and, if they differ by more than 0.1 in the mean, the difference is stated in the model card. The baselines are also expected within 1.0 of the recorded C634 means (95.84 / 95.91 / 95.54) for the comparison to be called reproduced. The paired result is whatever it comes out as.

## If the reproduction fails

Stop and report the numbers. No change of learning rate, epochs, patience, seeds, batch, max length, early-stopping rule or data to approach 99.26, no re-running seeds to pick a better run, no dropping splits. One infrastructure failure (pod crash, out of memory) may be re-run once with the identical command and is disclosed. If the result misses the rule, the package is still written with the measured numbers and the model card says it is a failed reproduction of the recorded figure.

## Compute and hygiene

One disposable GPU pod (new, nothing else touched), deleted at the end and confirmed gone.

## Amendment 2026-12-02 (before the training run; no change to the recipe)

The first launch on the pod crashed in three of five processes with a Hub error: transformers 5.25 (installed today) tries to download a third-party rotary-embedding kernel from the Hugging Face Hub when `model.train()` is called, and the Hub rate-limited the pod. Hub kernels are now disabled with `USE_HUB_KERNELS=NO` (plain PyTorch ops, no remote code), and the base model is read from the local cache. No hyper-parameter, seed, split or rule changed, and no result had been produced. The recorded run's library versions are unknown, so this is one more unrecorded difference between that run and this one.

<p align="center">
  <img src="assets/banner.jpg" alt="nc-hemolytic: 99.26 ROC-AUC on PepBenchmark, the paper's recipe reproduced, 25 open models" width="100%">
</p>

<p align="center">
  <a href="#use"><b>Check it yourself</b></a> ·
  <a href="PROTOCOL.md">Protocol</a> ·
  <a href="results.json">Every number</a> ·
  <a href="LICENSE_NOTES.md">Licences</a> ·
  <a href="https://github.com/ai3inc/bioq-tox">BioQ-Tox</a>
</p>

# nc-hemolytic benchmark model (ESM-2 150M fine-tune)

**First among the compared models on PepBenchmark's hemolysis task, with the paper's own recipe reproduced: test ROC-AUC 99.26 +/- 0.44** (mean and sd over the 5 official `nc-hemolytic` splits; best published model 96.3; our reproduction of the paper's best row 95.84).
Anyone can say they beat a benchmark. Here are the 25 models, the recipe, the splits and a script that recomputes every number.

Recipe in one line: ESM-2 150M, fine-tuned on each split's own training rows (lr 5e-5, batch 64, early stopping on the split's validation loss, 5 seeds averaged), scored on that split's test rows.
All numbers below were re-measured on 2026-12-02 by re-training from the recorded recipe, with the protocol written first (`PROTOCOL.md`); you can check them with one command (`python verify.py`).

| Split | Test ROC-AUC (5-model ensemble) | Test AUPRC | ROC-AUC from the packaged fp16 weights | ROC-AUC, one model only (seed 20261127) | Recorded 2026-11-29 |
|---|---|---|---|---|---|
| seed_0 | 99.17 | 97.45 | 99.17 | 98.78 | 99.17 |
| seed_1 | 99.85 | 99.24 | 99.85 | 99.61 | 99.85 |
| seed_2 | 99.14 | 98.16 | 99.14 | 99.13 | 99.14 |
| seed_3 | 99.49 | 97.95 | 99.49 | 99.02 | 99.49 |
| seed_4 | 98.67 | 95.73 | 98.67 | 97.82 | 98.67 |
| **mean +/- sd** | **99.26 +/- 0.44** | | 99.26 +/- 0.44 | 98.87 +/- 0.66 | 99.26 +/- 0.44 |

The benchmark unit is a **5-model seed ensemble per split** (25 models in all, percentile-rank average of their scores), because that is how the recorded 99.26 was produced. Across all 25 single models the test ROC-AUC ranges from 97.42 to 99.88 (mean 99.03).

## What this is

A **benchmark model**: a fine-tune of ESM-2 150M fitted to the PepBenchmark `nc-hemolytic` distribution, released so the benchmark result can be inspected and re-computed. It answers one question: "how well does a fine-tuned protein language model score on the held-out rows of this benchmark, using its official splits?" The comparison and the data are public: `verify.py` downloads PepBenchmark itself and re-computes every number above.

Against the baselines we re-ran on the same five splits (RDKit ECFP4 with LightGBM, XGBoost, random forest, the models of the paper's best row), the fine-tune is higher on every split:

| vs (our reproduction) | Baseline ROC-AUC | Per-split difference (splits 0 to 4) | Mean | Smallest | Wins |
|---|---|---|---|---|---|
| LightGBM | 95.84 +/- 0.82 | +2.85 +5.05 +2.63 +3.02 +3.58 | +3.43 | +2.63 | 5/5 |
| XGBoost | 95.91 +/- 0.88 | +2.75 +5.12 +2.39 +3.06 +3.46 | +3.36 | +2.39 | 5/5 |
| Random forest | 95.54 +/- 1.05 | +3.02 +6.07 +2.64 +3.91 +2.98 | +3.72 | +2.64 | 5/5 |

Paired wins in this run: **15 of 15** comparisons for the fine-tune (all positive); including the blend arm of the original notes (frozen ESM-2 forest averaged with the fine-tune, not packaged here) **30 of 30**. The baselines are our reproductions (within 1.0 of the paper's printed 96.3 / 96.2 / 96.1 for LightGBM / XGBoost / RF; they read 95.84 / 95.91 / 95.54), not the paper's own runs. The paper prints 3,971 rows for this task and the public download has 3,904 (the 67-row difference was never explained), so the comparison with the printed paper numbers is not strictly like for like.

## What it is not

* **It must not be used to screen new peptides.** The model is fitted to the nc-hemolytic distribution. Trained on nc-hemolytic and scored on a different peptide source (the 1,926-peptide E9 cell), the same recipe (fine-tuned on nc-hemolytic training rows) scored **0.5903 ROC-AUC (near chance; the five seeds: 0.6094, 0.5756, 0.5686, 0.5808, 0.5841)**. That figure is quoted as recorded in AI3's notes (SOTA_CLAIM_2026-11-29, section 6); it was measured on earlier checkpoints of the same recipe and was not recomputed in this run.
* **It is not BioQ's served hemolysis model.** BioQ-Hemo is a different model with different weights and a different training pool; **do not quote the number above for BioQ-Hemo, ToxGate or any BioQ service.**
* It is a benchmark result on one task, in-distribution. Higher than the best published model on this benchmark does not mean a better hemolysis predictor in general, and does not mean "best in the world". The benchmark paper is from April 2026 and its comparison models are of the 2023-24 generation (ESM-2, DPLM, ChemBERTa, PepDoRA, Pepland).
* Train and test rows of each split come from the same source (Hemolytik 2, via PepBenchmark) and the same labelling rule. The E9 figure above shows what happens when that changes.

## Use

```
pip install torch transformers safetensors numpy pandas
python fetch_weights.py          # downloads the five split folders (about 1.5 GB each) from the GitHub release, checks SHA-256
python verify.py                 # all 25 models: prints test ROC-AUC per split, mean +/- sd
python verify.py --members 1     # quick check, one model per split
python verify.py --device cpu
```

`verify.py` downloads PepBenchmark `nc-hemolytic` from the public Hugging Face dataset `jiahuizhang/PepBenchData` (pinned revision, SHA-1 checked), loads each split's checkpoints, and recomputes the test ROC-AUC. Weights are fp16 safetensors in shards of at most 100 MB (`weights/seed_K/member_M_seed_S/`), cast to fp32 for scoring; `weights/config.json` and `weights/tokenizer/` are shared. The five split folders `seed_0` to `seed_4` are the five official splits: a checkpoint must only be scored on its own split's test rows.

## Recipe (as recorded, not tuned)

Base `facebook/esm2_t30_150M_UR50D` (revision a695f6045e2e), `EsmForSequenceClassification` with 2 labels, max length 128, AdamW lr 5e-5, micro-batch 8 x accumulation 8, at most 20 epochs, patience 5 on the split's validation cross-entropy, fp32, seeds 20261127, 11, 23, 37, 41. Trained on each split's `train` rows only, early stopping on its `valid` rows, never on `test`. Full text: `PROTOCOL.md`. Training code: `train_ncft.py`; baselines: `baselines_blend.py`; per-split metrics and per-model details: `results.json`.

## Honest notes

* **Reproduction.** The recorded mean 99.26 was reproduced within the acceptance rule (difference +0.00). Every split matches the value recorded on 2026-11-29 to two decimals (largest difference 0.00), and the three baselines match the recorded ones as well. The original library versions were not written down; this run used torch 2.8.0+cu129 and transformers 5.25.0 on one H100, with Hub kernels switched off (`results.json`, `PROTOCOL.md` amendment). Training was not guaranteed bit-exact, so a re-run on other hardware or library versions may differ slightly.
* **fp16 packaging.** Weights are stored in fp16; re-scoring the stored weights gives 99.26 against 99.26 from the fp32 training run (difference +0.000).
* **Single models.** One fine-tuned model per split reads 98.87 +/- 0.66; the 99-level number needs the seed ensemble.
* **No model was fitted on all the training data**; there is no "final" model, only the 25 split models.
* **Licence: unclear on the data side.** See the Licence section below and `LICENSE_NOTES.md`.

## Licence

* **Code**: Apache-2.0 (`LICENSE`).
* **Weights** (`weights/seed_*`): **CC BY-NC 4.0**, for research and benchmarking, with attribution (`LICENSE-WEIGHTS.md`). The training data derive from Hemolytik 2, whose own statements include "intended for non-commercial, academic, and research purposes only" (`LICENSE_NOTES.md`). AI3 Inc. has decided to publish the weights on that footing.
* Nothing from PepBenchmark is bundled (no sequences, no labels; the score files carry row index and score only); `verify.py` downloads the public files itself. Quoted from `LICENSE_NOTES.md` (checked 2026-12-02):

* **ESM-2 (base model, `facebook/esm2_t30_150M_UR50D`)**: model card `license: mit`; the `facebookresearch/esm` licence reads "MIT License. Copyright (c) Meta Platforms, Inc. and affiliates. Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software ... The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software." The full notice is in `NOTICE.txt` and travels with the weights.
* **PepBenchmark data (PepBenchData-50, `nc-hemolytic`)**: the Hugging Face dataset card has no `license` field (API: `"license": null`), the repository has no LICENSE file; the GitHub repository `ZGCI-AI4S-Pep/PepBenchmark` has no LICENSE file (API: `"license": null`) and `pyproject.toml` declares none. The paper says "The data and code are publicly available at https://github.com/ZGCI-AI4S-Pep/PepBenchmark/" and names Hemolytik 2 (Singh et al., 2025) as the source of nc-hemolytic; the only licence line on the paper page, "License: arXiv.org perpetual non-exclusive license", covers the article. Whether weights trained on this data may be published with attribution is **unclear**; attribution is given here as the authors request (below).

## Cite

```
@inproceedings{zhang2026pepbenchmark,
  title={PepBenchmark: A Standardized Benchmark for Peptide Machine Learning},
  author={Zhang, Jiahui and Wang, Rouyi and Zhou, Kuangqi and Xiao, Tianshu and Zhu, Lingyan and Min, Yaosen and Wang, Yang},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026},
  url={https://openreview.net/forum?id=NskQgtSdll}
}
```

arXiv:2604.10531. ESM-2: Lin et al., "Evolutionary-scale prediction of atomic-level protein structure with a language model", Science 379:1123-1130, 2023.

## More from AI3 Inc.

* **[BioQ toxicity check](https://bioq.bio/toxicity-guide)**: the toxicity models of every field in one box, including the models that screen new peptides.
* **[BioQ-Tox](https://github.com/ai3inc/bioq-tox)**: the open models AI3 Inc. built for hemolysis, protein toxins and mitochondrial toxicity, with recipes, weights and head-to-head comparisons.

# Licence notes (checked 2026-12-02)

Question: does publishing fine-tuned weights (ESM-2 150M fine-tuned on PepBenchmark `nc-hemolytic`), with attribution, look permitted?

**Verdict: unclear.** The ESM-2 side is permitted (MIT, notice must be kept). The PepBenchmark data side declares no licence anywhere I could find, and the underlying source (Hemolytik 2) was not confirmed. The package does not redistribute any PepBenchmark data (no sequences, no labels: test-set scores are indexed by row number only; `verify.py` downloads the public files itself). Whether weights trained on data without a stated licence may be published is a legal judgement call and should be settled by the owner, ideally by asking the PepBenchmark authors for a one-line licence statement.

## 1. ESM-2 (base model)

Source: `facebook/esm2_t30_150M_UR50D`, revision `a695f6045e2e32885fa60af20c13cb35398ce30c` (the current main on 2026-12-02; the recorded runs used the same short hash).

Hugging Face model card front matter, verbatim: `license: mit`.

Licence text of the code repository `facebookresearch/esm` (`LICENSE`, fetched 2026-12-02), verbatim:

```
MIT License

Copyright (c) Meta Platforms, Inc. and affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Reading: modification, redistribution and sublicensing are allowed; the copyright and permission notice must travel with copies. The released weights are modified copies of ESM-2, so this notice is included in the release (the block above is the notice). Cite: Lin et al., "Evolutionary-scale prediction of atomic-level protein structure with a language model", Science 379, 1123-1130 (2023).

## 2. PepBenchmark data (PepBenchData-50, task `nc-hemolytic`)

Public source: Hugging Face dataset `jiahuizhang/PepBenchData` (the revision used is `2b5dec29c8300587978fe677979453ea5c777f78`).

* The dataset card has only this front matter (verbatim): `task_categories: - text-classification`, `tags: - biology - peptide - drug-discovery`. There is **no `license:` field**, and the Hugging Face API returns `"license": null`. The repository tree holds `PepBenchData-150`, `PepBenchData-50`, `.gitattributes` and `README.md`; there is no LICENSE file.
* Card text, verbatim: "This dataset is part of **PepBenchmark**, a standardized benchmark for peptide machine learning introduced in the paper [PepBenchmark: A Standardized Benchmark for Peptide Machine Learning](https://huggingface.co/papers/2604.10531)." and "PepBenchmark unifies datasets, preprocessing, and evaluation protocols for peptide drug discovery."
* GitHub `ZGCI-AI4S-Pep/PepBenchmark` (fetched 2026-12-02): the root holds `.gitignore, .readthedoc.yaml, assests, docs, environment.yml, notebook, pyproject.toml, readme.md, src, tests`; there is no LICENSE file, the GitHub API returns `"license": null`, and `pyproject.toml` declares none.
* The paper, verbatim: "The data and code are publicly available at https://github.com/ZGCI-AI4S-Pep/PepBenchmark/". On the nc-hemolytic source: "Data Source : The dataset sourced from Hemolytik 2 ( Singh et al., 2025 ) , The determination of data labels refers to the hemolytic dataset." (Appendix B.7.4).
* The only licence line in the paper page is the licence of the paper text itself: "License: arXiv.org perpetual non-exclusive license" (http://arxiv.org/licenses/nonexclusive-distrib/1.0/). That covers the article, not the data.
* The upstream database, Hemolytik 2 (`webs.iiitd.edu.in/raghava/hemolytik2/`), shows no licence text on its home page; its terms were not found in the time available. Treat as unverified.

Citation requested by the authors (GitHub readme and dataset card, verbatim):

```
@inproceedings{zhang2026pepbenchmark,
  title={PepBenchmark: A Standardized Benchmark for Peptide Machine Learning},
  author={Zhang, Jiahui and Wang, Rouyi and Zhou, Kuangqi and Xiao, Tianshu and Zhu, Lingyan and Min, Yaosen and Wang, Yang},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026},
  url={https://openreview.net/forum?id=NskQgtSdll}
}
```

The arXiv version is arXiv:2604.10531 (v1, 2026-04-12), the same title and authors.

## 3. What the package itself contains

* Weights: fine-tuned copies of ESM-2 150M (MIT notice above applies).
* `verify.py`, `train_ncft.py`, `baselines_blend.py`, `assemble_results.py`: AI3 code. The owner has said the source and the weights may be published; no licence has been chosen yet for this code or for the weights (a permissive choice such as MIT or Apache-2.0 for the code would be compatible with ESM-2's MIT; the weights inherit ESM-2's notice requirement and the unresolved data question above).
* No PepBenchmark file is bundled. The released test scores carry the row index and the score only: no sequence, no label.


## Upstream: Hemolytik 2 (added 2026-12-03)

The PepBenchmark paper names Hemolytik 2 as the source of the nc-hemolytic task. Hemolytik 2's own statements conflict. Read on 2026-12-02 in the `raghavagps/Hemolytik2` repository, verbatim:

> "Note: The dataset is intended for non-commercial, academic, and research purposes only."

> "This database is made available under the MIT License. You are free to use, share, and adapt the data for any purpose, excluding commercial use, as long as you provide appropriate attribution."

The Zenodo record descriptions say "License: CC BY 4.0" while the record's licence field reads `gpl-3.0`, and the repository's `LICENSE.txt` is the GNU General Public License v3; the web server page states no licence. Because of the non-commercial statements, the weights in this package are released for research and benchmarking only (CC BY-NC 4.0, see `LICENSE-WEIGHTS.md`).

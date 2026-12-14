# Low-cost sentiment classifiers under label scarcity and distribution shift: code and results

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25169761.svg)](https://doi.org/10.5281/zenodo.25169761)

Code, per-run scores, result files, tables and figures for the article "How reliable are low-cost sentiment
classifiers under label scarcity and distribution shift? A controlled study on reviews and tweets" by Erik Jose
Vera Mercado and Johann Vera. The article is under peer review; its text is not part of this release.

## Contents

| Folder or file | What it holds |
|---|---|
| `code/` | Data preparation, models, experiment drivers, metrics, bootstrap, analyses, tables, figures and the statement checks |
| `results/` | Result files (CSV and JSON): metrics of every run, bootstrap intervals, tuning logs, selected hyperparameters, supplementary analyses |
| `predictions/` | `scores/<experiment>/<domain>__n<size>__s<seed>__g<features>__<level>.npz`: the score P(y = 1) of every model on every evaluation set of every run; `labels.npz`: the labels of every evaluation set and the positions of the stress subsets in the test sets; `doc_features.npz`: per-document token and word-piece counts and negation and contrast flags of the test documents (and word-piece counts of the training pools). Numbers only, no text |
| `figures/` | The four figures of the article (PNG) |
| `manuscript/` | The result macros (`results_macros.tex`) and the tables (`table_*.tex`) that `code/sa_report.py` writes; the LaTeX source of the article is not part of this release |
| `shared/` | `download_data.py` and the SHA-256 manifest of the input files |
| `check_numbers.py`, `check_numbers_A.py` | Check of every number in the article against the result macros (needs the LaTeX source of the article), and an independent recomputation from the saved scores |

## Data

The texts are not redistributed. `shared/download_data.py` downloads the files from the Hugging Face Hub at pinned
revisions and checks their SHA-256 sums:

* Yelp Review Polarity, `fancyzhx/yelp_polarity`, revision `bbf1c97`
* Amazon Review Polarity, `fancyzhx/amazon_polarity`, revision `9d9c45c`
* TweetEval, sentiment task, `cardiffnlp/tweet_eval`, revision `b3a375b`
* all-MiniLM-L6-v2, `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a24`

```
python shared/download_data.py <work_dir> hf minilm
export CS_WORKDIR=<work_dir>      # data, caches and scores live in <work_dir>/.cache/paperA
```

Every training pool, training sample, validation set, test set, stress subset and perturbed document is regenerated
from these files and the seeds in the code (`code/sa_data.py`, `code/sa_experiments.py`). The study domains are Yelp,
Amazon and the positive and negative tweets of TweetEval; Yelp-20 and Amazon-20 are the same reviews cut to their
first 20 tokens (short-text controls). For the tweets, the training tweets outside the pool of 20,000 form the
in-distribution test set (Tweets-ID), and the official test split is analysed as a shifted test set.

## Environment

`requirements.txt` pins the packages: NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, scikit-learn 1.9.1, PyTorch 2.15.0
(CPU), sentence-transformers 6.3.0, transformers 5.27.1, tokenizers 0.23.3, huggingface-hub 2.7.0, matplotlib 3.11.2,
threadpoolctl 3.7.0 and pyarrow 26.0.1, with Python 3.13. All results were computed on a cloud virtual machine with
two virtual CPUs (Intel Xeon, 2.3 GHz) and 8 GB of memory, without a GPU. Every process used one thread
(`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`; PyTorch: `SA_TORCH_THREADS`, default 1).
`code/sa_bootstrap.py` compiles the small C routine `code/auc_boot.c` for the bootstrap of the AUC with `gcc` on first
use; without a compiler it uses NumPy instead.

## Reproducing the results

From the package root, in this order; each script writes to `results/` (and the scores to
`$CS_WORKDIR/.cache/paperA/scores`).

1. `python code/prep_domains.py`: data card, token lists and the encoder inputs of every domain.
2. `DOMAIN=<domain> STAGES=tune,e1,e2,tt,controls python code/run_bow.py` for each of `yelp`, `amazon`, `tweets`,
   `yelp20` and `amazon20`: hyperparameter search, learning curves with the cross-domain and the test-only stress
   evaluations, the bigram ablation, the train-and-test stress runs and the controls (MLP budget in epochs, re-tuning
   at every size, class weights, small sizes, regularisation path, LR on counts). Runs whose score file exists are
   skipped, so a run can be resumed.
3. `DOMAIN=<domain> STAGE=encode python code/run_minilm.py` for each domain, then `STAGE=heads python code/run_minilm.py`:
   the frozen encoder (embeddings, then the logistic-regression heads of every run, the input ablation and the stress
   tests).
4. `python code/sa_analysis.py`: every metric of every run from the scores (`results/metrics.csv`,
   `results/summary.csv`).
5. `python code/sa_bootstrap.py`: bootstrap over test documents for every cell and comparison
   (`results/boot_cells.csv`, `results/boot_contrasts.csv`; 10,000 replicates, generator seed 20261212).
6. `python code/sa_extra.py`: deletion shares, truncation, errors by length and cue, reliability curves, cost and the
   shift diagnostics. It needs the token lists of the evaluation sets prepared from the texts in step 1, so it cannot run from the
   package alone; the per-document counts and cue flags that it derives are shipped in `predictions/doc_features.npz`,
   so that the error analysis by length and cue can be checked against the scores without the texts. The cue word lists and the handling of
   n't clitics whose apostrophe was written as an escape or a typographic character are in `NEG`, `CONTRAST` and
   `has_negation` of `code/sa_extra.py` and in Sect. 4.3 (E6) of the article. This version of the flags also recognises
   n't clitics written with an escaped or typographic apostrophe; the flags and Table 11 therefore differ from the
   earlier version of the package (share of Tweets-ID tweets with a negation cue: 20.3 % before, 22.4 % now).
7. `python code/sa_report.py`: the result macros (`manuscript/results_macros.tex`), the tables
   (`manuscript/table_*.tex`) and the check of the statements of the article that can be checked mechanically
   (`results/claims.csv`); it stops if the text uses a macro that does not exist.
8. `python code/sa_figures.py`: the figures. The published figures were drawn with a styling helper of the authoring
   environment; stand-alone, the script uses plain matplotlib settings with the same sizes, so fonts and spacing can
   differ slightly.
9. `python check_numbers.py . A`: every number in the article against the macros (this part needs the LaTeX source of the article, which is not part of this release), and an independent recomputation
   by `check_numbers_A.py`, which shares no code with `code/`. It recomputes from the saved scores the macro-F1,
   accuracy, AUC and predicted positive shares of the learning curves and cross-domain sets, the encoder-minus-LR
   differences, the document shift of the tweets, the losses of every stress test in both settings and the input
   ablation of the encoder.

A training check: `python code/repro_spot_check.py <scratch_dir>` (needs the data and `CS_WORKDIR`) repeats a sample of five
bag-of-words training runs of different domains, sizes and seeds from scratch in a scratch copy and compares their scores with the stored
ones (`results/repro_spot_check.csv`).

Steps 4, 5, 7 and 9 run from the package alone (without the data): the scripts read `predictions/` when it is present,
and step 7 uses the result files of step 6 as shipped.

## Result files

| File | Content |
|---|---|
| `metrics.csv`, `summary.csv` | Metrics of every run and evaluation set (macro-F1, accuracy, AUC, calibration errors, Brier score, predicted positive share; re-weighted, threshold-tuned, Platt-scaled and prior-corrected variants), and their means and standard deviations over training samples |
| `boot_cells.csv`, `boot_contrasts.csv` | Bootstrap estimates and 95 % intervals of every cell and comparison, with bootstrap p-values of the comparisons |
| `runs_<domain>.csv`, `runs_minilm.csv` | Log of every training run: sizes, selected configuration, training time, epochs and optimiser updates |
| `tuning_<domain>.csv`, `tuning_minilm.csv`, `selected_<domain>.json`, `selected_minilm.json`, `retune_<domain>.csv`, `retune_minilm.csv` | Hyperparameter search at the reference setting, the selected configurations and the re-tuning at every size |
| `data_card.csv` | Sizes, class proportions and lengths of every split |
| `deletion_<domain>.csv`, `deletion_encoder.csv`, `deletion_summary.csv` | Tokens, in-vocabulary tokens and documents that every perturbation deletes or empties |
| `truncation.csv`, `errors_by_wordpieces.csv` | Word pieces per document, what the input limits of the encoder cut off, and errors by length |
| `error_strata.csv`, `error_adjusted.csv` | Errors with and without negation and contrast cues, within length strata and adjusted for length and class |
| `reliability.csv` | Reliability curves before and after Platt scaling |
| `shift_diagnostics.csv`, `shift_tokens.csv` | Domain classifier, vocabulary and class proportions of the tweet test sets |
| `cost.csv`, `cost_total.json`, `encode_log.csv` | Processor time of features, encoding, fitting and prediction, and the total of the study |
| `claims.csv` | The statements of the article checked by `code/sa_claims.py`, with their outcome |
| `repro_spot_check.csv` | Five training runs repeated from scratch: largest difference of the scores and number of changed predictions, per model and evaluation set |
| `macros_all.json` | Every candidate macro with its printed text and value |

## Seeds

Data seed 2026 for the pools (`DATA_SEED` in `code/sa_data.py`). Seeds 0 to 4 for the training samples, the
initialisation of the MLP and the word-dropout patterns; seeds 0 to 2 for the train-and-test stress runs. Bootstrap:
generator seed 20261212.

## Licences

Code: MIT (`LICENSE`). Result files and scores: CC BY 4.0. The datasets and the encoder keep their own licences and are
not redistributed.

## How to cite

Please cite the version archived on Zenodo:

> Vera Mercado, E. J., & Vera, J. (2026). *How reliable are low-cost sentiment classifiers under label scarcity and distribution shift? Code and results* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25169761

```bibtex
@software{vera_mercado_2026_25169761,
  author    = {Vera Mercado, Erik Jose and Vera, Johann},
  title     = {{How reliable are low-cost sentiment classifiers under label scarcity and distribution shift? Code and results}},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.25169761},
  url       = {https://doi.org/10.5281/zenodo.25169761}
}
```

The DOI [10.5281/zenodo.25169760](https://doi.org/10.5281/zenodo.25169760) refers to all versions and always resolves to the latest one. `CITATION.cff` holds the same information for the "Cite this repository" button of GitHub.

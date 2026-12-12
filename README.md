# Is a Recommendation Gain Reliable?

ECE 225 project by Ray Zhang. A paired statistical comparison of LightGCN and a simplified graph-perturbation training variant on MovieLens latest-small.

The question is whether a small difference in ranking performance is consistent across training seeds. The experiment uses Bayesian Personalized Ranking (BPR), Bernoulli graph masks, and a confidence interval for the mean paired NDCG@20 difference.

## Results

Ten paired seeds were run with one fixed data split. These are measurements from the completed experiment, not example values.

| Metric | LightGCN mean | Perturbation variant mean |
|---|---:|---:|
| NDCG@20 | 0.142307 | 0.142165 |
| Recall@20 | 0.145082 | 0.145253 |
| Precision@20 | 0.081299 | 0.081275 |

For the primary NDCG endpoint, the mean difference (variant minus baseline) is **-0.000142**, with a 95% paired t interval of **[-0.000374, 0.000090]** and a two-sided p-value of **0.198217**. This experiment does not establish a nonzero mean difference. The interval describes training randomness under this dataset, split, and compute budget; it does not establish equivalence or adversarial robustness.

See [seed-level scores](results/main/seed_metrics.csv), [statistical summary](results/main/summary.json), and [configuration](results/main/config.json). Final mean perturbation probabilities stay near 0.5, so the intervention is close to random augmentation on average.

## Setup

Python 3.12 is recommended. The original measured run used Python 3.12.14 with CPU PyTorch; top-level package versions are in [requirements-verified.txt](requirements-verified.txt). Numerical results can vary on a different platform.

```bash
git clone https://github.com/ZhangRay30/ECE225-Recommender-Statistical-Study.git
cd ECE225-Recommender-Statistical-Study
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on macOS/Linux, then install:

```bash
python -m pip install -r requirements.txt
```

For the exact recorded top-level versions, use `requirements-verified.txt` instead. Model checkpoints are generated locally and excluded from version control.

## Run

Run the protocol checks and a short training check:

```bash
python code/test_protocol.py
python code/main.py --smoke --out results/smoke_local
```

Repeat the complete experiment (10 seeds, both methods):

```bash
python code/main.py --out results/reproduction
python code/analyze.py --results results/reproduction
```

An epoch means eight sampled batches, not a full pass through every rating. The default run uses 60 epochs, 32-dimensional embeddings, two propagation layers, CPU execution, and two threads. Validation NDCG chooses the checkpoint. The test labels are evaluated only after selection. Use `--resume` with identical parameters to continue an interrupted new run; use a new directory when changing parameters.

Analyze the committed results without training:

```bash
python code/analyze.py --results results/main
```

This regenerates `summary.json`, `subgroups.json`, `seed_metrics.csv`, and the figure in `results/main/figures/`. To generate the LaTeX result macros used in the report, add `--report-dir generated_report_assets`. This option checks that the data and protocol match the report. The historical configuration's machine-specific paths were replaced with repository-relative paths for publication; measured metrics were not edited.

## Data and protocol

The repository includes the original **2018-09-26 MovieLens latest-small ratings snapshot** and its [README and usage conditions](data/ml-latest-small/README.txt). This is not MovieLens-100K. There are 100,836 ratings, 610 users, and 9,724 distinct rated movies. The checksum of `ratings.csv` is:

```text
aa289ca83157595d0df6aea1be6a4ded676ddc4385472e8313a8ed9805352646
```

Ratings >= 4 are positives. Split seed 225 produces 34,492 training edges, 4,608 validation edges, and 9,480 test edges. Two users have fewer than three positives and no held-out data; the remaining 608 users contribute to the test average. No held-out edges are added to the training graph. Negative sampling excludes every known training positive and does not inspect held-out labels.

For each paired seed, both methods start from identical embeddings and consume identical training triples. The variant starts after ten warm-up epochs, selects Bernoulli masks from a fixed pool of user-item nonedges, and updates their logits with ARM. Every added edge is mirrored to preserve a bipartite graph. This is an AdvGraph-inspired restricted implementation, not a full reproduction of the original AdvGraph algorithm. Clean-graph test performance is the endpoint.

## Files

| Path | Purpose |
|---|---|
| `code/dataloader.py` | Fixed split and training-negative sampling |
| `code/model.py` | LightGCN propagation and BPR objective |
| `code/Procedure.py` | Paired training and full-catalog evaluation |
| `code/main.py` | Run configuration and result saving |
| `code/utils.py` | Paired t interval and supplemental sign-flip test |
| `code/analyze.py` | Tables, figures, and activity-group summaries |
| `code/test_protocol.py` | Six checks for data, graph, estimator, and ranking behavior |
| `results/main/` | Recorded metrics for all twenty training runs |

The independent experimental units are seeds. User-seed rows must not be pooled as independent trials. Activity-group intervals are exploratory and unadjusted. Only one split and one dataset are studied.

## Sources

- He et al. (2020), [LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation](https://arxiv.org/abs/2002.02126).
- Rendle et al. (2009), [BPR: Bayesian Personalized Ranking from Implicit Feedback](https://arxiv.org/abs/1205.2618).
- Yin and Zhou (2019), [ARM: Augment-REINFORCE-Merge Gradient for Stochastic Binary Networks](https://arxiv.org/abs/1807.11143).
- Chen et al. (2022), Adversarial Graph Perturbations for Recommendations at Scale, SIGIR, pp. 1854-1858.
- Harper and Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).

MovieLens data usage conditions and attribution are preserved in `data/ml-latest-small/README.txt`.

## Project report

Read the [project report](report/ECE225_Report.pdf) (four body pages plus references). LaTeX source is included in the same directory.

# TAU-FU: Growing Transformer Attention Rank by Fitting a Bilinear Update

Official code and reproduction scripts for **ICASSP 2027 Paper 12273**
(*"TAU-FU: Growing Transformer Attention Rank by Fitting a Bilinear Update"*).

TAU-FU is a one-shot initialization rule for growing the query/key dimension
$d_k$ of a Transformer attention head. Given the logit-space functional target
$T(X) = -\nabla_{L(X)}\mathcal{L}$, TAU-FU fits a bilinear matrix update
$\delta P$ through the token-feature Gram $H_0$ (or a hybrid $H_0 + \lambda H_F$
softmax-Fisher metric) via matrix-free conjugate gradients, then refactorizes
$P + \delta P$ (or appends factors) by truncated SVD.

## Setup

Requires Python 3.13+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

For Vision Transformer / PyTorch / GPU scripts:

```bash
uv sync --group vision --group dev
uv run pytest
```

## Reproducing Paper Figures, Tables & Rebuttal Results

```bash
# Figure 1 & Figure 2: Squared-logit recovery, rank-budget & calibration sweeps
uv run python -m tau_fu.experiments --seeds 0 1 2 3 4 \
  --output-dir results/run_005_recovery_full_stats
for stats in 64 128 256 512 1024; do
  uv run python -m tau_fu.experiments --seeds 0 1 2 3 4 \
    --stats-size "${stats}" --output-dir "results/run_006_stats_${stats}"
done
for rank in 2 4 6 8; do
  uv run python -m tau_fu.experiments --seeds 0 1 2 3 4 \
    --final-rank "${rank}" --output-dir "results/run_007_rank_${rank}"
done

# Figure 3 & Table 1: Row-softmax KL distillation and hybrid Fisher metric
uv run python scripts/run_softmax_suite.py
uv run python scripts/run_softmax_stats_suite.py

# Table 2: Width ladder & matrix-free CG scalability
uv run python scripts/run_cpu_identifiability_ladder.py
uv run python scripts/run_cg_scalability_suite.py \
  --embedding-dims 64 96 128 --seeds 0 1 2 3 4

# Rebuttal experiments: adaptive rank rule, Gesmundo-Maile & TINY baselines, GPU timing
uv run python scripts/run_rank_autogrowth_suite.py --seeds 0 1 2 3 4
uv run python scripts/run_rebuttal_baselines.py --suite cpu --seeds 0 1 2 3 4
# Quick CPU smoke baseline check:
# uv run python scripts/run_rebuttal_baselines.py --suite smoke --seeds 0
uv run python scripts/run_rebuttal_baselines.py --suite gpu-width --device cuda --seeds 0 1 2

# Summarize and plot
uv run python scripts/summarize_results.py
uv run python scripts/plot_paper_results.py
```

## Additional Companion Scripts (Beyond the 4-Page Paper)

The repository also includes companion diagnostic scripts that are outside the
4-page ICASSP 2027 submission and author response:

```bash
# Extended synthetic sweeps (post-growth fine-tuning, Fisher robustness, retrieval)
uv run python scripts/run_finetune_append_suite.py --seeds 0 1 2 3 4
uv run python scripts/run_softmax_robustness_suite.py
uv run python scripts/run_retrieval_suite.py --seeds 0 1 2 3 4

# Pretrained ViT-B/16 head-truncation & CIFAR-10 TinyViT bottleneck diagnostics
uv run python scripts/run_vit_checkpoint_truncation.py \
  --imagenet-root /path/to/imagenet --device cuda
uv run python scripts/run_vit_cifar_suite.py --seeds 0 1 2
```

## Post-Submission Reproduction Notes

Two minor alignment updates improve methodological consistency relative to the
numbers frozen in the submitted ICASSP 2027 PDF:

- **Table 1 (`softmax_kl`, scale 10 `Hybrid`):** public scripts report
  `0.0089` (vs. `0.0091` in the submitted PDF) because softmax Fisher weight
  $\lambda$ selection now uses a disjoint held-out validation split
  (`results/run_013_*`).
- **Fig. 2 (`stats=64`, `Gradient-C`):** public scripts report `0.226` (vs.
  `0.187` in the submitted PDF) because all append-only baselines are now tuned
  on the same `stats_indices` split (`results/run_006_stats_64`).

## License

Released under the [MIT License](LICENSE).

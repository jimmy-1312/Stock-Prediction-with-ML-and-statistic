"""Compare paired daily returns using a circular block bootstrap."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BootstrapResult:
    block_length: int
    p_value: float
    lower_bound: float
    ci_low: float
    ci_high: float


def block_bootstrap(differences, block_length, n_bootstrap=10_000, seed=42, confidence_level=0.95):
    """Test whether the mean paired difference is positive.

    The basic confidence intervals and the null-centred one-sided test reproduce
    the analysis used in the weekly report.
    """
    differences = np.asarray(differences, dtype=float)
    if differences.ndim != 1 or len(differences) < 2:
        raise ValueError("differences must contain at least two daily observations")
    if not np.isfinite(differences).all():
        raise ValueError("differences contain missing or non-finite values")
    if not isinstance(block_length, int) or not 1 <= block_length <= len(differences):
        raise ValueError("block_length must be an integer between 1 and the sample size")
    if not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")

    n = len(differences)
    observed_mean = differences.mean()
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_length))
    starts = rng.integers(0, n, size=(n_bootstrap, n_blocks))
    indices = (starts[:, :, None] + np.arange(block_length)) % n
    indices = indices.reshape(n_bootstrap, -1)[:, :n]
    means = differences[indices].mean(axis=1)
    p_value = (1 + np.count_nonzero(means - observed_mean >= observed_mean)) / (n_bootstrap + 1)
    alpha = 1 - confidence_level
    q_low, q_high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return BootstrapResult(
        block_length=block_length,
        p_value=float(p_value),
        lower_bound=float(2 * observed_mean - np.quantile(means, confidence_level)),
        ci_low=float(2 * observed_mean - q_high),
        ci_high=float(2 * observed_mean - q_low),
    )


def load_returns(path):
    """Read the two-column legacy CSV or a dated backtest returns CSV."""
    data = pd.read_csv(path)
    if {"model_return", "baseline_return"}.issubset(data.columns):
        data = data[["model_return", "baseline_return"]]
    elif data.shape[1] != 2:
        raise ValueError("Expected model_return and baseline_return columns, or a two-column legacy CSV")
    values = data.to_numpy(dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Return data must contain at least two finite paired observations")
    return values[:, 0], values[:, 1]


def generate_returns(strategy, cross_norm=False, model_seed=15):
    """Run the existing backtest and return dated paired daily returns."""
    if strategy not in (1, 2, 3):
        raise ValueError("strategy must be 1, 2, or 3")

    from main import experiment_parser, run_experiment

    experiment = experiment_parser().parse_args([])
    experiment.cross_norm = cross_norm
    experiment.seeds = [model_seed]
    strategies, baseline, valid_dates = run_experiment(experiment, save_results=False)[model_seed]
    model_values = np.asarray(strategies[f"Strategy {strategy}"], dtype=float)
    baseline_values = np.asarray(baseline, dtype=float)
    if (model_values.ndim != 1 or baseline_values.shape != model_values.shape
            or len(model_values) < 3 or not np.isfinite(model_values).all()
            or not np.isfinite(baseline_values).all()
            or np.any(model_values <= 0) or np.any(baseline_values <= 0)):
        raise ValueError("Backtest portfolio values must be paired, finite, and positive")

    benchmark = pd.read_csv("save/data/^GSPC.csv", index_col=0).loc[experiment.start:experiment.end]
    dates = benchmark.index.str[:10]
    if len(dates) != len(model_values) or list(dates[:-1]) != list(valid_dates):
        raise ValueError("Backtest portfolio values and benchmark dates do not align")
    return pd.DataFrame({
        "start_date": dates[:-1],
        "end_date": dates[1:],
        "model_return": np.diff(model_values) / model_values[:-1],
        "baseline_return": np.diff(baseline_values) / baseline_values[:-1],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, help="existing paired returns CSV (default: return_data.csv)")
    parser.add_argument("--strategy", type=int, choices=[1, 2, 3], help="generate returns for this backtest strategy")
    parser.add_argument("--cross-norm", action="store_true", help="enable cross-sectional normalization in the backtest")
    parser.add_argument("--model-seed", type=int, default=15, help="LightGBM and random-portfolio seed")
    parser.add_argument("--output", type=Path, help="destination text file for the test results")
    parser.add_argument("--confidence-level", type=float, default=95, help="confidence level in percent (default: 95)")
    parser.add_argument("--blocks", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42, help="bootstrap seed")
    args = parser.parse_args()

    if not 0 < args.confidence_level < 100:
        parser.error("--confidence-level must be between 0 and 100")
    confidence_level = args.confidence_level / 100
    alpha = 1 - confidence_level
    if args.strategy is not None and args.path is not None:
        parser.error("choose either an existing CSV or --strategy, not both")
    if args.strategy is None and (args.cross_norm or args.model_seed != 15):
        parser.error("--cross-norm and --model-seed require --strategy")
    if args.strategy is not None:
        source = f"strategy={args.strategy}_CN={'T' if args.cross_norm else 'F'}_seed={args.model_seed}"
    else:
        source = "input_csv"
    output = args.output or Path("result/quantitative") / (
        f"bootstrap_{source}_confidence={args.confidence_level:g}.txt"
    )
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a different --output path")

    if args.strategy is not None:
        returns = generate_returns(args.strategy, args.cross_norm, args.model_seed)
        model_returns = returns["model_return"].to_numpy()
        baseline_returns = returns["baseline_return"].to_numpy()
    else:
        model_returns, baseline_returns = load_returns(args.path or Path("return_data.csv"))
    differences = model_returns - baseline_returns
    observed_mean = differences.mean()
    source_description = source if args.strategy is not None else str(args.path or Path("return_data.csv"))
    lines = [
        f"Source: {source_description}",
        f"Bootstrap samples: {args.samples}; bootstrap seed: {args.seed}",
        f"Number of paired days: {len(differences)}",
        f"Model mean daily return:    {model_returns.mean():.6%}",
        f"Baseline mean daily return: {baseline_returns.mean():.6%}",
        f"Mean daily difference:      {observed_mean:.6%}",
        f"Linear annualized difference: {252 * observed_mean:.2%}",
        f"One-sided test: H0 mean difference <= 0; H1 mean difference > 0 (alpha = {alpha:g})",
    ]
    for block_length in args.blocks:
        result = block_bootstrap(differences, block_length, args.samples, args.seed, confidence_level)
        decision = "Reject H0" if result.p_value < alpha else "Fail to reject H0"
        lines.extend([
            f"\nBlock length: {result.block_length} trading days",
            f"One-sided bootstrap p-value: {result.p_value:.4f}",
            f"One-sided {args.confidence_level:g}% lower bound:   {result.lower_bound:.6%}",
            f"Two-sided {args.confidence_level:g}% CI: [{result.ci_low:.6%}, {result.ci_high:.6%}]",
            f"Decision at {100 - args.confidence_level:g}%: {decision}",
        ])
    report = "\n".join(lines)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        file.write(report + "\n")
    print(report)
    print(f"\nTest results saved to {output}")


if __name__ == "__main__":
    main()

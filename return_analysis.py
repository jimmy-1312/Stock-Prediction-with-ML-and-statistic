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


def block_bootstrap(differences, block_length, n_bootstrap=10_000, seed=42):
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

    n = len(differences)
    observed_mean = differences.mean()
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_length))
    starts = rng.integers(0, n, size=(n_bootstrap, n_blocks))
    indices = (starts[:, :, None] + np.arange(block_length)) % n
    indices = indices.reshape(n_bootstrap, -1)[:, :n]
    means = differences[indices].mean(axis=1)
    p_value = (1 + np.count_nonzero(means - observed_mean >= observed_mean)) / (n_bootstrap + 1)
    q_low, q_high = np.quantile(means, [0.025, 0.975])
    return BootstrapResult(
        block_length=block_length,
        p_value=float(p_value),
        lower_bound=float(2 * observed_mean - np.quantile(means, 0.95)),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=Path("return_data.csv"))
    parser.add_argument("--blocks", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model_returns, baseline_returns = load_returns(args.path)
    differences = model_returns - baseline_returns
    observed_mean = differences.mean()
    print(f"Number of paired days: {len(differences)}")
    print(f"Model mean daily return:    {model_returns.mean():.6%}")
    print(f"Baseline mean daily return: {baseline_returns.mean():.6%}")
    print(f"Mean daily difference:      {observed_mean:.6%}")
    print(f"Linear annualized difference: {252 * observed_mean:.2%}")
    for block_length in args.blocks:
        result = block_bootstrap(differences, block_length, args.samples, args.seed)
        print(f"\nBlock length: {result.block_length} trading days")
        print(f"One-sided bootstrap p-value: {result.p_value:.4f}")
        print(f"One-sided 95% lower bound:   {result.lower_bound:.6%}")
        print(f"Two-sided 95% CI: [{result.ci_low:.6%}, {result.ci_high:.6%}]")


if __name__ == "__main__":
    main()

"""Group stocks using PCA of returns and k-means clustering.

Run from any directory: python PCA/stocks_grouping.py
Outputs are written alongside this file. The analysis is descriptive and does
not implement a portfolio allocation strategy.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score


ROOT = Path(__file__).resolve().parent
N_COMPONENTS = 10
FINAL_K = 11
SEED = 42
K_VALUES = range(5, 16)

def load_data(stock_path, baseline_path):
    """Read paired, ordered returns; reject missing or misaligned observations."""
    with open(stock_path, newline="", encoding="utf-8-sig") as file:
        header = next(csv.reader(file))
    if len(set(header)) != len(header):
        raise ValueError("Stock CSV column names must be unique.")
    stocks = pd.read_csv(stock_path)
    baseline = pd.read_csv(baseline_path)
    if stocks.shape[1] < 17 or baseline.shape[1] != 2:
        raise ValueError("Expected a date and at least 16 stocks, and a date and one baseline return.")
    if stocks.columns[0] != "Date" or baseline.columns[0] != "Date":
        raise ValueError("Both input files must have Date as their first column.")
    if stocks.columns[1:].duplicated().any():
        raise ValueError("Stock tickers must be unique.")
    if not stocks["Date"].equals(baseline["Date"]):
        raise ValueError("Stock and baseline dates must match exactly and in order.")
    dates = pd.to_datetime(stocks["Date"], utc=True, errors="raise")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("Dates must be non-missing, unique and increasing.")
    stock_data = stocks.iloc[:, 1:].apply(pd.to_numeric, errors="raise")
    market = pd.to_numeric(baseline.iloc[:, 1], errors="raise")
    if len(stock_data) < 3 or not np.isfinite(stock_data.to_numpy()).all() or not np.isfinite(market).all():
        raise ValueError("Returns must contain at least three observations, all finite.")
    if (stock_data.std(ddof=1) <= 0).any() or market.std(ddof=1) <= 0:
        raise ValueError("Stock and benchmark return series must have nonzero variance.")
    return dates, stock_data, market


def principal_components(stocks):
    """Replicate R's scale(), cor(), eigen(), and weighted row normalization."""
    standardized = (stocks - stocks.mean()) / stocks.std(ddof=1)
    correlation = standardized.to_numpy().T @ standardized.to_numpy() / (len(stocks) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    if eigenvalues[N_COMPONENTS - 1] <= 0:
        raise ValueError("The first ten eigenvalues must be positive.")
    scores = standardized.to_numpy() @ eigenvectors[:, :N_COMPONENTS]
    weighted = eigenvectors[:, 1:N_COMPONENTS] * np.sqrt(eigenvalues[1:N_COMPONENTS])
    norms = np.linalg.norm(weighted, axis=1)
    if np.any(norms <= np.finfo(float).eps):
        raise ValueError("At least one stock has a zero PC2-PC10 loading norm.")
    return standardized, correlation, eigenvalues, eigenvectors, scores, weighted / norms[:, None]


def cluster_statistics(stocks, market, correlation, coordinates, labels, silhouettes):
    """Summarize groups using original correlations and normalized PCA loadings."""
    market_centered = market.to_numpy() - market.mean()
    beta = ((stocks.to_numpy() - stocks.mean().to_numpy()).T @ market_centered
            / (market_centered @ market_centered))
    overall = correlation[np.triu_indices(len(stocks.columns), 1)].mean()
    rows = []
    for label in sorted(np.unique(labels)):
        indices = np.flatnonzero(labels == label)
        sub = correlation[np.ix_(indices, indices)]
        mean_corr = float(sub[np.triu_indices(len(indices), 1)].mean()) if len(indices) > 1 else np.nan
        centroid = coordinates[indices].mean(axis=0)
        representative = indices[np.argsort(np.linalg.norm(coordinates[indices] - centroid, axis=1))[:5]]
        dominant = np.argsort(np.abs(centroid))[::-1][:2] + 2
        rows.append({
            "group": int(label), "size": len(indices),
            "mean_within_correlation": mean_corr,
            "mean_market_beta": float(beta[indices].mean()),
            "mean_silhouette": float(silhouettes[indices].mean()),
            "dominant_pcs": ", ".join(f"PC{x}" for x in dominant),
            "representative_tickers": ", ".join(stocks.columns[representative]),
        })
    return pd.DataFrame(rows), float(overall)


def save_graphs(eigenvalues, pc_market, diagnostics, summary, coordinates, labels):
    graph_dir = ROOT / "graph_result"
    graph_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(1, N_COMPONENTS + 1)
    ax.bar(x, 100 * eigenvalues[:N_COMPONENTS] / eigenvalues.sum(), color="steelblue")
    ax.set(xlabel="Principal component", ylabel="Variance explained (%)", title="Variance explained by the first 10 PCs", xticks=x)
    fig.tight_layout()
    fig.savefig(graph_dir / "pca_variance.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x, np.abs(pc_market), color=["firebrick"] + ["steelblue"] * 9)
    ax.set(xlabel="Principal component", ylabel="Absolute correlation", title="PC scores versus S&P 500", xticks=x, ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(graph_dir / "pc_market_correlation.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(diagnostics["k"], diagnostics["wss"], "o-")
    axes[0].set(xlabel="Number of clusters", ylabel="Within-cluster sum of squares", title="Elbow diagnostic")
    axes[1].plot(diagnostics["k"], diagnostics["silhouette"], "o-", color="darkblue")
    axes[1].axvline(FINAL_K, linestyle="--", color="firebrick", label="Selected k = 11")
    axes[1].set(xlabel="Number of clusters", ylabel="Mean silhouette", title="Silhouette diagnostic")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(graph_dir / "cluster_diagnostics.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(summary["group"].astype(str), summary["size"], color="steelblue")
    axes[0].set(xlabel="Group", ylabel="Number of stocks", title="Cluster sizes")
    scatter = axes[1].scatter(coordinates[:, 0], coordinates[:, 1], c=labels, cmap="tab20", s=14, alpha=0.8)
    axes[1].set(xlabel="Normalized weighted PC2 loading", ylabel="Normalized weighted PC3 loading",
                title="Two-dimensional view (clustering uses 9 PCs)")
    fig.colorbar(scatter, ax=axes[1], label="Group")
    fig.tight_layout()
    fig.savefig(graph_dir / "cluster_overview.png", dpi=160)
    plt.close(fig)


def main():
    _, stocks, market = load_data(ROOT / "input" / "stock_returns.csv", ROOT / "input" / "base_returns.csv")
    _, corr, eigenvalues, eigenvectors, scores, coordinates = principal_components(stocks)
    pc_market = np.array([np.corrcoef(scores[:, i], market)[0, 1] for i in range(N_COMPONENTS)])

    diagnostics = []
    for k in K_VALUES:
        fit = KMeans(n_clusters=k, n_init=50, max_iter=100, random_state=SEED).fit(coordinates)
        diagnostics.append({"k": k, "wss": fit.inertia_, "silhouette": silhouette_score(coordinates, fit.labels_)})
    diagnostics = pd.DataFrame(diagnostics)
    final = KMeans(n_clusters=FINAL_K, n_init=100, max_iter=200, random_state=SEED).fit(coordinates)
    labels = final.labels_ + 1
    silhouettes = silhouette_samples(coordinates, labels)
    summary, _ = cluster_statistics(stocks, market, corr, coordinates, labels, silhouettes)

    output_dir, text_dir = ROOT / "output", ROOT / "text_result"
    output_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    groups = {str(group): stocks.columns[labels == group].tolist() for group in range(1, FINAL_K + 1)}
    (output_dir / "stock_groups.json").write_text(json.dumps(groups, indent=2) + "\n", encoding="utf-8")
    pc_table = pd.DataFrame({
        "component": [f"PC{i}" for i in range(1, N_COMPONENTS + 1)],
        "eigenvalue": eigenvalues[:N_COMPONENTS],
        "variance_ratio": eigenvalues[:N_COMPONENTS] / eigenvalues.sum(),
        "cumulative_variance_ratio": np.cumsum(eigenvalues[:N_COMPONENTS]) / eigenvalues.sum(),
        "market_correlation": pc_market,
        "absolute_market_correlation": np.abs(pc_market),
    })
    pc_table.to_csv(text_dir / "principal_components.csv", index=False)
    loadings = pd.DataFrame(eigenvectors[:, :N_COMPONENTS], columns=[f"PC{i}" for i in range(1, 11)])
    loadings.insert(0, "ticker", stocks.columns)
    loadings.to_csv(text_dir / "eigenvectors.csv", index=False)
    diagnostics.to_csv(text_dir / "cluster_diagnostics.csv", index=False)
    summary.to_csv(text_dir / "group_summary.csv", index=False)
    stock_table = pd.DataFrame(coordinates, columns=[f"PC{i}" for i in range(2, 11)])
    stock_table.insert(0, "ticker", stocks.columns)
    stock_table.insert(1, "group", labels)
    stock_table["silhouette"] = silhouettes
    stock_table.to_csv(text_dir / "stock_coordinates.csv", index=False)
    save_graphs(eigenvalues, pc_market, diagnostics, summary, coordinates, labels)
    print(f"Grouped {len(stocks.columns)} stocks into {FINAL_K} groups from {len(stocks)} daily observations.")
    print(f"Saved groups to {output_dir}, diagnostics to {text_dir}, and figures to {ROOT / 'graph_result'}.")


if __name__ == "__main__":
    main()
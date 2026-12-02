"""Stock selection rules for the three portfolio strategies."""

import json
from collections import Counter

import numpy as np


def load_stock_groups(path, tickers):
    """Map each eligible ticker to exactly one PCA group."""
    with open(path, encoding="utf-8") as file:
        groups = json.load(file)
    if not isinstance(groups, dict) or len(groups) < 3:
        raise ValueError("The group file must contain at least three groups.")
    if len(set(tickers)) != len(tickers):
        raise ValueError("Eligible tickers must be unique.")

    ticker_to_group = {}
    for group, members in groups.items():
        if not isinstance(members, list) or not all(isinstance(ticker, str) for ticker in members):
            raise ValueError(f"Group {group} must contain a list of tickers.")
        for ticker in members:
            if ticker in ticker_to_group:
                raise ValueError(f"Ticker {ticker} appears in more than one group or appears twice.")
            ticker_to_group[ticker] = group

    missing = [ticker for ticker in tickers if ticker not in ticker_to_group]
    if missing:
        raise ValueError(f"Eligible tickers missing from the PCA groups: {', '.join(missing)}")
    return [ticker_to_group[ticker] for ticker in tickers]


def select_strategies(predictions, group_for_stock, k):
    """Select top-k, concentrated top-k, and up to five per group in the top half."""
    predictions = np.asarray(predictions)
    if predictions.ndim != 1 or len(predictions) != len(group_for_stock):
        raise ValueError("Predictions and stock groups must have matching lengths.")
    if not np.isfinite(predictions).all():
        raise ValueError("Predictions must be finite.")
    if not 1 <= k <= len(predictions):
        raise ValueError("k must be between 1 and the number of stocks.")
    if len(set(group_for_stock)) < 3:
        raise ValueError("At least three groups with eligible stocks are required.")

    ranking = np.argsort(predictions)
    top_k = ranking[-k:]
    # In a count tie, the group containing the highest-ranked stock comes first.
    ranked_top_groups = [group_for_stock[i] for i in top_k[::-1]]
    counts = Counter(ranked_top_groups)
    leading_groups = {group for group, _ in counts.most_common(3)}
    concentrated = np.array([i for i in top_k if group_for_stock[i] in leading_groups], dtype=int)

    per_group = Counter()
    diversified = []
    for i in ranking[::-1][:len(predictions) // 2]:
        group = group_for_stock[i]
        if per_group[group] < 5:
            diversified.append(i)
            per_group[group] += 1
    return {
        "Strategy 1": top_k,
        "Strategy 2": concentrated,
        "Strategy 3": np.asarray(diversified, dtype=int),
    }

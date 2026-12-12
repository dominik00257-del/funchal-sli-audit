#!/usr/bin/env python3
"""Composite index of ground-floor activation: two specifications.

A-priori specification: five components, closed shutters reverse-scored.
Selection-aware specification: components with a positive difference-in-
differences are retained, and that selection rule is re-executed inside every
permutation resample, so the null absorbs the gain from selection.

Note on sidedness: the selection-aware p-value is one-sided (the statistic is
bounded below by construction); all other permutation p-values are two-sided.

Usage:  python selection_aware_test.py
"""
import numpy as np, pandas as pd

ATTRIBUTES = ["drzwi_n", "drzwi_interw_n", "szyld", "markiza",
              "zielen", "meble", "roleta_zamk", "tynk"]
APRIORI = ["szyld", "markiza", "meble", "drzwi_interw_n", "roleta_zamk"]
SIGNS = {"roleta_zamk": -1}
B = 20000
SEED = 2026


def load(path="../data/delty_dwa_kodowania.csv"):
    d = pd.read_csv(path, index_col=0)
    consensus = {v: (d[f"{v}_ai"] + d[f"{v}_ja"]) / 2 for v in ATTRIBUTES}
    return d, consensus


def did(series, groups):
    return series[groups == "os"].mean() - series[groups == "kontrola"].mean()


def index(columns, consensus, signs=None):
    z = []
    for v in columns:
        c = consensus[v] * ((signs or {}).get(v, 1))
        z.append((c - c.mean()) / c.std() if c.std() > 0 else c * 0)
    return pd.concat(z, axis=1).mean(axis=1)


def main():
    d, consensus = load()
    g0 = d.grupa.values
    rng = np.random.default_rng(SEED)

    def with_selection(groups):
        kept = [v for v in ATTRIBUTES if did(consensus[v], groups) > 0]
        return did(index(kept, consensus), groups) if kept else 0.0

    obs = with_selection(g0)
    null = [with_selection(rng.permutation(g0)) for _ in range(B)]
    print(f"[selection replayed inside permutation] DiD={obs:+.2f}  "
          f"p={(np.array(null) >= obs - 1e-12).mean():.4f}  (one-sided)")

    s = index(APRIORI, consensus, SIGNS)
    obs2 = did(s, g0)
    null2 = [did(index(APRIORI, consensus, SIGNS), g)
             for g in (rng.permutation(g0) for _ in range(B))]
    print(f"[a-priori, five components]            DiD={obs2:+.2f}  "
          f"p={(np.abs(null2) >= abs(obs2) - 1e-12).mean():.4f}  (two-sided)")

    bs = [did(s.sample(len(s), replace=True, random_state=i),
              pd.Series(g0, index=s.index).sample(len(s), replace=True, random_state=i))
          for i in range(2000)]
    print("   bootstrap 95% CI:", np.round(np.nanpercentile(bs, [2.5, 97.5]), 2))


if __name__ == "__main__":
    main()

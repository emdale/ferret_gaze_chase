#!/usr/bin/env python3
"""
chase_analyses.py — basic descriptive analyses of chase epochs
==============================================================

Reads one or more *_chase_summary.csv files (from chase_epochs.py) and makes:

  1_mean_speed_hist.png        average ferret head speed per chase
  2_peak_speed_hist.png        peak ferret head speed per chase
  3_duration_hist.png          chase duration
  4_peak_speed_vs_distance.png peak speed vs (a) distance closed and (b) closest approach
  chase_descriptive_stats.csv  n, mean, median, SD, IQR of every plotted measure

Edit the CONFIG block and run `python chase_analyses.py`.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# ==========================================================================
# >>> CONFIG <<<
# One or more summary CSVs. Glob patterns are allowed, so one line can pick up
# every session, e.g. ".../analyzable_outputs/*/chase_analysis/*_chase_summary.csv"
SUMMARY_FILES = [
    "/path/to/analyzable_outputs/"
    "session_YYYY-MM-DD_ferret_ID_E00/full_recording/analyzable_output/"
    "chase_analysis/*_chase_summary.csv",
]
OUTPUT_DIR = None   # None -> <folder of first summary file>/analyses
# ==========================================================================

COLOR = "#257de0"        # single series
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 130, "savefig.bbox": "tight",
})


def load_summaries(patterns):
    files = sorted({f for p in patterns for f in glob.glob(p)})
    if not files:
        raise SystemExit(f"No summary files matched:\n  " + "\n  ".join(patterns))
    dfs = [pd.read_csv(f) for f in files if Path(f).stat().st_size > 2]
    df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    if df.empty:
        raise SystemExit("Summary files contain no chases.")
    df["dist_closed_cm"] = df["dist_start_cm"] - df["dist_min_cm"]
    print(f"Loaded {len(df)} chases from {len(files)} file(s), "
          f"{df['session'].nunique()} session(s)")
    return df, Path(files[0]).parent


def histogram(ax, x, xlabel, unit):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    bins = np.histogram_bin_edges(x, bins="fd") if len(x) > 3 else 5
    if np.size(bins) > 40:
        bins = 40
    ax.hist(x, bins=bins, color=COLOR, edgecolor="white", linewidth=1.5)
    med = np.median(x)
    ax.axvline(med, color=TEXT, lw=1.5, ls="--")
    ax.annotate(f"median {med:.2f} {unit}", xy=(med, 1), xycoords=("data", "axes fraction"),
                xytext=(4, -4), textcoords="offset points", va="top", fontsize=9, color=TEXT)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("number of chases")
    ax.set_title(f"n = {len(x)} chases", fontsize=9, color=TEXT_2, loc="left")


def scatter_with_fit(ax, x, y, xlabel, ylabel):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[ok], np.asarray(y)[ok]
    ax.scatter(x, y, s=36, color=COLOR, edgecolor="white", linewidth=1.2, alpha=0.9)
    if len(x) >= 4:
        rho, p = stats.spearmanr(x, y)
        fit = stats.linregress(x, y)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, fit.intercept + fit.slope * xs, color=TEXT_2, lw=1.5)
        ax.set_title(f"Spearman ρ = {rho:.2f}, p = {p:.3g}, n = {len(x)}", fontsize=9,
                     color=TEXT_2, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def make_plots(df, out: Path, title: str = ""):
    """The four basic plots + descriptive stats for whatever chases are in df."""
    out.mkdir(parents=True, exist_ok=True)
    if "dist_closed_cm" not in df:
        df = df.assign(dist_closed_cm=df["dist_start_cm"] - df["dist_min_cm"])
    plots = [
        ("ferret_speed_mean_cm_s", "average head speed during chase (cm/s)", "cm/s", "1_mean_speed_hist.png"),
        ("ferret_speed_peak_cm_s", "peak head speed during chase (cm/s)", "cm/s", "2_peak_speed_hist.png"),
        ("duration_s", "chase duration (s)", "s", "3_duration_hist.png"),
    ]
    for col, lab, unit, fname in plots:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        histogram(ax, df[col], lab, unit)
        if title:
            fig.suptitle(title, fontsize=8, color=TEXT_2, x=0.02, ha="left")
        fig.savefig(out / fname)
        plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    scatter_with_fit(axs[0], df.ferret_speed_peak_cm_s.to_numpy(), df.dist_closed_cm.to_numpy(),
                     "peak head speed (cm/s)", "distance closed during chase (cm)\n(start − closest)")
    scatter_with_fit(axs[1], df.ferret_speed_peak_cm_s.to_numpy(), df.dist_min_cm.to_numpy(),
                     "peak head speed (cm/s)", "closest approach to toy (cm)")
    fig.suptitle(f"How fast vs how close   {title}", fontsize=11, x=0.06, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "4_peak_speed_vs_distance.png")
    plt.close(fig)

    cols = ["ferret_speed_mean_cm_s", "ferret_speed_peak_cm_s", "duration_s",
            "dist_start_cm", "dist_min_cm", "dist_closed_cm"]
    desc = df[cols].agg(["count", "mean", "median", "std",
                         lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)]).T
    desc.columns = ["n", "mean", "median", "sd", "q25", "q75"]
    desc.to_csv(out / "chase_descriptive_stats.csv")
    return desc


def session_plots(session_folder):
    """Per-session plots -> <session>/chase_analysis/analyses/  (used by run_all_sessions.py)."""
    ca = Path(session_folder) / "chase_analysis"
    old = ca / "analyses"
    if old.exists():                       # start clean so no plot from an earlier run survives
        for f in old.iterdir():
            if f.is_file():
                f.unlink()
    files = list(ca.glob("*_chase_summary.csv"))
    if not files or files[0].stat().st_size <= 2:
        print("  no chases -> no chase plots")
        return None
    df = pd.read_csv(files[0])
    if df.empty:
        print("  no chases -> no chase plots")
        return None
    return make_plots(df, ca / "analyses", df.session.iat[0])


def main():
    df, first_dir = load_summaries(SUMMARY_FILES)
    out = Path(OUTPUT_DIR) if OUTPUT_DIR else first_dir / "analyses"
    desc = make_plots(df, out)
    print(desc.round(2).to_string())
    print(f"\nPlots written to {out}")


if __name__ == "__main__":
    main()

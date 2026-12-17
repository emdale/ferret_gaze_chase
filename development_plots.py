#!/usr/bin/env python3
"""
development_plots.py — how GAZE RELATIVE TO THE TOY changes across development
=============================================================================

Built on the logic of Michaiel, Abe & Niell (2020, eLife), Figures 2-5, which asks, step by step:

  Fig 5   Who aims at the prey, the head or the eyes?  Do saccades land gaze ON the prey, or just
          re-centre the eyes in the head?  Who tracks the prey's position, head or gaze, and how fast?
  Fig 4   Between saccades, is gaze held stable (saccade-and-fixate)?
  Fig 3   Is that stability produced by the eyes counter-rotating against head turns?
  Fig 2   During pursuit, do the two eyes align (vergence) and how does that relate to head pitch?

Here each of those measures is plotted against age (days after eye opening), so you can see
WHEN each part of the adult strategy appears.

Output (COMPARISON_DIR):
  1_aim_head_vs_gaze.png             Fig 5C-D: during chases, how far the toy is from head vs gaze direction
  2_saccades_and_the_toy.png         Fig 5B-D: angle to toy around each saccade, per ferret, coloured by age,
                                     + do saccades land gaze closer to the toy than the head points?
  3_tracking_the_toy.png             Fig 5E-F: does the head or gaze follow the toy's angular position, how
                                     strongly, and with what delay?
  4_gaze_stabilization.png           Figs 3-4: eye-head gain, gaze vs head stability in fixations,
                                     fixation duration, saccade rate
  5_binocular_alignment.png          Fig 2: vergence spread in vs out of chases, vergence-head pitch coupling
  README_how_to_read_these_figures.md
  tables/session_metrics.csv, all_gaze_shifts.csv, development_stats.csv
  supplementary/ferret_chase_behaviour_vs_age.png   (ferret-only measures; nothing the toy controls)
"""
from __future__ import annotations

import glob
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

# ==========================================================================
# >>> CONFIG (only used when running this file directly) <<<
SESSIONS_GLOB = "/path/to/analyzable_outputs/session_*"
COMPARISON_DIR = "/path/to/analyzable_outputs/_development_comparison"
AGE_COL = "E_age"
AGE_LABEL = "days after eye opening (E / EO in session name)"
# ==========================================================================

FERRET_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FERRET_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
AGE_RAMP = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0f4a96", "#0e3d7e"]  # light = young
HEAD_C, GAZE_C = "#666666", "#257de0"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 130,
    "savefig.bbox": "tight",
})
AGE_LABEL_RUNTIME = AGE_LABEL
EXCLUDED = []


# --------------------------------------------------------------------------
# collecting
# --------------------------------------------------------------------------
def parse_meta(folder: Path) -> dict:
    sess = next((p for p in folder.parts if p.startswith("session_")), folder.name)
    sess = re.sub(r"_analyzable_outputs?$", "", sess)
    meta = {"session": sess}
    for key, rx in (("date", r"session_(\d{4}-\d{2}-\d{2})"), ("ferret_id", r"ferret_(\w+?)_"),
                    ("P_age", r"_P(\d+)"), ("E_age", r"_EO?(\d+)")):
        m = re.search(rx, sess)
        meta[key] = (int(m.group(1)) if key.endswith("age") else m.group(1)) if m else None
    return meta


def _read(path_glob):
    hits = glob.glob(str(path_glob))
    if not hits or Path(hits[0]).stat().st_size <= 2:
        return pd.DataFrame()
    return pd.read_csv(hits[0])


def collect(session_folders):
    sess_rows, chases, shifts, sacc_curves, xcorr_curves = [], [], [], [], []
    for f in map(Path, session_folders):
        ca = f / "chase_analysis"
        if not ca.exists():
            print(f"  skip (no chase_analysis): {f}")
            continue
        meta = parse_meta(f)
        pj = glob.glob(str(ca / "*_chase_params.json"))
        if pj:
            res = json.load(open(pj[0])).get("resolved", {})
            if res.get("session_excluded"):
                why = res.get("toy_tracking", {}).get("toy_tracking_problems", "")
                print(f"  excluded (poor toy tracking): {meta['session']}  [{why}]")
                EXCLUDED.append(dict(**meta, reason=why))
                continue
        row = dict(meta)
        s = _read(ca / "*_chase_summary.csv")
        row["n_chases"] = len(s)
        pj = glob.glob(str(ca / "*_chase_params.json"))
        if pj:
            res = json.load(open(pj[0]))["resolved"]
            row["session_duration_min"] = res["n_frames"] / res["fps"] / 60
            row["chases_per_min"] = len(s) / row["session_duration_min"]
        if len(s):
            for c in ["duration_s", "ferret_speed_mean_cm_s", "ferret_speed_peak_cm_s", "look_to_move_latency_s"]:
                if c in s:
                    row[f"median_{c}"] = s[c].median()
            chases.append(s.assign(**{k: meta[k] for k in ("ferret_id", "E_age", "P_age")}))
        ga = ca / "gaze_analysis"
        gsum = _read(ga / "*_gaze_session_summary.csv")
        if len(gsum):
            row.update({k: v for k, v in gsum.iloc[0].items() if k != "session"})
        else:
            print(f"  ! no gaze summary for {meta['session']} (run chase_gaze_analysis.py)")
        g = _read(ga / "*_gaze_shifts.csv")
        if len(g):
            shifts.append(g.assign(**meta))
        for store, pat in ((sacc_curves, "*_saccade_triggered_angle_to_toy.csv"), (xcorr_curves, "*_tracking_xcorr.csv")):
            c = _read(ga / pat)
            if len(c):
                store.append(c.assign(**meta))
        sess_rows.append(row)
    cat = lambda L: pd.concat(L, ignore_index=True) if L else pd.DataFrame()
    return pd.DataFrame(sess_rows), cat(chases), cat(shifts), cat(sacc_curves), cat(xcorr_curves)


# --------------------------------------------------------------------------
# stats
# --------------------------------------------------------------------------
def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.unique(x[ok]).size < 2 or np.unique(y[ok]).size < 2:
        return np.nan, np.nan, int(ok.sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r, p = stats.spearmanr(x[ok], y[ok])
    return r, p, int(ok.sum())


def mixed_model(df, ycol, age_col):
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return np.nan, np.nan, "statsmodels not installed"
    d = df[[ycol, age_col, "ferret_id"]].dropna()
    if d.ferret_id.nunique() < 2 or d[age_col].nunique() < 3 or len(d) < 6:
        return np.nan, np.nan, "too few ferrets/ages"
    d = d.rename(columns={ycol: "y", age_col: "age"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = smf.mixedlm("y ~ age", d, groups=d["ferret_id"].astype(str)).fit(reml=True)
            return m.params["age"], m.pvalues["age"], f"n={len(d)} sessions, {d.ferret_id.nunique()} ferrets"
        except Exception as ex:
            return np.nan, np.nan, f"failed: {ex.__class__.__name__}"


# --------------------------------------------------------------------------
# plotting helpers
# --------------------------------------------------------------------------
def ferret_style(sessions):
    ferrets = sorted(sessions.ferret_id.dropna().astype(str).unique())
    return {f: (FERRET_COLORS[i % 8], FERRET_MARKERS[i % 8]) for i, f in enumerate(ferrets)}


def age_color(age, lo, hi):
    frac = 0.5 if hi == lo else (age - lo) / (hi - lo)
    return AGE_RAMP[int(round(frac * (len(AGE_RAMP) - 1)))]


STATS_ROWS = []


def dev_panel(ax, S, col, question, ylabel, style, age_col, ref=None, ref_label="", compare_col=None,
              compare_label="outside chases"):
    """One measure vs age: a line per ferret (session values). Optional dashed comparison series."""
    if col not in S or S[col].dropna().empty:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes, color=TEXT_2)
        ax.set_title(question, loc="left", fontsize=8.5)
        return
    for fid, g in S.groupby(S.ferret_id.astype(str)):
        c, mk = style.get(fid, (TEXT_2, "o"))
        g = g.sort_values(age_col)
        if compare_col and compare_col in g:
            ax.plot(g[age_col], g[compare_col], color=c, lw=1, ls="--", alpha=0.7)
            ax.scatter(g[age_col], g[compare_col], s=30, facecolor="white", edgecolor=c, marker=mk, lw=1.2, zorder=3)
        ax.plot(g[age_col], g[col], color=c, lw=1.8)
        ax.scatter(g[age_col], g[col], s=48, color=c, marker=mk, edgecolor="white", lw=1.2, zorder=4)
    if ref is not None:
        ax.axhline(ref, color=TEXT_2, ls=":", lw=1)
        if ref_label:
            ax.annotate(ref_label, (1, ref), xycoords=("axes fraction", "data"), ha="right", va="bottom",
                        fontsize=7, color=TEXT_2)
    r, p, k = spearman(S[age_col], S[col])
    slope, pm, note = mixed_model(S, col, age_col)
    STATS_ROWS.append(dict(figure_question=question, column=col, spearman_rho=r, spearman_p=p, n_sessions=k,
                           mixed_model_slope_per_day=slope, mixed_model_p=pm, mixed_model_note=note))
    stat = f"ρ = {r:+.2f}, p = {p:.2g}, n = {k} sessions" if np.isfinite(r) else f"n = {k} sessions"
    ax.set_title(f"{question}\n{stat}", loc="left", fontsize=8.5)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(AGE_LABEL_RUNTIME)
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")


def ferret_legend(fig, style, extra=None):
    h = [Line2D([], [], color=c, marker=m, lw=1.8, ms=7, label=f"ferret {f}") for f, (c, m) in style.items()]
    if extra:
        h += extra
    fig.legend(handles=h, loc="upper right", frameon=False, fontsize=8, ncol=min(len(h), 6))


def finish(fig, title, subtitle, path):
    fig.suptitle(title, x=0.01, y=1.0, ha="left", fontsize=11, color=TEXT, weight="bold")
    fig.text(0.01, 0.955, subtitle, ha="left", va="top", fontsize=8.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path)
    plt.close(fig)


def curves_by_ferret(axs_row, C, ycol, ylabel, style, age_col, lo, hi, xcol, ref0=False, sem_col=None):
    for ax, fid in zip(axs_row, style):
        d = C[C.ferret_id.astype(str) == fid]
        for (sess, age), g in sorted(d.groupby(["session", age_col]), key=lambda kv: kv[0][1]):
            col = age_color(age, lo, hi)
            ax.plot(g[xcol], g[ycol], color=col, lw=1.8, label=f"{age_col[0]}{age}")
            if sem_col and sem_col in g:
                ax.fill_between(g[xcol], g[ycol] - g[sem_col], g[ycol] + g[sem_col], color=col, alpha=0.15, lw=0)
        ax.axvline(0, color=TEXT, lw=0.8)
        if ref0:
            ax.axhline(0, color=TEXT_2, lw=0.8)
        ax.set_title(f"ferret {fid}", loc="left", fontsize=9, color=style[fid][0])
        ax.set_ylabel(ylabel)
        if len(d):
            ax.legend(fontsize=7, frameon=False, title="age (light→dark)", title_fontsize=7)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def fig1_aim(S, style, age_col, out):
    if {"median_abs_head_az_chase_deg", "median_abs_gaze_az_chase_deg"} <= set(S.columns):
        S = S.assign(gaze_minus_head_aim_gain_deg=S.median_abs_head_az_chase_deg - S.median_abs_gaze_az_chase_deg)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    dev_panel(axs[0], S, "median_abs_head_az_chase_deg", "How far is the toy from where the HEAD points?",
              "angle head→toy (deg)   lower = better aimed", style, age_col)
    dev_panel(axs[1], S, "median_abs_gaze_az_chase_deg", "How far is the toy from where GAZE points?",
              "angle gaze→toy (deg)   lower = better aimed", style, age_col)
    dev_panel(axs[2], S, "gaze_minus_head_aim_gain_deg", "Do the eyes add aim on top of the head?",
              "head error − gaze error (deg)\n> 0: gaze closer to toy than head", style, age_col, ref=0,
              ref_label="eyes add nothing (mouse result)")
    ferret_legend(fig, style)
    finish(fig, "1. Who aims at the toy: head or eyes?   (Michaiel Fig 5C-D)",
           "During chases, excluding saccades. In mice the head points at the prey and gaze is no closer "
           "(right panel ≈ 0). Above 0 means ferrets also aim with their eyes.", out / "1_aim_head_vs_gaze.png")


def fig2_saccades(S, SC, style, age_col, out):
    nf = max(1, len(style))
    fig = plt.figure(figsize=(max(15, 4 * nf), 11))
    gsp = fig.add_gridspec(3, max(nf, 3))
    lo, hi = np.nanmin(S[age_col]), np.nanmax(S[age_col])
    if len(SC):
        row_h = [fig.add_subplot(gsp[0, i]) for i in range(nf)]
        row_g = [fig.add_subplot(gsp[1, i], sharex=row_h[i]) for i in range(nf)]
        curves_by_ferret(row_h, SC, "head_abs_az_mean_deg", "|angle head→toy| (deg)", style, age_col, lo, hi,
                         "time_from_shift_onset_s", sem_col="head_abs_az_sem_deg")
        curves_by_ferret(row_g, SC, "gaze_abs_az_mean_deg", "|angle gaze→toy| (deg)", style, age_col, lo, hi,
                         "time_from_shift_onset_s", sem_col="gaze_abs_az_sem_deg")
        for ax in row_g:
            ax.set_xlabel("time from saccade onset (s)")
        row_h[0].annotate("HEAD", (0.02, 0.9), xycoords="axes fraction", fontsize=9, weight="bold", color=HEAD_C)
        row_g[0].annotate("GAZE", (0.02, 0.9), xycoords="axes fraction", fontsize=9, weight="bold", color=GAZE_C)
    S = S.copy()
    axs = [fig.add_subplot(gsp[2, i]) for i in range(3)]
    dev_panel(axs[0], S, "median_gaze_to_toy_after_shift_deg", "Where does gaze land after a saccade?",
              "|angle gaze→toy| after (deg)", style, age_col, compare_col="median_gaze_to_toy_before_shift_deg")
    dev_panel(axs[1], S, "saccade_targeting_index_deg", "Do saccades put gaze ON the toy (beyond the head)?",
              "head error − gaze error after saccade (deg)\n> 0 = saccade targets toy", style, age_col, ref=0,
              ref_label="re-centring only (mouse)")
    dev_panel(axs[2], S, "frac_chase_shifts_toward_toy", "Fraction of saccades that move gaze toward the toy",
              "fraction", style, age_col, ref=0.5, ref_label="chance")
    extra = [Line2D([], [], color=TEXT_2, ls="--", marker="o", mfc="white", label="before saccade (left panel)")]
    ferret_legend(fig, style, extra)
    finish(fig, "2. Are saccades aimed at the toy?   (Michaiel Fig 5B-D)",
           "Top two rows: average angle between the toy and head (row 1) or gaze (row 2), aligned to saccade onset "
           "(t = 0), one line per session, darker = older.\nMice: the head is on target before the saccade, gaze is "
           "off; after the saccade gaze and head match. A gaze curve that drops BELOW the head curve after t = 0 "
           "means saccades target the toy.", out / "2_saccades_and_the_toy.png")


def fig3_tracking(S, XC, style, age_col, out):
    nf = max(1, len(style))
    fig = plt.figure(figsize=(max(15, 4 * nf), 11))
    gsp = fig.add_gridspec(3, max(nf, 4))
    lo, hi = np.nanmin(S[age_col]), np.nanmax(S[age_col])
    if len(XC):
        row_h = [fig.add_subplot(gsp[0, i]) for i in range(nf)]
        row_g = [fig.add_subplot(gsp[1, i], sharex=row_h[i], sharey=row_h[i]) for i in range(nf)]
        curves_by_ferret(row_h, XC, "r_head", "correlation r", style, age_col, lo, hi, "lag_s", ref0=True)
        curves_by_ferret(row_g, XC, "r_gaze", "correlation r", style, age_col, lo, hi, "lag_s", ref0=True)
        for ax in row_g:
            ax.set_xlabel("lag (s)   (> 0: head/gaze moves AFTER the toy angle)")
        row_h[0].annotate("HEAD turns vs toy angle", (0.02, 0.9), xycoords="axes fraction", fontsize=9,
                          weight="bold", color=HEAD_C)
        row_g[0].annotate("GAZE moves vs toy angle", (0.02, 0.9), xycoords="axes fraction", fontsize=9,
                          weight="bold", color=GAZE_C)
    axs = [fig.add_subplot(gsp[2, i]) for i in range(4)]
    dev_panel(axs[0], S, "tracking_xcorr_head_peak_r", "How strongly does the HEAD follow the toy?",
              "peak correlation r", style, age_col)
    dev_panel(axs[1], S, "tracking_xcorr_gaze_peak_r", "How strongly does GAZE follow the toy?",
              "peak correlation r", style, age_col)
    dev_panel(axs[2], S, "tracking_xcorr_head_peak_lag_ms", "Delay of HEAD following",
              "lag of peak (ms)   lower = faster", style, age_col)
    dev_panel(axs[3], S, "tracking_xcorr_gaze_peak_lag_ms", "Delay of GAZE following",
              "lag of peak (ms)   lower = faster", style, age_col)
    ferret_legend(fig, style)
    finish(fig, "3. Does the head or gaze track the toy, and how fast?   (Michaiel Fig 5E-F)",
           "Correlation between where the toy is (angle from head or gaze) and how the head or gaze then moves, "
           "within chases. A peak at a positive lag = turning toward the toy after that delay.\nMice: strong peak for "
           "the head, weak for gaze (the head does the tracking). Watch for the peak growing and moving left (faster) "
           "with age.", out / "3_tracking_the_toy.png")


def fig4_stabilization(S, style, age_col, out):
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.4))
    dev_panel(axs[0, 0], S, "eye_head_gain_chase", "Do the eyes counter-rotate against head turns?",
              "eye–head gain   (−1 = full compensation)", style, age_col, ref=-1, ref_label="perfect",
              compare_col="eye_head_gain_nonchase")
    dev_panel(axs[0, 1], S, "median_gaze_rms_deg_chase", "How still is gaze within a fixation?",
              "gaze jitter in fixation (deg RMS)", style, age_col, compare_col="median_gaze_rms_deg_nonchase")
    dev_panel(axs[0, 2], S, "stabilization_ratio_chase", "How much stiller is gaze than the head?",
              "head jitter / gaze jitter   (mouse ≈ 2.5×)", style, age_col, ref=1, ref_label="no stabilization",
              compare_col="stabilization_ratio_nonchase")
    dev_panel(axs[1, 0], S, "median_fixation_s_chase", "How long does each fixation last?",
              "median fixation (s)", style, age_col, ref=0.22, ref_label="mouse ≈ 0.22 s",
              compare_col="median_fixation_s_nonchase")
    dev_panel(axs[1, 1], S, "gaze_shift_rate_hz_chase", "How often does gaze jump?",
              "saccades per second", style, age_col, compare_col="gaze_shift_rate_hz_nonchase")
    dev_panel(axs[1, 2], S, "frac_gaze_valid", "Data check: fraction of frames with usable gaze",
              "fraction", style, age_col)
    extra = [Line2D([], [], color=TEXT_2, lw=1.8, marker="o", label="during chases"),
             Line2D([], [], color=TEXT_2, lw=1, ls="--", marker="o", mfc="white", label="outside chases")]
    ferret_legend(fig, style, extra)
    finish(fig, "4. Is gaze stabilized between saccades (saccade-and-fixate)?   (Michaiel Figs 3-4)",
           "Solid = during chases, dashed/hollow = outside chases. Mature pattern: gain near −1, gaze much stiller "
           "than the head, fixations of a few hundred ms.", out / "4_gaze_stabilization.png")


def fig5_vergence(S, style, age_col, out):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    dev_panel(axs[0], S, "vergence_sd_deg_chase", "Do the two eyes align more during chases?",
              "spread of vergence (SD, deg)\nlower = eyes held more consistently", style, age_col,
              compare_col="vergence_sd_deg_nonchase")
    dev_panel(axs[1], S, "mean_vergence_deg_chase", "Do the eyes converge during chases?",
              "mean vergence (deg)   higher = more converged", style, age_col,
              compare_col="mean_vergence_deg_nonchase")
    dev_panel(axs[2], S, "vergence_vs_pitch_slope_chase", "Is vergence driven by head pitch?",
              "vergence change per deg of head pitch", style, age_col, ref=0,
              compare_col="vergence_vs_pitch_slope_nonchase")
    extra = [Line2D([], [], color=TEXT_2, lw=1.8, marker="o", label="during chases"),
             Line2D([], [], color=TEXT_2, lw=1, ls="--", marker="o", mfc="white", label="outside chases")]
    ferret_legend(fig, style, extra)
    finish(fig, "5. Binocular alignment during pursuit   (Michaiel Fig 2)",
           "Mice: vergence becomes tightly clustered during approach, because head pitch is stabilized, not because "
           "the eyes converge. Ferrets have more frontal eyes, so convergence during chases is possible.",
           out / "5_binocular_alignment.png")


def fig_supp_behaviour(S, style, age_col, out):
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))
    dev_panel(axs[0], S, "chases_per_min", "How often does the ferret chase?", "chases per minute", style, age_col)
    dev_panel(axs[1], S, "median_duration_s", "How long are chases?", "median duration (s)", style, age_col)
    dev_panel(axs[2], S, "median_ferret_speed_peak_cm_s", "How fast does the ferret run?",
              "median peak head speed (cm/s)", style, age_col)
    dev_panel(axs[3], S, "median_look_to_move_latency_s", "How quickly does facing the toy turn into a chase?",
              "median latency (s)", style, age_col)
    ferret_legend(fig, style)
    finish(fig, "Supplementary: ferret chase behaviour", "Ferret-only measures (nothing set by the experimenter's "
           "toy movement). Useful context: gaze measures are only as good as the number of chases behind them.",
           out / "supplementary" / "ferret_chase_behaviour_vs_age.png")


README = """# How to read the development figures

Every figure asks one question from Michaiel, Abe & Niell (2020), and plots the answer against age
(days after eye opening). **One coloured line = one ferret; each marker = one session.** The text above
each panel is the question; the line under it is the correlation with age across sessions
(ρ near +1 = goes up with age, near −1 = goes down; p < 0.05 = probably a real trend, but with few
animals treat it as a hint). Dotted horizontal lines mark reference values (the mouse result, chance, perfect).

## 1_aim_head_vs_gaze.png — who aims at the toy?
During chases, how far (in degrees) the toy is from where the head points (left) and from where gaze
points (middle). Lower = better aimed. The right panel is the difference: above 0 means gaze is closer to
the toy than the head, i.e. the eyes add aiming on top of the head. Mice sit at about 0.

## 2_saccades_and_the_toy.png — are saccades aimed at the toy?
Top two rows (one column per ferret): the average angle to the toy around each saccade during chases,
for the head (row 1) and gaze (row 2). t = 0 is the start of the saccade. Each line is a session; darker =
older. In mice, gaze is off-target before the saccade and lands where the head points after it; the
saccade only re-centres the eyes. If, after t = 0, the gaze curve ends up lower than the head curve,
saccades are putting gaze ON the toy.
Bottom row: where gaze lands after a saccade (solid) vs before (dashed); the targeting index
(above 0 = saccades target the toy); and the fraction of saccades that move gaze toward the toy (0.5 = chance).

## 3_tracking_the_toy.png — does the head or gaze follow the toy, and how fast?
Top rows: for each session, how well the toy's angle at one moment predicts the head's (row 1) or gaze's
(row 2) movement a bit later. The x-axis is that delay. A peak to the right of 0 means "the toy was off to
one side, and this long afterwards the head/gaze turned toward it". Bottom row: the height of that peak
(how strongly it follows) and its delay in ms (how fast) for head and gaze, against age. Expect peaks to
grow and delays to shorten as visuomotor control matures. Mice: strong for the head, weak for gaze.
Caution: the angle to the toy itself changes whenever the head turns, so part of this correlation is
built in (rhythmic head movements alone create a wave-shaped curve). Compare the curves ACROSS AGES
(same analysis, same arena) rather than reading the absolute peak height as "tracking".

## 4_gaze_stabilization.png — is gaze held still between saccades?
Solid lines = during chases, dashed hollow = outside chases.
- Eye–head gain: −1 means the eyes exactly cancel head turns; 0 means no compensation.
- Gaze jitter within fixations (lower = stiller) and head jitter ÷ gaze jitter (how many times stiller gaze is
  than the head; mice ≈ 2.5×).
- Fixation duration (mice ≈ 0.22 s) and how many saccades per second.
- Data check: fraction of frames with usable eye tracking. If this drops at some ages, be careful with
  every other gaze measure for those sessions.

## 5_binocular_alignment.png — do the eyes align during pursuit?
Vergence = right eye angle − left eye angle in the head. Left: how variable it is (lower = more consistent);
middle: its average (higher = more converged); right: how much it changes with head pitch. Mice: vergence
tightens during approach because the head is held level.

## supplementary/
Ferret-only chase behaviour (chase rate, duration, running speed, latency) for context.

## tables/
session_metrics.csv (one row per session, every number plotted), all_gaze_shifts.csv,
development_stats.csv (for each panel: Spearman across sessions, and a mixed model with a separate
baseline per ferret — use the mixed model once you have several ferrets).
"""


def run(session_folders, comparison_dir, age_col=None, age_label=None):
    global AGE_LABEL_RUNTIME
    age_col = age_col or AGE_COL
    AGE_LABEL_RUNTIME = age_label or AGE_LABEL
    STATS_ROWS.clear()
    EXCLUDED.clear()
    out = Path(comparison_dir)
    for d in ("tables", "supplementary"):
        (out / d).mkdir(parents=True, exist_ok=True)
    S, chases, shifts, SC, XC = collect(session_folders)
    if S.empty:
        print("No sessions with chase_analysis output found.")
        return
    S = S.sort_values(["ferret_id", age_col])
    S.to_csv(out / "tables" / "session_metrics.csv", index=False)
    pd.DataFrame(EXCLUDED, columns=["session", "date", "ferret_id", "P_age", "E_age", "reason"]).to_csv(
        out / "tables" / "excluded_sessions.csv", index=False)
    shifts.to_csv(out / "tables" / "all_gaze_shifts.csv", index=False)
    S = S.dropna(subset=[age_col])
    style = ferret_style(S)

    has_gaze = "frac_gaze_valid" in S.columns and S["frac_gaze_valid"].notna().any()
    if has_gaze:
        fig1_aim(S, style, age_col, out)
        fig2_saccades(S, SC, style, age_col, out)
        fig3_tracking(S, XC, style, age_col, out)
        fig4_stabilization(S, style, age_col, out)
        fig5_vergence(S, style, age_col, out)
    else:
        print("  ! No gaze results in any session -> gaze figures 1-5 skipped. "
              "Fix the gaze step, then rerun with only RUN_GAZE and RUN_DEVELOPMENT on.")
    fig_supp_behaviour(S, style, age_col, out)
    (out / "README_how_to_read_these_figures.md").write_text(README)

    st = pd.DataFrame(STATS_ROWS)
    st.to_csv(out / "tables" / "development_stats.csv", index=False)
    print(f"\nDevelopment comparison: {len(S)} sessions, {S.ferret_id.nunique()} ferrets "
          f"({len(EXCLUDED)} excluded for poor toy tracking) -> {out}")
    sig = st[st.spearman_p < 0.05]
    if len(sig):
        print("Measures changing with age (Spearman across sessions, p < 0.05, uncorrected):")
        for _, r in sig.iterrows():
            print(f"   {r.figure_question:<60} rho = {r.spearman_rho:+.2f}")
    return S, st


def resolve_data_folder(session_dir: Path):
    marker = "skull_and_spine_trajectories_resampled"
    if list(session_dir.glob(f"{marker}.*")):
        return session_dir
    hits = sorted((h for h in session_dir.rglob(f"{marker}.*") if "chase_analysis" not in h.parts),
                  key=lambda p: len(p.parts))
    return hits[0].parent if hits else None


if __name__ == "__main__":
    folders = [resolve_data_folder(Path(f)) for f in sorted(glob.glob(SESSIONS_GLOB)) if Path(f).is_dir()]
    folders = [f for f in folders if f is not None]
    print(f"Found {len(folders)} sessions")
    run(folders, COMPARISON_DIR)

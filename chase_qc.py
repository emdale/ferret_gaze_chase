#!/usr/bin/env python3
"""
chase_qc.py — quality control for chase_epochs.py output
=========================================================

Reads <analyzable_output>/chase_analysis/ (written by chase_epochs.py) and makes:

  qc/<session>_qc_overview.pdf      whole session, 60 s per page: distance to toy and the detection
                                    signals (pursuit mode: |travel direction - toy direction|, body
                                    speed, speed toward toy) + thresholds; looking epochs (blue),
                                    chases (red), rejected candidates (orange); bottom raster shows
                                    which criteria pass and where ferret/toy tracking is bad.
  qc/<session>_qc_chases.pdf        one page per accepted chase: top-down paths of ferret head,
                                    body and toy, and traces aligned to movement onset.
  qc/<session>_qc_rejected_candidates.pdf   same pages for every rejected candidate, with the reason.
  qc/<session>_qc_distributions.png histograms of each criterion (all frames vs chase
                                    frames) + sensitivity curves (n chases vs threshold).
  qc/<session>_qc_review_sheet.csv  every chase, rejected candidate (and near-miss in hoy2016 mode), with
                                    automatic flags, original (unix) timestamps for
                                    finding the frames in raw video, and empty columns
                                    for you to score by eye.

Usage: edit SESSION_PATH below and run `python chase_qc.py`,
       or `python chase_qc.py /path/to/analyzable_output`
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ==========================================================================
# >>> EDIT THIS <<<
SESSION_PATH = "/path/to/analyzable_outputs/session_YYYY-MM-DD_ferret_ID_E00/full_recording/analyzable_output"
OVERVIEW_WINDOW_S = 60        # seconds per page in the overview PDF
N_NEAR_MISS_MAX = 50          # cap on near-misses written to the review sheet
PREY_SPEED_JUMP_CM_S = 300    # toy speeds above this are flagged as likely tracking jumps
FERRET_SPEED_MAX_CM_S = 300   # ferret head speeds above this are flagged as implausible
# ==========================================================================

CHASE_COLOR = "#d6604d"
LOOK_COLOR = "#92c5de"
REJECT_COLOR = "#f4a582"


# --------------------------------------------------------------------------
def load(folder: Path):
    ca = folder / "chase_analysis"
    if not ca.exists():
        sys.exit(f"No chase_analysis folder in {folder}. Run chase_epochs.py first.")
    tr_files = list(ca.glob("*_session_traces.parquet")) or list(ca.glob("*_session_traces.csv"))
    if not tr_files:
        sys.exit("No *_session_traces file found. Re-run the updated chase_epochs.py "
                 "(it now saves full-session traces for QC).")
    stem = tr_files[0].name.replace("_session_traces.parquet", "").replace("_session_traces.csv", "")
    tr = pd.read_parquet(tr_files[0]) if tr_files[0].suffix == ".parquet" else pd.read_csv(tr_files[0])
    summ = pd.read_csv(ca / f"{stem}_chase_summary.csv") if (ca / f"{stem}_chase_summary.csv").stat().st_size > 2 else pd.DataFrame()
    looks = pd.read_csv(ca / f"{stem}_looking_epochs.csv") if (ca / f"{stem}_looking_epochs.csv").stat().st_size > 2 else pd.DataFrame()
    params = json.load(open(ca / f"{stem}_chase_params.json"))
    rj = ca / f"{stem}_rejected_chases.csv"
    rejected = pd.read_csv(rj) if rj.exists() and rj.stat().st_size > 2 else pd.DataFrame()
    orig_ts = None
    if (folder / "common_timestamps_original.npy").exists():
        orig_ts = np.load(folder / "common_timestamps_original.npy").ravel()
        if len(orig_ts) != len(tr):
            orig_ts = None
    out = ca / "qc"
    out.mkdir(exist_ok=True)
    return stem, tr, summ, looks, params, orig_ts, out, rejected


def runs(mask):
    m = np.r_[False, np.asarray(mask, bool), False]
    d = np.flatnonzero(np.diff(m.astype(int)))
    return list(zip(d[::2], d[1::2] - 1))


def clean_epochs(mask, merge_gap, min_len):
    merged = []
    for s, e in runs(mask):
        if merged and s - merged[-1][1] - 1 <= merge_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s, e) for s, e in merged if e - s + 1 >= min_len]


def shade(ax, tr, col, color, t0, t1):
    ids = tr[col].to_numpy()
    for s, e in runs(ids >= 0):
        a, b = tr.time_s.iat[s], tr.time_s.iat[e]
        if b >= t0 and a <= t1:
            ax.axvspan(a, b, color=color, alpha=0.3, lw=0)


# --------------------------------------------------------------------------
def mode_spec(P):
    """What to plot depends on which chase definition was used."""
    if P.get("detection_mode", "hoy2016") == "pursuit":
        return dict(
            name="pursuit",
            panels=[("dist_nose_prey_3d_cm", "distance (cm)", None, False),
                    ("travel_deviation_from_toy_deg", "|travel direction −\ndirection to toy| (deg)",
                     P["pursuit_deviation_thresh_deg"], True),
                    ("travel_speed_cm_s", "body speed\n(cm/s)", P["pursuit_speed_thresh_cm_s"], False),
                    ("toward_toy_speed_cm_s", "speed toward\ntoy (cm/s)", 0.0, False)],
            crits=[("crit_travel_speed", "moving"), ("crit_travel_deviation", "toward toy")],
            all_col="meets_pursuit_criteria")
    return dict(
        name="hoy2016",
        panels=[("dist_nose_prey_3d_cm", "distance (cm)", None, False),
                ("azimuth_deg", "|azimuth| (deg)", P["azimuth_thresh_deg"], True),
                ("head_speed_medfilt_cm_s", "head speed\n(medfilt, cm/s)", P["speed_thresh_cm_s"], False),
                ("closing_speed_cm_s", "closing speed\n(cm/s)", P["closing_speed_thresh_cm_s"], False)],
        crits=[("crit_speed", "speed"), ("crit_azimuth", "azimuth"), ("crit_closing", "closing")],
        all_col="meets_approach_criteria")


def overview_pdf(stem, tr, summ, P, out):
    t = tr.time_s.to_numpy()
    path = out / f"{stem}_qc_overview.pdf"
    with PdfPages(path) as pdf:
        for t0 in np.arange(0, t[-1], OVERVIEW_WINDOW_S):
            t1 = t0 + OVERVIEW_WINDOW_S
            w = (t >= t0) & (t < t1)
            fig, axs = plt.subplots(5, 1, figsize=(14, 10), sharex=True)
            M = mode_spec(P)
            for ax, (col, lab, thr, absval) in zip(axs, M["panels"]):
                y = tr[col].to_numpy()
                y = np.abs(y) if absval else y
                ax.plot(t[w], y[w], lw=0.7, color="k")
                if thr is not None:
                    ax.axhline(thr, color=CHASE_COLOR, ls="--", lw=0.8)
                shade(ax, tr[w], "look_epoch_id", LOOK_COLOR, t0, t1)
                shade(ax, tr[w], "chase_id", CHASE_COLOR, t0, t1)
                if "in_rejected_chase" in tr:
                    rid = np.where(tr.in_rejected_chase.to_numpy()[w], 0, -1)
                    shade(ax, tr[w].assign(_rej=rid), "_rej", REJECT_COLOR, t0, t1)
                ax.set_ylabel(lab, fontsize=8)
            axs[1].set_ylim(0, 180)
            cs = tr[M["panels"][3][0]].to_numpy()[w]
            if np.isfinite(cs).any():
                lim = np.nanpercentile(np.abs(cs), 99.5) * 1.1
                axs[3].set_ylim(-lim, lim)
            # criteria raster
            ax = axs[4]
            rows_r = M["crits"] + [(M["all_col"], "ALL"), ("raw_ferret_missing", "ferret bad/NaN"),
                                   ("raw_prey_missing", "toy bad/NaN")]
            for k, (col, lab) in enumerate(rows_r):
                m = tr[col].to_numpy()[w].astype(bool)
                ax.fill_between(t[w], k, k + 0.8, where=m, step="mid",
                                color="0.3" if "NaN" not in lab else "#b2182b", lw=0)
            ax.set_yticks(np.arange(len(rows_r)) + 0.4)
            ax.set_yticklabels([lab for _, lab in rows_r], fontsize=7)
            ax.set_xlabel("time (s)")
            # chase labels
            for _, r in summ.iterrows() if len(summ) else []:
                if t0 <= r.movement_onset_time_s < t1:
                    axs[0].annotate(f"C{int(r.chase_id)}", (r.movement_onset_time_s, axs[0].get_ylim()[1]),
                                    fontsize=8, color=CHASE_COLOR, va="top")
            axs[0].set_title(f"{stem}   {t0:.0f}-{t1:.0f} s   (blue = looking, red = chase, orange = rejected candidate)   [{M['name']}]", fontsize=10)
            ax.set_xlim(t0, t1)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    return path


def chases_pdf(stem, tr, summ, P, out):
    return epochs_pdf(stem, tr, summ, P, out, kind="chase")


def rejected_pdf(stem, tr, rejected, P, out):
    return epochs_pdf(stem, tr, rejected, P, out, kind="rejected")


def epochs_pdf(stem, tr, summ, P, out, kind="chase"):
    """One page per epoch. kind='chase' (accepted) or 'rejected' (candidates that failed a rule)."""
    path = out / (f"{stem}_qc_chases.pdf" if kind == "chase" else f"{stem}_qc_rejected_candidates.pdf")
    if summ is None or summ.empty:
        if path.exists():
            path.unlink()   # remove a stale PDF from an earlier run
        return None
    t = tr.time_s.to_numpy()
    fi = {f: i for i, f in enumerate(tr.frame.to_numpy())}
    with PdfPages(path) as pdf:
        for _idx, r in summ.reset_index(drop=True).iterrows():
            i_on, i_end = fi[r.movement_onset_frame], fi[r.end_frame]
            i_crit = fi[r.criteria_onset_frame]
            lof = r.get("look_onset_frame", np.nan)
            i_look = fi.get(lof, None) if pd.notna(lof) else None
            pre = int(round(2.0 / np.median(np.diff(t))))
            a, b = max(0, i_on - pre), min(len(tr) - 1, i_end + pre // 2)
            seg = tr.iloc[a:b + 1]
            fig = plt.figure(figsize=(14, 8))
            gs = fig.add_gridspec(4, 2, width_ratios=[1, 1.4])
            ax = fig.add_subplot(gs[:, 0])
            ax.plot(seg.head_h1_cm, seg.head_h2_cm, color="0.7", lw=1, label="ferret head (padding)")
            ch = tr.iloc[i_on:i_end + 1]
            sc = ax.scatter(ch.head_h1_cm, ch.head_h2_cm, c=ch.time_s - t[i_on], cmap="viridis", s=6,
                            label="ferret head (chase)")
            if "body_h1_cm" in seg:
                ax.plot(seg.body_h1_cm, seg.body_h2_cm, color="0.35", lw=1, ls="--", label="ferret body (detection uses this)")
            ax.plot(seg.prey_h1_cm, seg.prey_h2_cm, color=CHASE_COLOR, lw=1, label="toy")
            ax.scatter(ch.prey_h1_cm, ch.prey_h2_cm, c=ch.time_s - t[i_on], cmap="viridis", s=6, marker="x")
            step = max(1, len(ch) // 8)
            for _, q in ch.iloc[::step].iterrows():
                ax.annotate("", (q.nose_h1_cm, q.nose_h2_cm), (q.head_h1_cm, q.head_h2_cm),
                            arrowprops=dict(arrowstyle="->", color="k", lw=1))
            ax.plot(*tr.iloc[i_on][["head_h1_cm", "head_h2_cm"]], "go", ms=8, label="movement onset")
            ax.plot(*tr.iloc[i_end][["head_h1_cm", "head_h2_cm"]], "rs", ms=8, label="end")
            ax.set_aspect("equal", "datalim")
            ax.legend(fontsize=7, loc="best")
            ax.set_title("top-down (arrows = head direction)", fontsize=9)
            plt.colorbar(sc, ax=ax, label="time from onset (s)", shrink=0.6)

            ts = seg.time_s - t[i_on]
            if P.get("detection_mode", "hoy2016") == "pursuit":
                rows_c = [("dist_nose_prey_3d_cm", "distance (cm)", P.get("capture_dist_cm")),
                          ("travel_deviation_from_toy_deg", "travel direction −\ndirection to toy (deg)",
                           P["pursuit_deviation_thresh_deg"]),
                          ("travel_speed_cm_s", "ferret body / toy\nspeed (cm/s)", P["pursuit_speed_thresh_cm_s"]),
                          ("toward_toy_speed_cm_s", "speed toward\ntoy (cm/s)", None)]
            else:
                rows_c = [("dist_nose_prey_3d_cm", "distance (cm)", P.get("capture_dist_cm")),
                          ("azimuth_deg", "azimuth (deg)", P["azimuth_thresh_deg"]),
                          ("head_speed_horiz_cm_s", "ferret / toy\nspeed (cm/s)", None),
                          ("closing_speed_cm_s", "closing\nspeed (cm/s)", P["closing_speed_thresh_cm_s"])]
            for k, (col, lab, thr) in enumerate(rows_c):
                ax = fig.add_subplot(gs[k, 1])
                ax.plot(ts, seg[col], color="k", lw=1)
                if col in ("head_speed_horiz_cm_s", "travel_speed_cm_s"):
                    if col == "head_speed_horiz_cm_s":
                        ax.plot(ts, seg.head_speed_medfilt_cm_s, color="0.5", lw=1, ls=":")
                    ax.plot(ts, seg.prey_speed_horiz_cm_s, color=CHASE_COLOR, lw=1)
                if col == "toward_toy_speed_cm_s":
                    ax.axhline(0, color=TEXT_2 if "TEXT_2" in globals() else "0.4", lw=0.8)
                if thr:
                    ax.axhline(thr, color=CHASE_COLOR, ls="--", lw=0.8)
                    if col in ("azimuth_deg", "travel_deviation_from_toy_deg"):
                        ax.axhline(-thr, color=CHASE_COLOR, ls="--", lw=0.8)
                ax.axvspan(0, t[i_end] - t[i_on], color=CHASE_COLOR, alpha=0.15)
                ax.axvline(0, color="g", lw=1.2)
                ax.axvline(t[i_crit] - t[i_on], color="g", ls=":", lw=1)
                if i_look is not None and a <= i_look:
                    ax.axvline(t[i_look] - t[i_on], color="b", ls="--", lw=1)
                ax.set_ylabel(lab, fontsize=8)
                if k < 3:
                    ax.set_xticklabels([])
            ax.set_xlabel("time from movement onset (s)   [green = onset, dotted = criteria onset, "
                          "blue dashed = look onset]", fontsize=8)
            if kind == "chase":
                fig.suptitle(f"{stem}  chase {int(r.chase_id)}   frames {int(r.movement_onset_frame)}-"
                             f"{int(r.end_frame)}   ({r.duration_s:.2f} s, ended by {r.ended_by})   "
                             f"flags: {r.get('qc_flags', '')}", fontsize=10)
            else:
                fig.suptitle(f"{stem}  REJECTED candidate {_idx}   frames {int(r.movement_onset_frame)}-"
                             f"{int(r.end_frame)}   ({r.duration_s:.2f} s)\nwhy: {r.get('reject_reason', '')}",
                             fontsize=10, color="#b2182b")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    return path


def sensitivity(tr, P, fps):
    nf = lambda s: max(1, int(round((s or 0) * fps)))
    if P.get("detection_mode", "hoy2016") == "pursuit":
        dev = np.abs(tr.travel_deviation_from_toy_deg.to_numpy())
        spd = tr.travel_speed_cm_s.to_numpy()
        ok = np.isfinite(dev) & np.isfinite(spd)
        merge = nf(P["pursuit_merge_gap_s"])

        def count(devt, spt, dur):
            return len(clean_epochs(ok & (dev < devt) & (spd > spt), merge, nf(dur)))
        res = {
            "max |travel − toy direction| (deg)": (np.r_[15, 20, 30, 45, 60, 75, 90],
                                                    lambda x: count(x, P["pursuit_speed_thresh_cm_s"], P["pursuit_min_dur_s"]),
                                                    P["pursuit_deviation_thresh_deg"]),
            "min body speed (cm/s)": (np.r_[2, 5, 10, 15, 20, 30, 40],
                                      lambda x: count(P["pursuit_deviation_thresh_deg"], x, P["pursuit_min_dur_s"]),
                                      P["pursuit_speed_thresh_cm_s"]),
            "min duration (s)": (np.r_[0.5, 1, 1.5, 2, 2.5, 3, 4],
                                 lambda x: count(P["pursuit_deviation_thresh_deg"], P["pursuit_speed_thresh_cm_s"], x),
                                 P["pursuit_min_dur_s"]),
        }
        return {k: (xs, np.array([f(x) for x in xs]), cur) for k, (xs, f, cur) in res.items()}
    merge, mn = nf(P["approach_merge_gap_s"]) if P["approach_merge_gap_s"] else 0, nf(P["approach_min_dur_s"])
    az = np.abs(tr.azimuth_deg.to_numpy())
    sp = tr.head_speed_medfilt_cm_s.to_numpy()
    cl = tr.closing_speed_cm_s.to_numpy()
    ok = np.isfinite(az) & np.isfinite(sp) & np.isfinite(cl)

    def count(azt, spt, clt):
        return len(clean_epochs(ok & (az < azt) & (sp > spt) & (cl > clt), merge, mn))
    res = {
        "closing speed thresh (cm/s)": (np.r_[1, 2, 5, 10, 15, 20, 30, 40, 60],
                                        lambda x: count(P["azimuth_thresh_deg"], P["speed_thresh_cm_s"], x),
                                        P["closing_speed_thresh_cm_s"]),
        "azimuth thresh (deg)": (np.r_[10, 15, 20, 30, 45, 60, 75, 90],
                                 lambda x: count(x, P["speed_thresh_cm_s"], P["closing_speed_thresh_cm_s"]),
                                 P["azimuth_thresh_deg"]),
        "head speed thresh (cm/s)": (np.r_[0.5, 1, 2, 5, 10, 20, 30],
                                     lambda x: count(P["azimuth_thresh_deg"], x, P["closing_speed_thresh_cm_s"]),
                                     P["speed_thresh_cm_s"]),
    }
    return {k: (xs, np.array([f(x) for x in xs]), cur) for k, (xs, f, cur) in res.items()}


def distributions_png(stem, tr, P, fps, out):
    in_chase = tr.chase_id.to_numpy() >= 0
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (col, lab, thr, absval) in zip(axs[0], mode_spec(P)["panels"][1:]):
        lab = lab.replace("\n", " ")
        y = tr[col].to_numpy()
        y = np.abs(y) if absval else y
        fin = np.isfinite(y)
        lo, hi = np.nanpercentile(y[fin], [0.5, 99.5]) if fin.any() else (0, 1)
        bins = np.linspace(lo, hi, 80)
        ax.hist(y[fin & ~in_chase], bins, density=True, alpha=0.5, color="0.4", label="outside chases")
        if (fin & in_chase).any():
            ax.hist(y[fin & in_chase], bins, density=True, alpha=0.6, color=CHASE_COLOR, label="in chases")
        ax.axvline(thr, color="k", ls="--", label="threshold")
        ax.set_xlabel(lab)
        ax.set_yscale("log")
        ax.legend(fontsize=7)
    for ax, (k, (xs, ns, cur)) in zip(axs[1], sensitivity(tr, P, fps).items()):
        ax.plot(xs, ns, "o-", color="k")
        ax.axvline(cur, color=CHASE_COLOR, ls="--", label="current")
        ax.set_xlabel(k)
        ax.set_ylabel("n candidate epochs" if P.get("detection_mode") == "pursuit" else "n chases detected")
        ax.legend(fontsize=7)
        ax.set_title("flat region around current value = robust choice"
                     + ("\n(per-frame rules + duration only; epoch checks not applied)"
                        if P.get("detection_mode") == "pursuit" else ""), fontsize=8)
    fig.suptitle(stem, fontsize=10)
    fig.tight_layout()
    path = out / f"{stem}_qc_distributions.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def flag_chases(tr, summ, P, fps):
    if summ.empty:
        return summ
    fi = {f: i for i, f in enumerate(tr.frame.to_numpy())}
    lookback = int(round(P["onset_lookback_s"] * fps))
    flags_all = []
    for _, r in summ.iterrows():
        i0, i1 = fi[r.movement_onset_frame], fi[r.end_frame]
        seg = tr.iloc[i0:i1 + 1]
        f = []
        miss = (seg.raw_ferret_missing | seg.raw_prey_missing).mean()
        if miss > 0.1:
            f.append(f"tracking_gaps_{miss:.0%}")
        if (seg.prey_speed_horiz_cm_s > PREY_SPEED_JUMP_CM_S).any():
            f.append("toy_jump")
        if (seg.head_speed_horiz_cm_s > FERRET_SPEED_MAX_CM_S).any():
            f.append("ferret_speed_implausible")
        if fi[r.criteria_onset_frame] - i0 >= lookback:
            f.append("onset_hit_lookback_limit")
        if r.duration_s < 0.5:
            f.append("short")
        if r.frac_frames_meeting_criteria < 0.7:
            f.append("criteria_patchy")
        cap = P.get("capture_dist_cm") or 0
        if cap and r.dist_start_cm < 2 * cap:
            f.append("starts_already_close")
        if r.dist_start_cm - r.dist_min_cm < 5:
            f.append("little_distance_closed")
        flags_all.append(";".join(f))
    summ = summ.copy()
    summ["qc_flags"] = flags_all
    return summ


def near_misses(tr, P, fps):
    """Periods where 2 of 3 criteria held for >= min duration but no chase was called.
    (Pursuit mode: every rejected candidate is already listed with its reason, so none here.)"""
    if P.get("detection_mode", "hoy2016") == "pursuit":
        return pd.DataFrame(columns=["start_idx", "end_idx", "failed_criterion", "dist_change_cm"])
    mn = max(1, int(round(P["approach_min_dur_s"] * fps)))
    c = tr[["crit_speed", "crit_azimuth", "crit_closing"]].to_numpy().astype(bool)
    two = (c.sum(1) >= 2) & (tr.chase_id.to_numpy() < 0)
    if "in_rejected_chase" in tr:
        two &= ~tr.in_rejected_chase.to_numpy().astype(bool)
    rows = []
    for s, e in clean_epochs(two, int(round(0.1 * fps)), mn):
        seg = c[s:e + 1]
        failed = [name for name, frac in zip(["speed", "azimuth", "closing"], seg.mean(0)) if frac < 0.5]
        d = tr.dist_nose_prey_3d_cm.to_numpy()
        rows.append(dict(start_idx=s, end_idx=e, failed_criterion="+".join(failed) or "intermittent",
                         dist_change_cm=d[e] - d[s]))
    nm = pd.DataFrame(rows)
    if len(nm):  # only periods where the ferret actually got >= 5 cm closer; most suspicious first
        nm = nm[nm.dist_change_cm <= -5].sort_values("dist_change_cm").head(N_NEAR_MISS_MAX)
    return nm


def review_sheet(stem, tr, summ, nm, rejected, orig_ts, out):
    t = tr.time_s.to_numpy()
    fr = tr.frame.to_numpy()
    fi = {f: i for i, f in enumerate(fr)}
    ut = (lambda i: orig_ts[i]) if orig_ts is not None else (lambda i: np.nan)
    rows = []
    for _, r in summ.iterrows():
        i0, i1 = fi[r.movement_onset_frame], fi[r.end_frame]
        rows.append(dict(kind="chase", id=int(r.chase_id), start_frame=fr[i0], end_frame=fr[i1],
                         criteria_onset_frame=r.criteria_onset_frame,
                         start_time_s=t[i0], end_time_s=t[i1], start_unix_time=ut(i0), end_unix_time=ut(i1),
                         duration_s=t[i1] - t[i0], ended_by=r.ended_by, dist_start_cm=r.dist_start_cm,
                         dist_min_cm=r.dist_min_cm, auto_flags=r.qc_flags, failed_criterion=""))
    for k, r in nm.reset_index(drop=True).iterrows():
        i0, i1 = int(r.start_idx), int(r.end_idx)
        rows.append(dict(kind="near_miss", id=k, start_frame=fr[i0], end_frame=fr[i1],
                         criteria_onset_frame=np.nan, start_time_s=t[i0], end_time_s=t[i1],
                         start_unix_time=ut(i0), end_unix_time=ut(i1), duration_s=t[i1] - t[i0],
                         ended_by="", dist_start_cm=tr.dist_nose_prey_3d_cm.iat[i0],
                         dist_min_cm=tr.dist_nose_prey_3d_cm.iloc[i0:i1 + 1].min(),
                         auto_flags="", failed_criterion=r.failed_criterion))
    for k, r in rejected.reset_index(drop=True).iterrows():
        i0, i1 = fi[r.movement_onset_frame], fi[r.end_frame]
        rows.append(dict(kind="rejected_candidate", id=k, start_frame=fr[i0], end_frame=fr[i1],
                         criteria_onset_frame=r.criteria_onset_frame, start_time_s=t[i0], end_time_s=t[i1],
                         start_unix_time=ut(i0), end_unix_time=ut(i1), duration_s=t[i1] - t[i0],
                         ended_by="", dist_start_cm=r.dist_start_cm,
                         dist_min_cm=tr.dist_nose_prey_3d_cm.iloc[i0:i1 + 1].min(),
                         auto_flags=f"ferret moved {r.frac_start_dist_ferret_moved:.0%} of start dist",
                         failed_criterion=r.get("reject_reason", "min_progress")))
    df = pd.DataFrame(rows)
    # columns for manual scoring
    df["REVIEW_is_real_chase(y/n)"] = ""
    df["REVIEW_true_onset_frame"] = ""
    df["REVIEW_true_end_frame"] = ""
    df["REVIEW_notes"] = ""
    path = out / f"{stem}_qc_review_sheet.csv"
    df.to_csv(path, index=False)
    return path, df


# --------------------------------------------------------------------------
def main(folder):
    folder = Path(folder)
    stem, tr, summ, looks, params, orig_ts, out, rejected = load(folder)
    P = params["params"]
    fps = params["resolved"]["fps"]
    summ = flag_chases(tr, summ, P, fps)
    nm = near_misses(tr, P, fps)

    print(f"\n=== QC: {stem}")
    dur = tr.time_s.iat[-1]
    print(f"session length            {dur / 60:.1f} min")
    print(f"ferret tracking missing   {tr.raw_ferret_missing.mean():.1%} of frames")
    print(f"toy tracking missing      {tr.raw_prey_missing.mean():.1%} of frames")
    M = mode_spec(P)
    for c in [c for c, _ in M["crits"]] + [M["all_col"]]:
        print(f"{c:<26}{tr[c].mean():.1%} of frames")
    print(f"looking epochs            {len(looks)}")
    print(f"chases                    {len(summ)}  "
          f"({(summ.ended_by == 'capture').sum() if len(summ) else 0} ended by capture)")
    if len(summ):
        print(f"chase duration (s)        median {summ.duration_s.median():.2f}  "
              f"range {summ.duration_s.min():.2f}-{summ.duration_s.max():.2f}")
        nflag = (summ.qc_flags != "").sum()
        print(f"chases with auto-flags    {nflag}")
        if nflag:
            print(summ.loc[summ.qc_flags != "", ["chase_id", "movement_onset_frame", "qc_flags"]]
                  .to_string(index=False))
    print(f"rejected candidates       {len(rejected)}")
    print(f"near-misses (2 of 3 criteria, no chase called): {len(nm)}")
    if len(nm):
        print("   failing criterion counts:", nm.failed_criterion.value_counts().to_dict())

    paths = [overview_pdf(stem, tr, summ, P, out), chases_pdf(stem, tr, summ, P, out),
             rejected_pdf(stem, tr, rejected, P, out),
             distributions_png(stem, tr, P, fps, out), review_sheet(stem, tr, summ, nm, rejected, orig_ts, out)[0]]
    print("\nwrote:")
    for p in paths:
        if p:
            print("  ", p)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else SESSION_PATH)

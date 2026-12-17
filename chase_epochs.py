#!/usr/bin/env python3
"""
chase_epochs.py
===============

Detect chase epochs from 3D-triangulated ferret + toy trajectories.

DEFAULT: detection_mode = "pursuit"  (body translation toward the toy)
  Per frame (body = mean of spine keypoints, velocity smoothed over 0.2 s):
      body speed > 5 cm/s
      |travel direction - line of sight to toy| < 45 deg   ("deviation angle" of the pursuit
                                                             literature; ~0 = pure pursuit)
  Epochs: runs of such frames, gaps < 0.5 s bridged, then kept only if
      >= 60% of frames meet the per-frame rules
      pursuit efficiency >= 0.6  (distance travelled toward the toy / total distance travelled)
      duration >= 1 s; ferret travelled >= 20 cm; body path not tangled (straightness >= 0.5)
      head AND body both moved toward the toy
      the ferret did >= 50% of the closing itself (not the toy coming to it)
      averaged over the chase, travel pointed within 30 deg of the toy
      the ferret STEERS toward the toy: toy off to one side -> ferret turns that way ~0.15 s later
      toy got >= 5 cm from where it started (a real following event; 0 allows a still toy)
      <= 10% of frames with missing tracking, <= 10% with bad ferret tracking (skull keypoints not
      rigid, head-direction flips, jumps, odd head-shoulder distance), <= 25% repaired toy frames
  Every candidate that fails is kept in _rejected_chases.csv with the reason.
  Head and gaze are NOT used, so head/gaze-to-toy analyses on these chases are not circular.
  Also reported per chase (pursuit-strategy descriptors): mean |deviation| (pure pursuit ~0),
  line-of-sight rotation rate (interception / constant-bearing ~0), whether travel direction
  follows the line of sight, and how far the toy moved.

ALTERNATIVE: detection_mode = "hoy2016"  (Hoy et al. 2016 / Michaiel et al. 2020)
    head speed > 1 cm/s & |head azimuth to toy| < 45 deg & distance shrinking > 10 cm/s

Outputs (written to <analyzable_output>/chase_analysis/ by default):
  <session>_chase_summary.csv          one row per accepted chase (+ pursuit-strategy measures)
  <session>_rejected_chases.csv        one row per rejected candidate, with the reason(s)
  <session>_chase_frames.csv           one row per frame per chase (with pre/post padding)
  <session>_all_frames.csv             every frame of the session: chase True/False, criteria, flags
  <session>_session_traces.parquet     same per-frame signals, used by chase_qc.py
  <session>_looking_epochs.csv         one row per looking epoch (toy within 45 deg of head)
  <session>_toy_tracking_quality.csv   toy + ferret tracking quality, and whether the session was excluded
  <session>_chase_params.json          every parameter + resolved keypoint names used

Usage
-----
  # 1. FIRST: look at what's in your files (column names, keypoint names)
  python chase_epochs.py inspect /path/to/analyzable_output

  # 2. Run on one session
  python chase_epochs.py run /path/to/analyzable_output

  # 3. Run on every session under a root folder
  python chase_epochs.py batch /path/to/analyzable_outputs \
         --pattern "session_*/full_recording/analyzable_output"
  (or use run_all_sessions.py, which runs every step on every session)

  Keypoints are auto-detected by name; override with e.g.
     --nose-kp nose --head-kps left_eye right_eye --prey-kps toy_face toy_top toy_tail
  Units are assumed to be mm (thresholds are given in cm/s and converted);
  set --units-per-cm 1 if your coordinates are in cm.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# ==========================================================================
# >>> EDIT THESE TO CHOOSE WHAT TO RUN <<<
# Running `python chase_epochs.py` with no arguments uses these values.
# (Command-line arguments, if given, still take priority.)
# ==========================================================================
SESSION_PATH = "/path/to/analyzable_outputs/session_YYYY-MM-DD_ferret_ID_E00/full_recording/analyzable_output"
MODE = "run"          # "run" = analyse this session, "inspect" = print file/column layout
OUTPUT_DIR = None     # None -> <SESSION_PATH>/chase_analysis ; or a path string
# ==========================================================================

try:
    from scipy.signal import savgol_filter
except ImportError:  # smoothing falls back to a rolling mean
    savgol_filter = None


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
@dataclass
class Params:
    # --- units / geometry
    units_per_cm: float = 10.0          # 10 -> coordinates are in mm
    vertical_axis: str = "auto"         # 'x','y','z' or 'auto' (smallest range of head motion)
    fps: Optional[float] = None         # only used if no usable timestamps

    # --- which chase definition to use
    #   "pursuit" (default): the ferret's BODY travels toward the toy (pursuit-literature definition:
    #                        small angle between direction of travel and line of sight to the toy).
    #                        Head/gaze are NOT used, so they stay unbiased outcome measures.
    #   "hoy2016":           original Hoy et al. 2016 / Michaiel et al. 2020 head-azimuth approach.
    detection_mode: str = "pursuit"

    # --- pursuit criteria, per frame
    pursuit_speed_thresh_cm_s: float = 5.0       # body must be translating at least this fast
                                                 # (5 cm/s: slow enough for wobbly young ferrets)
    pursuit_deviation_thresh_deg: float = 45.0   # |travel direction - direction to toy| below this
    pursuit_travel_smooth_s: float = 0.2         # smoothing of body velocity before taking its direction
    pursuit_merge_gap_s: float = 0.5             # bridge brief pauses / swerves shorter than this
    # --- pursuit criteria, per epoch
    pursuit_min_dur_s: float = 1.0               # chase must last at least this long
    pursuit_min_dur_if_captured_s: Optional[float] = None  # e.g. 1.0: shorter minimum for chases that
                                                           # end with the nose on the toy (None = same rule)
    pursuit_min_frac_frames: float = 0.6         # fraction of epoch frames meeting the per-frame criteria
    pursuit_min_efficiency: float = 0.6          # fraction of distance travelled that was directed at the toy
    pursuit_min_path_cm: float = 20.0            # ferret must actually travel this far
    pursuit_min_toy_path_cm: float = 0.0         # > 0: toy must also move this far (only "following" events)
    pursuit_max_missing_frac: float = 0.1        # reject if more tracking than this is missing
    pursuit_onset_toward_cm_s: float = 2.0       # onset = when speed toward the toy last rose above this
    pursuit_min_straightness: float = 0.5        # body net displacement / path length (1 = straight line);
                                                 # rejects tangled paths from tracking glitches / grooming
    pursuit_head_body_agree: bool = True         # head and body must both move toward the toy
    pursuit_min_toy_displacement_cm: float = 5.0  # toy must get at least this far from where it started
                                                 # during the chase (robust to jitter; 0 = toy may be still)
    pursuit_max_ferret_bad_frac: float = 0.10    # reject a chase if more of its frames had bad ferret tracking
    pursuit_min_ferret_share_of_closing: float = 0.5  # ferret's own movement must account for at least this
                                                 # share of the distance closed (not the toy coming to it)
    pursuit_max_mean_deviation_deg: float = 30.0  # averaged over the chase, travel must point this close to toy
    pursuit_min_steering_r: Optional[float] = None  # e.g. 0.2 to require steering (None = off); correlation of "toy is to the left/right" with "ferret then
                                                 # turns left/right" (proportional pursuit); positive = steering
    pursuit_steering_lag_s: float = 0.15         # turning is expected this long after the toy is off-axis
    pursuit_steering_min_dev_sd_deg: float = 10.0  # only test steering if the toy actually moved off-axis

    # --- ferret tracking clean-up (bad frames blanked; gaps <= max_interp_gap_s filled, longer stay missing)
    ferret_rigid_tol_frac: float = 0.25          # skull keypoint distances may deviate this much from their
                                                 # session median (the skull is rigid) ...
    ferret_rigid_tol_mm: float = 4.0             # ... and by at least this many mm (ignores small-distance jitter)
    ferret_rigid_smooth_frames: int = 5          # running median over this many frames before comparing
    ferret_max_head_jump_deg: float = 60.0       # head direction jumping more than this in ONE frame = flip /
                                                 # keypoint swap (impossible for a real head; robust to jitter)
    ferret_rigid_include_ears: bool = False      # ears are often occluded/mis-tracked; nose + eyes only by default
    ferret_max_speed_cm_s: float = 400.0         # faster head or body movement = tracking jump
    ferret_outlier_cm: float = 3.0               # head > this far from its 0.25 s running median = bad
    ferret_neck_tol_frac: Optional[float] = None  # e.g. 0.5: head-to-shoulder distance may deviate this much
                                                 # (None = off; the neck is flexible)
    ferret_bad_pad_frames: int = 2               # also blank this many frames before and after
    # --- toy tracking clean-up: bad frames are blanked and filled in from the good frames around them
    toy_jump_speed_cm_s: float = 200.0           # frame-to-frame toy speed above this = tracking jump
                                                 # (a magnet-dragged toy cannot move this fast)
    toy_outlier_cm: float = 5.0                  # toy > this far from its 0.25 s running median = bad frame
                                                 # (catches positions displaced for several frames)
    toy_bad_pad_frames: int = 1                  # also blank this many frames before and after each bad frame
    toy_max_fill_s: float = 0.25                 # fill blanked stretches up to this long; longer stay missing
    pursuit_max_toy_bad_frac: float = 0.25       # reject a chase if more of its frames than this were bad (repaired)

    # --- session-level toy tracking quality
    exclude_bad_toy_sessions: bool = True
    toy_max_bad_frac: float = 0.10               # exclude session if more than this fraction of frames are
                                                 # bad (jumps/outliers incl. padding) or missing

    # --- Michaiel/Hoy approach criteria (detection_mode = "hoy2016")
    azimuth_thresh_deg: float = 45.0
    speed_thresh_cm_s: float = 1.0
    speed_medfilt_s: float = 0.5
    closing_speed_thresh_cm_s: float = 10.0
    closing_speed_smooth_s: float = 0.1   # smoothing of d(distance)/dt (not specified in paper)

    # --- epoch clean-up (not in paper; set to 0 to disable)
    approach_merge_gap_s: float = 0.25
    approach_min_dur_s: float = 0.25
    look_azimuth_thresh_deg: float = 45.0
    look_merge_gap_s: float = 0.1
    look_min_dur_s: float = 0.1

    # --- movement onset refinement
    onset_lookback_s: float = 1.0
    onset_closing_speed_cm_s: float = 0.0  # onset = first frame after closing speed last was <= this

    # --- minimum progress (added after QC review)
    min_progress_frac: float = 0.25     # chase must cover >= this fraction of starting nose-toy distance; 0 disables
    min_progress_metric: str = "ferret_displacement"  # or "distance_closed" (start dist - min dist)

    # --- chase end / capture
    capture_dist_cm: Optional[float] = 3.0  # None/negative disables capture-based end

    # --- signal conditioning
    max_interp_gap_s: float = 0.1       # linearly fill NaN gaps up to this length
    position_smooth_s: float = 0.05     # Savitzky-Golay window for positions before differentiating
    savgol_order: int = 3

    # --- output
    pad_pre_s: float = 1.0              # frames before movement onset written to chase_frames.csv
    pad_post_s: float = 0.5

    # --- keypoint overrides (None -> auto-detect)
    nose_kp: Optional[str] = None
    head_kps: Optional[list] = None
    body_kps: Optional[list] = None
    prey_kps: Optional[list] = None

    # --- file overrides (relative to analyzable_output)
    ferret_file: str = "skull_and_spine_trajectories_resampled"
    prey_file: str = "toy_trajectories_resampled"
    timestamps_file: str = "common_timestamps.npy"


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
NAME_COLS = ["keypoint", "keypoint_name", "marker", "marker_name", "point", "point_name",
             "bodypart", "body_part", "trajectory", "trajectory_name", "name", "label"]
FRAME_COLS = ["frame", "frame_number", "frame_index", "frame_idx", "frame_num", "index"]
TIME_COLS = ["timestamp", "timestamps", "time", "time_s", "t", "timestamp_s"]
AXIS_RE = re.compile(r"^(?P<base>.+?)[\s_.\-]*(?P<ax>[xyz])(?:[\s_\-]*(?:mm|cm|m|px))?$", re.I)


def read_table(folder: Path, stem: str) -> pd.DataFrame:
    for ext in (".parquet", ".csv"):
        p = folder / f"{stem}{ext}"
        if p.exists():
            df = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = ["_".join(str(c) for c in col if str(c) != "") for col in df.columns]
            return df
    raise FileNotFoundError(f"Neither {stem}.parquet nor {stem}.csv found in {folder}")


def _find_col(df: pd.DataFrame, candidates) -> Optional[str]:
    low = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in low:
            return low[c]
    return None


def table_to_keypoints(df: pd.DataFrame):
    """Return (dict name -> (N,3) array, frame_index array or None, time array or None).

    Handles long format (one row per frame x keypoint with x/y/z columns) and
    wide format (columns like nose_x, nose_y, nose_z).
    """
    name_col = _find_col(df, NAME_COLS)
    xyz = [_find_col(df, [a]) for a in ("x", "y", "z")]
    frame_col = _find_col(df, FRAME_COLS)
    time_col = _find_col(df, TIME_COLS)
    comp_col = _find_col(df, ["component", "axis", "dimension", "coord", "coordinate"])
    val_col = _find_col(df, ["value", "val"])

    if name_col is not None and comp_col is not None and val_col is not None:
        # ---------- tidy format: frame | timestamp_s | trajectory | component | value | units
        df = df.copy()
        ax = df[comp_col].astype(str).str.extract(r"(?:^|[_\s.\-])([xyz])$", flags=re.I)[0]
        ax = ax.fillna(df[comp_col].astype(str).where(df[comp_col].astype(str).str.lower()
                                                     .isin(["x", "y", "z"])))
        df["_ax"] = ax.str.lower()
        df = df[df["_ax"].isin(["x", "y", "z"])]
        if df.empty:
            raise ValueError(f"No x/y/z entries found in column '{comp_col}'")
        # if a keypoint column AND a trajectory column both exist, name = keypoint
        key = frame_col or time_col
        frames = np.sort(df[key].unique())
        wide = df.pivot_table(index=key, columns=[name_col, "_ax"], values=val_col, aggfunc="first")
        wide = wide.reindex(frames)
        kps = {}
        for name in wide.columns.get_level_values(0).unique():
            sub = wide[name]
            if {"x", "y", "z"} <= set(sub.columns):
                kps[str(name)] = sub[["x", "y", "z"]].to_numpy(dtype=float)
        times = None
        if time_col is not None and key != time_col:
            times = df.drop_duplicates(key).set_index(key).reindex(frames)[time_col].to_numpy(float)
        elif key == time_col:
            times = frames.astype(float)
        return kps, (frames if key == frame_col else None), times

    if name_col is not None and all(xyz):
        # ---------- long format
        if frame_col is None and time_col is None:
            df = df.copy()
            df["_frame"] = df.groupby(name_col).cumcount()
            frame_col = "_frame"
        key = frame_col or time_col
        frames = np.sort(df[key].unique())
        kps = {}
        for name, g in df.groupby(name_col, sort=False):
            g = g.set_index(key).reindex(frames)
            kps[str(name)] = g[xyz].to_numpy(dtype=float)
        times = None
        if time_col is not None and key != time_col:
            times = df.drop_duplicates(key).set_index(key).reindex(frames)[time_col].to_numpy(float)
        elif key == time_col:
            times = frames.astype(float)
        return kps, (frames if key == frame_col else None), times

    # ---------- wide format
    groups: dict[str, dict[str, str]] = {}
    for c in df.columns:
        m = AXIS_RE.match(str(c))
        if m:
            groups.setdefault(m.group("base"), {})[m.group("ax").lower()] = c
    kps = {b: df[[g["x"], g["y"], g["z"]]].to_numpy(dtype=float)
           for b, g in groups.items() if {"x", "y", "z"} <= g.keys()}
    if not kps:
        raise ValueError("Could not find x/y/z columns. Run the `inspect` command and pass the "
                         "column layout to the script author / adjust table_to_keypoints().")
    frames = df[frame_col].to_numpy() if frame_col else None
    times = df[time_col].to_numpy(float) if time_col else None
    return kps, frames, times


def load_timestamps(folder: Path, p: Params, n: int, table_times) -> np.ndarray:
    ts = None
    tf = folder / p.timestamps_file
    if tf.exists():
        ts = np.asarray(np.load(tf), dtype=float).ravel()
        if len(ts) != n:
            print(f"  ! {p.timestamps_file} has {len(ts)} entries but trajectories have {n} frames; "
                  f"ignoring timestamps file")
            ts = None
    if ts is None and table_times is not None and len(table_times) == n:
        ts = np.asarray(table_times, float)
    if ts is None:
        if not p.fps:
            raise ValueError("No usable timestamps; pass --fps")
        return np.arange(n) / p.fps
    # convert to seconds based on typical frame interval
    dt = np.nanmedian(np.diff(ts))
    if dt > 1e5:        # ns
        ts = ts / 1e9
    elif dt > 1e2:      # us
        ts = ts / 1e6
    elif dt > 0.5:      # ms
        ts = ts / 1e3
    return ts - ts[0]


# --------------------------------------------------------------------------
# Keypoint selection
# --------------------------------------------------------------------------
def _match(names, patterns, exclude=()):
    out = []
    for n in names:
        nl = n.lower()
        if any(pt in nl for pt in patterns) and not any(e in nl for e in exclude):
            out.append(n)
    return out


def choose_keypoints(ferret_names, prey_names, p: Params):
    nose = p.nose_kp or next(iter(_match(ferret_names, ["nose", "snout", "rostrum", "nasal"])), None)
    if nose is None:
        raise ValueError(f"No nose keypoint found among {ferret_names}; pass --nose-kp")

    head = p.head_kps
    if not head:
        # Eyes first: the pipeline's skull reference frame has its origin at the
        # midpoint of left_eye/right_eye with the x-axis pointing exactly at the nose.
        for pats in (["left_eye", "right_eye"], ["eye"], ["ear"],
                     ["skull_center", "head_center", "skull", "head"]):
            head = _match(ferret_names, pats, exclude=["nose", "spine", "tail", "pupil", "tear", "lid", "cam"])
            if head:
                break
    if not head:
        raise ValueError(f"No head-centre keypoints found among {ferret_names}; pass --head-kps")

    body = p.body_kps or _match(ferret_names, ["spine", "sacrum", "back", "body", "tail_base", "hip",
                                               "shoulder"], exclude=["tail_tip"])
    prey = p.prey_kps or list(prey_names)
    return nose, list(head), list(body), list(prey)


# --------------------------------------------------------------------------
# Signal helpers
# --------------------------------------------------------------------------
def interp_short_gaps(a: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly fill NaN runs of length <= max_gap, column-wise."""
    df = pd.DataFrame(a)
    filled = df.interpolate(limit_area="inside")
    isn = df.isna()
    for c in df.columns:
        run_id = (isn[c] != isn[c].shift()).cumsum()
        run_len = isn[c].groupby(run_id).transform("sum")
        too_long = isn[c] & (run_len > max_gap)
        filled.loc[too_long, c] = np.nan
    return filled.to_numpy()


def smooth(a: np.ndarray, win: int, order: int) -> np.ndarray:
    """Savitzky-Golay per contiguous non-NaN segment (rolling mean fallback)."""
    if win < order + 2:
        return a
    win = win + 1 if win % 2 == 0 else win
    out = a.copy()
    for c in range(a.shape[1]):
        col = a[:, c]
        valid = ~np.isnan(col)
        edges = np.flatnonzero(np.diff(np.r_[0, valid.astype(int), 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            seg = col[s:e]
            if len(seg) >= win:
                if savgol_filter is not None:
                    out[s:e, c] = savgol_filter(seg, win, order)
                else:
                    out[s:e, c] = pd.Series(seg).rolling(win, center=True, min_periods=1).mean()
    return out


def deriv(a: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.gradient(a, t, axis=0)


def medfilt(x: np.ndarray, win: int) -> np.ndarray:
    win = max(1, win | 1)
    return pd.Series(x).rolling(win, center=True, min_periods=max(1, win // 2)).median().to_numpy()


def runs(mask: np.ndarray):
    """(start, end_inclusive) of True runs."""
    m = np.r_[False, mask.astype(bool), False]
    d = np.flatnonzero(np.diff(m.astype(int)))
    return list(zip(d[::2], d[1::2] - 1))


def clean_epochs(mask, merge_gap: int, min_len: int):
    ep = runs(mask)
    merged = []
    for s, e in ep:
        if merged and s - merged[-1][1] - 1 <= merge_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s, e) for s, e in merged if e - s + 1 >= min_len]


def signed_angle_2d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed angle (deg) from vector a to vector b in the horizontal plane. +ve = prey to the left (CCW)."""
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    dot = (a * b).sum(1)
    return np.degrees(np.arctan2(cross, dot))


# --------------------------------------------------------------------------
# Core analysis
# --------------------------------------------------------------------------
def parse_session_meta(folder: Path) -> dict:
    sess = next((part for part in folder.parts if part.startswith("session_")), folder.name)
    sess = re.sub(r"_analyzable_outputs?$", "", sess)
    meta = {"session": sess}
    for key, rx in (("date", r"session_(\d{4}-\d{2}-\d{2})"), ("ferret_id", r"ferret_(\w+?)_"),
                    ("P_age", r"_P(\d+)"), ("E_age", r"_EO?(\d+)")):
        m = re.search(rx, sess)
        meta[key] = (int(m.group(1)) if key.endswith("age") else m.group(1)) if m else None
    return meta


def find_bad_ferret_frames(f_kps, nose_kp, head_kps, body_kps, t, fps, p):
    """Frames where the ferret's tracked skeleton is physically implausible:
      rigid skull keypoints change their distances, head direction flips faster than possible,
      head/body jump, head far from its running median, or head-to-shoulder distance off."""
    cm = p.units_per_cm
    n = len(t)
    skull = [nose_kp] + list(head_kps) + ([k for k in f_kps if "ear" in k.lower()] if p.ferret_rigid_include_ears else [])
    skull = list(dict.fromkeys(k for k in skull if k in f_kps))
    rigid_bad = np.zeros(n, bool)
    for i in range(len(skull)):
        for j in range(i + 1, len(skull)):
            d = np.linalg.norm(f_kps[skull[i]] - f_kps[skull[j]], axis=1)
            if p.ferret_rigid_smooth_frames and p.ferret_rigid_smooth_frames > 1:
                d = pd.Series(d).rolling(int(p.ferret_rigid_smooth_frames), center=True, min_periods=1).median().to_numpy()
            med = np.nanmedian(d)
            if np.isfinite(med) and med > 0:
                tol = max(p.ferret_rigid_tol_frac * med, p.ferret_rigid_tol_mm * cm / 10.0)
                rigid_bad |= np.nan_to_num(np.abs(d - med)) > tol
    head_c = np.nanmean(np.stack([f_kps[k] for k in head_kps]), 0)
    hv = f_kps[nose_kp] - head_c
    yaw = np.degrees(np.arctan2(hv[:, 1], hv[:, 0]))
    dtt = np.r_[np.nan, np.diff(t)]
    step = np.abs((np.r_[np.nan, np.diff(yaw)] + 180) % 360 - 180)    # per-frame change, wrapped
    flip = np.nan_to_num(step) > p.ferret_max_head_jump_deg
    jump = np.zeros(n, bool)
    pts = [head_c] + ([np.nanmean(np.stack([f_kps[k] for k in body_kps]), 0)] if body_kps else [])
    for pt in pts:
        sp = np.r_[np.nan, np.linalg.norm(np.diff(pt, axis=0), axis=1)] / cm / dtt
        jump |= np.nan_to_num(sp) > p.ferret_max_speed_cm_s
    w = max(3, int(round(0.25 * fps)) | 1)
    med = pd.DataFrame(head_c).rolling(w, center=True, min_periods=w // 2).median().to_numpy()
    jump |= np.nan_to_num(np.linalg.norm(head_c - med, axis=1) / cm) > p.ferret_outlier_cm
    neck_bad = np.zeros(n, bool)
    shoulder = next((k for k in f_kps if "spine_t1" in k.lower() or "shoulder" in k.lower()), None)
    if shoulder is not None and p.ferret_neck_tol_frac is not None:
        nd = np.linalg.norm(head_c - f_kps[shoulder], axis=1)
        m = np.nanmedian(nd)
        if np.isfinite(m) and m > 0:
            neck_bad = np.nan_to_num(np.abs(nd - m) / m) > p.ferret_neck_tol_frac
    bad = rigid_bad | flip | jump | neck_bad
    k = int(p.ferret_bad_pad_frames)
    if k > 0 and bad.any():
        bad = np.convolve(bad.astype(int), np.ones(2 * k + 1, int), mode="same") > 0
    q = dict(ferret_bad_frac=float(bad.mean()), ferret_rigid_bad_frac=float(rigid_bad.mean()),
             ferret_flip_frac=float(flip.mean()), ferret_jump_frac=float(jump.mean()),
             ferret_neck_bad_frac=float(neck_bad.mean()))
    q["_components"] = dict(rigid=rigid_bad, flip=flip, jump=jump, neck=neck_bad)
    return bad, q


def find_bad_toy_frames(toy_raw, t, fps, cm, p):
    """Frames where the tracked toy position is physically implausible for a magnet-dragged toy:
    (a) a frame-to-frame jump faster than toy_jump_speed_cm_s, or
    (b) a position more than toy_outlier_cm from the 0.25 s running median (catches displaced stretches).
    Each bad frame is padded by toy_bad_pad_frames on both sides."""
    step = np.r_[np.nan, np.linalg.norm(np.diff(toy_raw, axis=0), axis=1)] / cm
    speed = step / np.r_[np.nan, np.diff(t)]
    w = max(3, int(round(0.25 * fps)) | 1)
    med = pd.DataFrame(toy_raw).rolling(w, center=True, min_periods=w // 2).median().to_numpy()
    out_dist = np.linalg.norm(toy_raw - med, axis=1) / cm
    bad = (np.nan_to_num(speed) > p.toy_jump_speed_cm_s) | (np.nan_to_num(out_dist) > p.toy_outlier_cm)
    k = int(p.toy_bad_pad_frames)
    if k > 0 and bad.any():
        bad = np.convolve(bad.astype(int), np.ones(2 * k + 1, int), mode="same") > 0
    return bad, speed, out_dist


def toy_tracking_quality(bad, raw_missing, unfilled, raw_speed, toy_xy_cm, t, fps, p):
    """Session-level toy tracking summary. Excluded only if bad + missing frames exceed toy_max_bad_frac."""
    dur_min = (t[-1] - t[0]) / 60 if len(t) > 1 else np.nan
    detected = bad.copy()
    q = dict(toy_bad_frac=float(np.mean(bad | raw_missing)),
             toy_bad_detected_frac=float(np.mean(bad)),
             toy_missing_frac=float(np.mean(raw_missing)),
             toy_unfilled_frac=float(np.mean(unfilled)),
             toy_bad_events=len(clean_epochs(detected, 3, 1)),
             toy_bad_events_per_min=len(clean_epochs(detected, 3, 1)) / dur_min if dur_min else np.nan,
             toy_speed_median_cm_s=float(np.nanmedian(raw_speed)),
             toy_speed_p99_cm_s=float(np.nanpercentile(raw_speed, 99)) if np.isfinite(raw_speed).any() else np.nan)
    problems = []
    if q["toy_bad_frac"] > p.toy_max_bad_frac:
        problems.append(f"bad or missing toy frames {q['toy_bad_frac']:.1%} > {p.toy_max_bad_frac:.0%}")
    q["toy_tracking_ok"] = not problems
    q["toy_tracking_problems"] = "; ".join(problems)
    return q


def analyze_session(folder: Path, p: Params, outdir: Optional[Path] = None, verbose=True):
    folder = Path(folder)
    meta = parse_session_meta(folder)
    log = print if verbose else (lambda *a, **k: None)
    log(f"\n=== {meta['session']}")

    f_kps, f_frames, f_times = table_to_keypoints(read_table(folder, p.ferret_file))
    p_kps, p_frames, _ = table_to_keypoints(read_table(folder, p.prey_file))
    n = len(next(iter(f_kps.values())))
    n_prey = len(next(iter(p_kps.values())))
    if n_prey != n:
        raise ValueError(f"ferret has {n} frames but prey has {n_prey}; expected both resampled "
                         f"to common timestamps")
    t = load_timestamps(folder, p, n, f_times)
    dt = float(np.nanmedian(np.diff(t)))
    fps = 1.0 / dt
    frames = f_frames if f_frames is not None else np.arange(n)
    nf = lambda s: max(1, int(round(s * fps)))  # seconds -> frames

    nose_kp, head_kps, body_kps, prey_kps = choose_keypoints(list(f_kps), list(p_kps), p)
    log(f"  frames={n}  fps~{fps:.1f}  nose='{nose_kp}'  head={head_kps}")
    log(f"  body={body_kps}  prey={prey_kps}")

    def prep(arr):
        return interp_short_gaps(arr, nf(p.max_interp_gap_s))

    raw_ferret_missing = np.isnan(f_kps[nose_kp]).any(1) | \
        np.all([np.isnan(f_kps[k]).any(1) for k in head_kps], axis=0)
    raw_prey_missing = np.all([np.isnan(p_kps[k]).any(1) for k in prey_kps], axis=0)

    ferret_bad, ferret_q = find_bad_ferret_frames(f_kps, nose_kp, head_kps, body_kps, t, fps, p)
    ferret_bad_parts = ferret_q.pop("_components")
    log(f"  ferret tracking: bad frames {ferret_q['ferret_bad_frac']:.1%}  "
        f"(rigid-skull violations {ferret_q['ferret_rigid_bad_frac']:.1%}, head flips {ferret_q['ferret_flip_frac']:.1%}, "
        f"jumps {ferret_q['ferret_jump_frac']:.1%}, neck {ferret_q['ferret_neck_bad_frac']:.1%}; before padding)")

    def prep_ferret(arr):
        arr = np.array(arr, float)
        arr[ferret_bad] = np.nan
        return prep(arr)

    nose = prep_ferret(f_kps[nose_kp])
    head = prep_ferret(np.nanmean(np.stack([f_kps[k] for k in head_kps]), 0))
    body = prep_ferret(np.nanmean(np.stack([f_kps[k] for k in body_kps]), 0)) if body_kps else None
    prey_raw = np.nanmean(np.stack([p_kps[k] for k in prey_kps]), 0)
    toy_bad, raw_toy_speed, toy_outlier_dist = find_bad_toy_frames(prey_raw, t, fps, p.units_per_cm, p)
    prey_clean = prey_raw.copy()
    prey_clean[toy_bad] = np.nan
    prey = interp_short_gaps(prey_clean, nf(p.toy_max_fill_s))

    # vertical axis
    if p.vertical_axis == "auto":
        rng = np.nanpercentile(head, 95, 0) - np.nanpercentile(head, 5, 0)
        v = int(np.argmin(rng))
    else:
        v = "xyz".index(p.vertical_axis.lower())
    h = [i for i in range(3) if i != v]
    log(f"  vertical axis = {'xyz'[v]}   head-length (nose->head centre) median = "
        f"{np.nanmedian(np.linalg.norm(nose - head, axis=1)):.1f} units "
        f"(sanity check: your skull geometry gives ~15 mm for nose->eye midpoint)")

    cm = p.units_per_cm
    sm = lambda a: smooth(a, nf(p.position_smooth_s), p.savgol_order)
    nose_s, head_s, prey_s = sm(nose), sm(head), sm(prey)
    body_s = sm(body) if body is not None else None

    # --- kinematics (units/s, converted to cm/s)
    def kin(pos):
        vel = deriv(pos, t) / cm
        acc = deriv(vel, t)
        return vel, acc
    head_v, head_a = kin(head_s)
    prey_v, prey_a = kin(prey_s)
    body_v, body_a = kin(body_s) if body_s is not None else (None, None)

    head_speed_h = np.linalg.norm(head_v[:, h], axis=1)                # horizontal, cm/s
    head_speed_med = medfilt(head_speed_h, nf(p.speed_medfilt_s))

    # --- geometry relative to prey
    hd = nose_s - head_s                       # head direction vector
    to_prey = prey_s - head_s
    azimuth = signed_angle_2d(hd[:, h], to_prey[:, h])
    elev_head = np.degrees(np.arctan2(hd[:, v], np.linalg.norm(hd[:, h], axis=1)))
    elev_prey = np.degrees(np.arctan2(to_prey[:, v], np.linalg.norm(to_prey[:, h], axis=1)))
    prey_elevation_rel = elev_prey - elev_head
    dist3d = np.linalg.norm(prey_s - nose_s, axis=1) / cm
    dist2d = np.linalg.norm((prey_s - nose_s)[:, h], axis=1) / cm
    dist_for_rate = pd.Series(dist2d).rolling(nf(p.closing_speed_smooth_s), center=True,
                                              min_periods=1).mean().to_numpy()
    closing_speed = -np.gradient(dist_for_rate, t)        # +ve = getting closer, cm/s

    valid = ~np.isnan(azimuth) & ~np.isnan(closing_speed) & ~np.isnan(head_speed_med)
    c_speed = head_speed_med > p.speed_thresh_cm_s
    c_az = np.abs(azimuth) < p.azimuth_thresh_deg
    c_close = closing_speed > p.closing_speed_thresh_cm_s
    approach_mask = valid & c_speed & c_az & c_close
    look_mask = valid & (np.abs(azimuth) < p.look_azimuth_thresh_deg)

    looks = clean_epochs(look_mask, nf(p.look_merge_gap_s) if p.look_merge_gap_s else 0,
                         nf(p.look_min_dur_s) if p.look_min_dur_s else 1)

    # --- pursuit signals (body translation relative to the toy)
    trav_pos = body_s if body_s is not None else head_s
    trav_v = (body_v if body_v is not None else head_v)[:, h]
    w = nf(p.pursuit_travel_smooth_s)
    trav_v = pd.DataFrame(trav_v).rolling(w, center=True, min_periods=1).mean().to_numpy()
    los = (prey_s - trav_pos)[:, h]                                   # line of sight body -> toy
    los_unit = los / np.linalg.norm(los, axis=1, keepdims=True)
    travel_speed = np.linalg.norm(trav_v, axis=1)
    toward_speed = (trav_v * los_unit).sum(1)                        # cm/s toward the toy's position
    deviation = signed_angle_2d(trav_v, los)                         # travel direction vs line of sight
    los_yaw = np.degrees(np.arctan2(los[:, 1], los[:, 0]))
    travel_yaw = np.degrees(np.arctan2(trav_v[:, 1], trav_v[:, 0]))
    prey_speed_h = np.linalg.norm(prey_v[:, h], axis=1)
    # toy tracking: bad frames were blanked and filled before smoothing (see find_bad_toy_frames)
    toy_jump = toy_bad                                   # per-frame flag used in chase checks / traces
    toy_q = toy_tracking_quality(toy_bad, raw_prey_missing, np.isnan(prey).any(1), raw_toy_speed,
                                 prey_raw[:, h] / cm, t, fps, p)
    log(f"  toy tracking: bad frames {toy_q['toy_bad_frac']:.1%} (jump/outlier {toy_q['toy_bad_detected_frac']:.1%}"
        f" + padding), missing {toy_q['toy_missing_frac']:.1%}, still missing after fill "
        f"{toy_q['toy_unfilled_frac']:.1%} -> {'OK' if toy_q['toy_tracking_ok'] else 'POOR: ' + toy_q['toy_tracking_problems']}")
    session_excluded = p.exclude_bad_toy_sessions and not toy_q["toy_tracking_ok"]
    p_valid = np.isfinite(deviation) & np.isfinite(travel_speed)
    c_travel = travel_speed > p.pursuit_speed_thresh_cm_s
    c_dev = np.abs(deviation) < p.pursuit_deviation_thresh_deg
    pursuit_mask = p_valid & c_travel & c_dev
    dt_arr = np.gradient(t)

    if p.detection_mode == "pursuit":
        approach_mask = pursuit_mask
        chases_raw = clean_epochs(pursuit_mask, nf(p.pursuit_merge_gap_s), nf(min(0.5, p.pursuit_min_dur_s)))
        onset_signal, onset_thresh = toward_speed, p.pursuit_onset_toward_cm_s
    else:
        chases_raw = clean_epochs(approach_mask, nf(p.approach_merge_gap_s) if p.approach_merge_gap_s else 0,
                                  nf(p.approach_min_dur_s) if p.approach_min_dur_s else 1)
        onset_signal, onset_thresh = closing_speed, p.onset_closing_speed_cm_s
    if session_excluded:
        chases_raw = []
        log("  !! SESSION EXCLUDED: poor toy tracking -> no chases detected for this session")


    raw_missing = raw_ferret_missing | raw_prey_missing

    def pursuit_metrics(sl):
        """Epoch-level pursuit measures (pursuit-strategy literature)."""
        dtt = dt_arr[sl]
        spd = np.nan_to_num(travel_speed[sl])
        tow = np.nan_to_num(toward_speed[sl])
        path = float((spd * dtt).sum())
        toy_spd = np.where(toy_jump[sl], np.nan, prey_speed_h[sl])
        los_u = np.degrees(np.unwrap(np.radians(np.nan_to_num(los_yaw[sl]))))
        trv_u = np.degrees(np.unwrap(np.radians(np.nan_to_num(travel_yaw[sl]))))
        dur = float(t[sl.stop - 1] - t[sl.start])
        los_change = float(np.abs(np.diff(los_u)).sum()) if len(los_u) > 1 else 0.0
        hl_corr = np.nan
        if len(los_u) > 10 and np.std(los_u) > 1 and np.std(trv_u) > 1:
            hl_corr = float(np.corrcoef(los_u, trv_u)[0, 1])
        return dict(duration_s=dur,
                    frac_frames_pursuit=float(pursuit_mask[sl].mean()),
                    pursuit_efficiency=float((tow * dtt).sum() / path) if path > 0 else np.nan,
                    ferret_path_cm=path,
                    ferret_net_toward_cm=float((tow * dtt).sum()),
                    toy_path_cm=float(np.nansum(toy_spd * dtt)),
                    toy_jump_frames=int(toy_jump[sl].sum()),
                    mean_abs_deviation_deg=float(np.nanmean(np.abs(deviation[sl]))),
                    line_of_sight_rotation_deg=los_change,
                    mean_abs_line_of_sight_rate_deg_s=los_change / dur if dur > 0 else np.nan,
                    travel_follows_line_of_sight_r=hl_corr,
                    frac_tracking_missing=float(raw_missing[sl].mean()),
                    frac_ferret_tracking_bad=float(ferret_bad[sl].mean()),
                    **closing_and_steering(sl),
                    **epoch_geometry(sl))

    def closing_and_steering(sl):
        """Who closed the gap (ferret vs toy), and does the ferret steer toward the toy?"""
        dtt = dt_arr[sl]
        lu = los_unit[sl]
        f_tow = float(np.nansum((trav_v[sl] * lu).sum(1) * dtt))          # ferret moving toward toy
        t_tow = float(np.nansum(-(prey_v[sl][:, h] * lu).sum(1) * dtt))   # toy moving toward ferret
        total = f_tow + max(t_tow, 0.0)
        share = f_tow / total if total > 0 else np.nan
        dev = deviation[sl]
        yaw_u = np.degrees(np.unwrap(np.radians(np.nan_to_num(travel_yaw[sl]))))
        turn = np.gradient(yaw_u, t[sl]) if len(yaw_u) > 2 else np.full(len(yaw_u), np.nan)
        moving = travel_speed[sl] > p.pursuit_speed_thresh_cm_s
        L = max(1, int(round(p.pursuit_steering_lag_s * fps)))
        r = np.nan
        if len(dev) > L + 10:
            x, y, m = dev[:-L], turn[L:], moving[:-L] & moving[L:]
            ok = m & np.isfinite(x) & np.isfinite(y)
            if ok.sum() > 10 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
                r = float(np.corrcoef(x[ok], y[ok])[0, 1])
        return dict(ferret_closing_cm=f_tow, toy_closing_cm=t_tow, ferret_share_of_closing=share,
                    deviation_sd_deg=float(np.nanstd(dev)), steering_r=r)

    def epoch_geometry(sl):
        """Straightness of the body path, whether head and body both moved toward the toy,
        and how far the toy actually went (max distance from its starting point)."""
        bp = trav_pos[sl][:, h] / cm
        hp = head_s[sl][:, h] / cm
        tp = prey_s[sl][:, h] / cm
        ok_b = np.isfinite(bp).all(1)
        out = dict(body_straightness=np.nan, body_net_displacement_cm=np.nan,
                   head_toward_toy_cm=np.nan, body_toward_toy_cm=np.nan, head_body_direction_cos=np.nan,
                   toy_max_displacement_cm=np.nan)
        if ok_b.sum() >= 3:
            b = bp[ok_b]
            steps = np.linalg.norm(np.diff(b, axis=0), axis=1).sum()
            net = b[-1] - b[0]
            out["body_net_displacement_cm"] = float(np.linalg.norm(net))
            out["body_straightness"] = float(np.linalg.norm(net) / steps) if steps > 0 else np.nan
            los0 = (tp[ok_b][0] - b[0]) if np.isfinite(tp[ok_b][0]).all() else None
            if los0 is not None and np.linalg.norm(los0) > 0:
                u = los0 / np.linalg.norm(los0)
                out["body_toward_toy_cm"] = float(net @ u)
                ok_h = np.isfinite(hp).all(1)
                if ok_h.sum() >= 3:
                    hn = hp[ok_h][-1] - hp[ok_h][0]
                    out["head_toward_toy_cm"] = float(hn @ u)
                    if np.linalg.norm(hn) > 0 and np.linalg.norm(net) > 0:
                        out["head_body_direction_cos"] = float(hn @ net / np.linalg.norm(hn) / np.linalg.norm(net))
        ok_t = np.isfinite(tp).all(1)
        if ok_t.sum() >= 2:
            tt = tp[ok_t]
            out["toy_max_displacement_cm"] = float(np.linalg.norm(tt - tt[0], axis=1).max())
        return out

    capture_on = p.capture_dist_cm is not None and p.capture_dist_cm > 0
    rows, frame_tables, rejected = [], [], []
    prev_end = -1
    for s, e in chases_raw:
        # movement onset: walk back from criteria onset while still closing on prey
        lo = max(prev_end + 1, s - nf(p.onset_lookback_s))
        onset = s
        while onset - 1 >= lo and onset_signal[onset - 1] > onset_thresh \
                and not np.isnan(onset_signal[onset - 1]):
            onset -= 1
        # end: capture or criteria loss
        end, ended_by = e, "criteria_lost"
        if capture_on:
            cap = np.flatnonzero(dist3d[onset:e + 1] <= p.capture_dist_cm)
            if len(cap):
                end, ended_by = onset + cap[0], "capture"
        prev_end = end
        # minimum-progress rule: ferret must cover >= min_progress_frac of the starting gap
        d0 = dist3d[onset]
        ferret_disp = np.linalg.norm(head_s[end] - head_s[onset]) / cm
        frac_ferret_moved = ferret_disp / d0 if d0 > 0 else np.nan
        frac_gap_closed = (d0 - np.nanmin(dist3d[onset:end + 1])) / d0 if d0 > 0 else np.nan
        progress = frac_ferret_moved if p.min_progress_metric == "ferret_displacement" else frac_gap_closed
        sl = slice(onset, end + 1)
        pm = pursuit_metrics(sl)
        reasons = []
        if p.detection_mode == "pursuit":
            min_dur = p.pursuit_min_dur_s
            if ended_by == "capture" and p.pursuit_min_dur_if_captured_s is not None:
                min_dur = p.pursuit_min_dur_if_captured_s
            if pm["duration_s"] < min_dur:
                reasons.append(f"duration {pm['duration_s']:.2f}s < {min_dur}s"
                               + (" (ended in capture)" if ended_by == "capture" else ""))
            if pm["frac_frames_pursuit"] < p.pursuit_min_frac_frames:
                reasons.append(f"only {pm['frac_frames_pursuit']:.0%} of frames moving toward toy")
            if not (pm["pursuit_efficiency"] >= p.pursuit_min_efficiency):
                reasons.append(f"efficiency {pm['pursuit_efficiency']:.2f} < {p.pursuit_min_efficiency}")
            if pm["ferret_path_cm"] < p.pursuit_min_path_cm:
                reasons.append(f"travelled {pm['ferret_path_cm']:.0f} cm < {p.pursuit_min_path_cm} cm")
            if p.pursuit_min_toy_path_cm and pm["toy_path_cm"] < p.pursuit_min_toy_path_cm:
                reasons.append(f"toy moved {pm['toy_path_cm']:.0f} cm < {p.pursuit_min_toy_path_cm} cm")
            if pm["frac_tracking_missing"] > p.pursuit_max_missing_frac:
                reasons.append(f"{pm['frac_tracking_missing']:.0%} tracking missing")
            if pm["frac_ferret_tracking_bad"] > p.pursuit_max_ferret_bad_frac:
                reasons.append(f"ferret tracking bad in {pm['frac_ferret_tracking_bad']:.0%} of frames")
            if not (pm["body_straightness"] >= p.pursuit_min_straightness):
                reasons.append(f"tangled path (straightness {pm['body_straightness']:.2f} < {p.pursuit_min_straightness})")
            if p.pursuit_head_body_agree and not (pm["head_toward_toy_cm"] > 0 and pm["body_toward_toy_cm"] > 0
                                                  and pm["head_body_direction_cos"] > 0.5):
                reasons.append("head and body did not both move toward the toy")
            if not (pm["ferret_share_of_closing"] >= p.pursuit_min_ferret_share_of_closing):
                reasons.append(f"toy did most of the closing (ferret share {pm['ferret_share_of_closing']:.0%})")
            if not (pm["mean_abs_deviation_deg"] <= p.pursuit_max_mean_deviation_deg):
                reasons.append(f"not heading at toy on average ({pm['mean_abs_deviation_deg']:.0f}° > "
                               f"{p.pursuit_max_mean_deviation_deg:.0f}°)")
            if p.pursuit_min_steering_r is not None and pm["deviation_sd_deg"] >= p.pursuit_steering_min_dev_sd_deg \
                    and not (pm["steering_r"] >= p.pursuit_min_steering_r):
                reasons.append(f"not steering toward toy (r = {pm['steering_r']:.2f})")
            if p.pursuit_min_toy_displacement_cm and not (pm["toy_max_displacement_cm"] >= p.pursuit_min_toy_displacement_cm):
                reasons.append(f"toy barely moved ({pm['toy_max_displacement_cm']:.1f} cm < "
                               f"{p.pursuit_min_toy_displacement_cm} cm)")
            jf = pm["toy_jump_frames"] / max(1, sl.stop - sl.start)
            if jf > p.pursuit_max_toy_bad_frac:
                reasons.append(f"toy tracking bad in {jf:.0%} of frames")
        elif p.min_progress_frac and not (progress >= p.min_progress_frac):
            reasons.append(f"{p.min_progress_metric} < {p.min_progress_frac}")
        if reasons:
            rejected.append(dict(**meta, movement_onset_frame=int(frames[onset]),
                                 criteria_onset_frame=int(frames[s]), end_frame=int(frames[end]),
                                 movement_onset_time_s=t[onset], end_time_s=t[end],
                                 duration_s=t[end] - t[onset], dist_start_cm=d0,
                                 ferret_displacement_cm=ferret_disp,
                                 frac_start_dist_ferret_moved=frac_ferret_moved,
                                 frac_start_dist_closed=frac_gap_closed,
                                 **{k: v for k, v in pm.items() if k != "duration_s"},
                                 reject_reason="; ".join(reasons)))
            continue
        ci = len(rows)
        # link to looking epoch
        look = next(((li, ls, le) for li, (ls, le) in enumerate(looks) if ls <= onset <= le), None) or \
            next(((li, ls, le) for li, (ls, le) in reversed(list(enumerate(looks))) if le < onset), None)
        seg = slice(onset, end + 1)
        r = dict(**meta, chase_id=ci,
                 look_epoch_id=look[0] if look else None,
                 look_onset_frame=int(frames[look[1]]) if look else None,
                 movement_onset_frame=int(frames[onset]),
                 criteria_onset_frame=int(frames[s]),
                 end_frame=int(frames[end]),
                 ended_by=ended_by,
                 look_onset_time_s=t[look[1]] if look else np.nan,
                 movement_onset_time_s=t[onset], end_time_s=t[end],
                 look_to_move_latency_s=(t[onset] - t[look[1]]) if look else np.nan,
                 duration_s=t[end] - t[onset],
                 n_frames=end - onset + 1,
                 frac_frames_meeting_criteria=float(approach_mask[seg].mean()),
                 dist_start_cm=dist3d[onset], dist_end_cm=dist3d[end],
                 dist_min_cm=np.nanmin(dist3d[seg]),
                 ferret_displacement_cm=ferret_disp,
                 frac_start_dist_ferret_moved=frac_ferret_moved,
                 frac_start_dist_closed=frac_gap_closed,
                 abs_azimuth_mean_deg=np.nanmean(np.abs(azimuth[seg])),
                 ferret_speed_mean_cm_s=np.nanmean(head_speed_h[seg]),
                 ferret_speed_peak_cm_s=np.nanmax(head_speed_h[seg]),
                 ferret_accel_peak_cm_s2=np.nanmax(np.linalg.norm(head_a[seg][:, h], axis=1)),
                 prey_speed_mean_cm_s=np.nanmean(np.linalg.norm(prey_v[seg][:, h], axis=1)),
                 prey_speed_peak_cm_s=np.nanmax(np.linalg.norm(prey_v[seg][:, h], axis=1)),
                 closing_speed_mean_cm_s=np.nanmean(closing_speed[seg]),
                 detection_mode=p.detection_mode,
                 **{k: v for k, v in pm.items() if k != "duration_s"})
        rows.append(r)

        # per-frame table with padding
        a, b = max(0, onset - nf(p.pad_pre_s)), min(n - 1, end + nf(p.pad_post_s))
        idx = np.arange(a, b + 1)
        ft = pd.DataFrame({
            "session": meta["session"], "chase_id": ci, "frame": frames[idx], "time_s": t[idx],
            "time_from_onset_s": t[idx] - t[onset],
            "phase": np.where(idx < onset, "pre", np.where(idx > end, "post", "chase")),
            "chase": (idx >= onset) & (idx <= end),
            "meets_approach_criteria": approach_mask[idx],
            "is_looking": look_mask[idx],
            "dist_nose_prey_3d_cm": dist3d[idx], "dist_nose_prey_horiz_cm": dist2d[idx],
            "closing_speed_cm_s": closing_speed[idx],
            "azimuth_deg": azimuth[idx], "prey_elevation_rel_head_deg": prey_elevation_rel[idx],
            "head_pitch_deg": elev_head[idx],
            "travel_speed_cm_s": travel_speed[idx], "toward_toy_speed_cm_s": toward_speed[idx],
            "travel_deviation_from_toy_deg": deviation[idx], "meets_pursuit_criteria": pursuit_mask[idx],
        })
        def add_vec(prefix, arr, unit):
            for k, ax in enumerate("xyz"):
                ft[f"{prefix}_{ax}_{unit}"] = arr[idx, k]
        add_vec("head_pos", head_s / cm, "cm"); add_vec("nose_pos", nose_s / cm, "cm")
        add_vec("prey_pos", prey_s / cm, "cm")
        add_vec("head_vel", head_v, "cm_s"); add_vec("head_acc", head_a, "cm_s2")
        add_vec("prey_vel", prey_v, "cm_s"); add_vec("prey_acc", prey_a, "cm_s2")
        ft["head_speed_horiz_cm_s"] = head_speed_h[idx]
        ft["head_speed_3d_cm_s"] = np.linalg.norm(head_v[idx], axis=1)
        ft["head_accel_3d_cm_s2"] = np.linalg.norm(head_a[idx], axis=1)
        ft["prey_speed_horiz_cm_s"] = np.linalg.norm(prey_v[idx][:, h], axis=1)
        ft["prey_speed_3d_cm_s"] = np.linalg.norm(prey_v[idx], axis=1)
        ft["prey_accel_3d_cm_s2"] = np.linalg.norm(prey_a[idx], axis=1)
        if body_v is not None:
            add_vec("body_vel", body_v, "cm_s")
            ft["body_speed_horiz_cm_s"] = np.linalg.norm(body_v[idx][:, h], axis=1)
        frame_tables.append(ft)

    look_df = pd.DataFrame([dict(**meta, look_epoch_id=i, start_frame=int(frames[s]),
                                 end_frame=int(frames[e]), start_time_s=t[s], end_time_s=t[e],
                                 duration_s=t[e] - t[s],
                                 dist_start_cm=dist3d[s], dist_end_cm=dist3d[e],
                                 abs_azimuth_mean_deg=np.nanmean(np.abs(azimuth[s:e + 1])),
                                 led_to_chase=any(r["look_epoch_id"] == i for r in rows))
                            for i, (s, e) in enumerate(looks)])
    summary = pd.DataFrame(rows)
    frames_df = pd.concat(frame_tables, ignore_index=True) if frame_tables else pd.DataFrame()

    outdir = Path(outdir) if outdir else folder / "chase_analysis"
    outdir.mkdir(parents=True, exist_ok=True)
    stem = meta["session"]

    # full-session per-frame traces (used by chase_qc.py)
    chase_id_per_frame = np.full(n, -1)
    for r in rows:
        i0 = int(np.searchsorted(frames, r["movement_onset_frame"]))
        i1 = int(np.searchsorted(frames, r["end_frame"]))
        chase_id_per_frame[i0:i1 + 1] = r["chase_id"]
    rejected_per_frame = np.zeros(n, bool)
    for r in rejected:
        i0 = int(np.searchsorted(frames, r["movement_onset_frame"]))
        i1 = int(np.searchsorted(frames, r["end_frame"]))
        rejected_per_frame[i0:i1 + 1] = True
    look_id_per_frame = np.full(n, -1)
    for i, (s, e) in enumerate(looks):
        look_id_per_frame[s:e + 1] = i
    traces = pd.DataFrame({
        "frame": frames, "time_s": t,
        "dist_nose_prey_3d_cm": dist3d, "dist_nose_prey_horiz_cm": dist2d,
        "azimuth_deg": azimuth, "head_speed_horiz_cm_s": head_speed_h,
        "head_speed_medfilt_cm_s": head_speed_med, "closing_speed_cm_s": closing_speed,
        "prey_speed_horiz_cm_s": np.linalg.norm(prey_v[:, h], axis=1),
        "crit_speed": c_speed, "crit_azimuth": c_az, "crit_closing": c_close,
        "travel_speed_cm_s": travel_speed, "toward_toy_speed_cm_s": toward_speed,
        "travel_deviation_from_toy_deg": deviation,
        "crit_travel_speed": c_travel, "crit_travel_deviation": c_dev, "meets_pursuit_criteria": pursuit_mask,
        "toy_jump": toy_jump,
        "meets_approach_criteria": approach_mask, "is_looking": look_mask,
        "chase": chase_id_per_frame >= 0,          # True = frame is inside an accepted chase epoch
        "chase_id": chase_id_per_frame, "look_epoch_id": look_id_per_frame,
        "in_rejected_chase": rejected_per_frame,
        "raw_ferret_missing": raw_ferret_missing | ferret_bad, "raw_prey_missing": raw_prey_missing | toy_bad,
        "ferret_tracking_bad": ferret_bad, "toy_tracking_bad": toy_bad,
        "ferret_bad_rigid_skull": ferret_bad_parts["rigid"], "ferret_bad_head_flip": ferret_bad_parts["flip"],
        "ferret_bad_jump": ferret_bad_parts["jump"],
        "head_h1_cm": head_s[:, h[0]] / cm, "head_h2_cm": head_s[:, h[1]] / cm,
        "body_h1_cm": trav_pos[:, h[0]] / cm, "body_h2_cm": trav_pos[:, h[1]] / cm,
        "nose_h1_cm": nose_s[:, h[0]] / cm, "nose_h2_cm": nose_s[:, h[1]] / cm,
        "prey_h1_cm": prey_s[:, h[0]] / cm, "prey_h2_cm": prey_s[:, h[1]] / cm,
    })
    try:
        traces.to_parquet(outdir / f"{stem}_session_traces.parquet", index=False)
    except ImportError:
        pass
    # human-readable copy: every frame of the session, chase = True/False
    all_frames = traces.drop(columns=[c for c in traces.columns if c.endswith(("_h1_cm", "_h2_cm"))])
    all_frames.insert(0, "session", meta["session"])
    all_frames.to_csv(outdir / f"{stem}_all_frames.csv", index=False)
    try:
        pass
    except ImportError:
        traces.to_csv(outdir / f"{stem}_session_traces.csv", index=False)
    summary.to_csv(outdir / f"{stem}_chase_summary.csv", index=False)
    frames_df.to_csv(outdir / f"{stem}_chase_frames.csv", index=False)
    look_df.to_csv(outdir / f"{stem}_looking_epochs.csv", index=False)
    pd.DataFrame(rejected).to_csv(outdir / f"{stem}_rejected_chases.csv", index=False)
    with open(outdir / f"{stem}_chase_params.json", "w") as fh:
        json.dump(dict(params=asdict(p), resolved=dict(
            nose_kp=nose_kp, head_kps=head_kps, body_kps=body_kps, prey_kps=prey_kps,
            vertical_axis="xyz"[v], fps=fps, n_frames=n,
            session_excluded=bool(session_excluded), toy_tracking=toy_q, ferret_tracking=ferret_q)),
            fh, indent=2, default=str)
    pd.DataFrame([dict(**meta, **toy_q, **ferret_q, session_excluded=bool(session_excluded))]).to_csv(
        outdir / f"{stem}_toy_tracking_quality.csv", index=False)
    log(f"  looking epochs: {len(look_df)}   chases: {len(summary)}   "
        f"rejected: {len(rejected)}   [mode: {p.detection_mode}]   "
        f"(frames meeting approach criteria: {approach_mask.mean() * 100:.1f}%)")
    log(f"  -> {outdir}")
    return summary, frames_df, look_df


# --------------------------------------------------------------------------
# Inspect
# --------------------------------------------------------------------------
def inspect(folder: Path):
    folder = Path(folder)
    for f in sorted(folder.rglob("*")):
        if "chase_analysis" in f.parts:
            continue
        if f.suffix == ".parquet":
            df = pd.read_parquet(f)
            print(f"\n--- {f.relative_to(folder)}  shape={df.shape}")
            print("columns:", list(df.columns)[:40], "..." if df.shape[1] > 40 else "")
            print(df.head(3).to_string(max_cols=12))
        elif f.suffix == ".npy":
            a = np.load(f, allow_pickle=False)
            print(f"\n--- {f.relative_to(folder)}  shape={a.shape} dtype={a.dtype} "
                  f"first={a.ravel()[:3]} median_diff={np.median(np.diff(a.ravel()[:1000]))}")
        elif f.suffix == ".json" and f.stat().st_size < 10_000:
            print(f"\n--- {f.relative_to(folder)}")
            print(f.read_text()[:1500])
        elif f.name == "eye_data_quality.csv":
            print(f"\n--- {f.name}\n", pd.read_csv(f).head().to_string())


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect").add_argument("folder")
    run = sub.add_parser("run"); run.add_argument("folder"); run.add_argument("--outdir")
    bat = sub.add_parser("batch"); bat.add_argument("root")
    bat.add_argument("--pattern", default="session_*/full_recording/analyzable_output")
    bat.add_argument("--combined-out", help="also write all sessions concatenated into this folder")
    for sp in (run, bat):
        for name, fld in Params.__dataclass_fields__.items():
            flag = "--" + name.replace("_", "-")
            if name.endswith("_kps"):
                sp.add_argument(flag, nargs="+")
            elif fld.type in ("float", "Optional[float]"):
                sp.add_argument(flag, type=float)
            elif fld.type == "int":
                sp.add_argument(flag, type=int)
            else:
                sp.add_argument(flag)
        sp.add_argument("--config", help="JSON file of parameter overrides")
    return ap


def params_from_args(args) -> Params:
    p = Params()
    if getattr(args, "config", None):
        for k, v in json.load(open(args.config)).items():
            setattr(p, k, v)
    for k, fld in Params.__dataclass_fields__.items():
        v = getattr(args, k, None)
        if v is not None:
            if fld.type == "bool" and isinstance(v, str):
                v = v.strip().lower() in ("1", "true", "yes", "y")
            setattr(p, k, v)
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:  # no command-line arguments -> use the values at the top of this file
        folder = Path(SESSION_PATH)
        if not folder.exists():
            sys.exit(f"SESSION_PATH does not exist: {folder}\nEdit SESSION_PATH at the top of this script.")
        if MODE == "inspect":
            inspect(folder)
        else:
            analyze_session(folder, Params(), OUTPUT_DIR)
        return
    args = build_parser().parse_args(argv)
    if args.cmd == "inspect":
        inspect(args.folder)
        return
    p = params_from_args(args)
    if args.cmd == "run":
        analyze_session(Path(args.folder), p, args.outdir)
    else:
        folders = sorted(Path(args.root).glob(args.pattern))
        print(f"Found {len(folders)} sessions")
        all_s, all_f, all_l, failed = [], [], [], []
        for f in folders:
            try:
                s, fr, lk = analyze_session(f, p)
                all_s.append(s); all_f.append(fr); all_l.append(lk)
            except Exception as ex:  # keep going through the batch
                print(f"  !! FAILED: {ex}")
                failed.append((str(f), str(ex)))
        if args.combined_out:
            out = Path(args.combined_out); out.mkdir(parents=True, exist_ok=True)
            pd.concat(all_s).to_csv(out / "all_sessions_chase_summary.csv", index=False)
            pd.concat(all_f).to_csv(out / "all_sessions_chase_frames.csv", index=False)
            pd.concat(all_l).to_csv(out / "all_sessions_looking_epochs.csv", index=False)
        if failed:
            print("\nFailed sessions:"); [print("  ", f, "->", e) for f, e in failed]


if __name__ == "__main__":
    main()

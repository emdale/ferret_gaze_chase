#!/usr/bin/env python3
"""
chase_gaze_analysis.py — gaze analyses during chases, after Michaiel, Abe & Niell (2020)
==========================================================================================

Needs: the session's analyzable_output folder, plus chase_analysis/ from chase_epochs.py.

Everything is computed from WORLD-FRAME 3D GEOMETRY, so no sign conventions are assumed:
  head yaw        = horizontal direction of (nose - midpoint of left_eye/right_eye)   [skull_kinematics]
  gaze yaw (eye)  = horizontal direction of (gaze_target - eyeball_center)            [gaze_kinematics]
  eye-in-head     = gaze yaw - head yaw          (+ = leftward / counter-clockwise from above)
  cyclopean gaze  = circular mean of the two eyes' gaze yaw   (as in Michaiel: mean of both eyes + head)
  vergence        = right eye-in-head - left eye-in-head      (larger = more converged)
  azimuth to toy  = toy direction minus head yaw (head) or minus cyclopean gaze yaw (gaze)

Analyses
  A  Eye-head coupling: eye velocity vs head yaw velocity. Slope ~ -1 => eyes compensate head turns.
  B  Saccade-and-fixate: gaze shifts = |gaze velocity| > 180 deg/s (Michaiel's criterion);
     fixation durations, gaze-shift rate; chase vs non-chase.
  C  Is gaze aimed at the toy more accurately than the head?  (head vs gaze azimuth to toy)
  D  Do gaze shifts target the toy?  |gaze-to-toy angle| just before vs just after each shift.

Outputs -> <analyzable_output>/chase_analysis/gaze_analysis/
  <session>_gaze_frames.csv        every frame: angles, velocities, gaze-shift flag, chase flag
  <session>_gaze_shifts.csv        one row per gaze shift
  <session>_fixations.csv          one row per fixation (interval between gaze shifts)
  <session>_gaze_per_chase.csv     one row per chase: gain, shift rate, fixation duration, accuracy
  A_eye_head_coupling.png, B_saccade_and_fixate.png, C_head_vs_gaze_to_toy.png, D_gaze_shift_targeting.png
"""
from __future__ import annotations

import glob
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy import stats
from scipy.signal import savgol_filter

# ==========================================================================
# >>> CONFIG <<<
SESSION_PATH = "/path/to/analyzable_outputs/session_YYYY-MM-DD_ferret_ID_E00/full_recording/analyzable_output"

GAZE_SHIFT_THRESH_DEG_S = 180.0   # Michaiel et al. 2020
SHIFT_MERGE_GAP_FRAMES = 2        # merge supra-threshold runs separated by <= this many frames
ANGLE_SMOOTH_FRAMES = 5           # Savitzky-Golay window (frames) before differentiating angles
MIN_HEAD_SPEED_FOR_GAIN = 30.0    # deg/s; only frames with real head rotation enter the gain fit
TARGETING_WINDOW_FRAMES = 3       # frames averaged just before / just after each gaze shift
MIN_FIXATION_S = 0.0              # drop fixations shorter than this
VERTICAL_AXIS = "z"
# ==========================================================================

BLUE, ORANGE = "#257de0", "#f47230"          # chase, non-chase
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 130,
    "savefig.bbox": "tight",
})


# --------------------------------------------------------------------------
# loading (tidy layout: frame | timestamp(_s) | trajectory | component | value | units)
# --------------------------------------------------------------------------
def read_tidy(path: Path) -> pd.DataFrame:
    cols = ["frame", "trajectory", "component", "value"]
    df = pd.read_parquet(path, columns=cols) if path.suffix == ".parquet" else pd.read_csv(path, usecols=cols)
    df["trajectory"] = df["trajectory"].astype(str)
    df["component"] = df["component"].astype(str)
    return df


def load_roles(path: Path, roles: dict, n_frames=None):
    """roles = {role: [candidate trajectory names, ...]}. Uses the first candidate present in the file.
    Returns {role: (N, 3) array}. Raises a clear error listing the names that ARE in the file."""
    df = read_tidy(path)
    present = set(df.trajectory.unique())
    chosen = {}
    for role, cands in roles.items():
        hit = next((c for c in cands if c in present), None)
        if hit is None:
            raise ValueError(f"{path.name}: none of {cands} found. Trajectories in this file: "
                             f"{sorted(present)[:40]}")
        chosen[role] = hit
    got = load_tidy(path, list(chosen.values()), n_frames, df=df)
    return {role: got[name] for role, name in chosen.items()}


def find_file(folder: Path, names):
    """First match for any of `names` (glob patterns) anywhere under folder, shallowest first,
    ignoring this pipeline's own output folder."""
    for nm in names:
        hits = sorted((h for h in folder.rglob(nm) if "chase_analysis" not in h.relative_to(folder).parts),
                      key=lambda q: len(q.parts))
        if hits:
            return hits[0]
    return None


def data_file_listing(folder: Path, limit=60):
    files = sorted(str(q.relative_to(folder)) for q in folder.rglob("*")
                   if q.suffix in (".parquet", ".csv", ".npy") and "chase_analysis" not in q.relative_to(folder).parts)
    return "\n      ".join(files[:limit]) + ("\n      ..." if len(files) > limit else "")


def load_tidy(path: Path, trajectories, n_frames=None, df=None):
    """Return {trajectory: (N, k) array} with components in x,y,z order where present."""
    if df is None:
        df = read_tidy(path)
    df["component"] = df["component"].astype(str)
    df = df[df.trajectory.isin(trajectories)]
    missing = set(trajectories) - set(df.trajectory.unique())
    if missing:
        raise ValueError(f"{path.name}: trajectories not found: {sorted(missing)}")
    wide = df.pivot_table(index="frame", columns=["trajectory", "component"], values="value", aggfunc="first")
    if n_frames is not None:
        wide = wide.reindex(np.arange(n_frames))
    out = {}
    for tname in trajectories:
        sub = wide[tname]
        comps = [c for c in ("x", "y", "z") if c in sub.columns] or list(sub.columns)
        out[tname] = sub[comps].to_numpy(float)
    return out


def find_one(folder: Path, pattern: str) -> Path:
    hits = sorted(folder.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"No file matching {pattern} in {folder}")
    return hits[0]


# --------------------------------------------------------------------------
# angle helpers
# --------------------------------------------------------------------------
def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def yaw_of(vec, h):
    return np.degrees(np.arctan2(vec[:, h[1]], vec[:, h[0]]))


def circ_mean_deg(a, b):
    ra, rb = np.radians(a), np.radians(b)
    return np.degrees(np.arctan2(np.sin(ra) + np.sin(rb), np.cos(ra) + np.cos(rb)))


def angular_velocity(angle_deg, t, win):
    """Unwrap, smooth per valid segment, differentiate -> deg/s."""
    a = np.asarray(angle_deg, float)
    out = np.full_like(a, np.nan)
    valid = np.isfinite(a)
    edges = np.flatnonzero(np.diff(np.r_[0, valid.astype(int), 0]))
    for s, e in zip(edges[::2], edges[1::2]):
        if e - s < max(3, win):
            continue
        seg = np.degrees(np.unwrap(np.radians(a[s:e])))
        w = win if win % 2 else win + 1
        if w >= 5:
            seg = savgol_filter(seg, w, 2)
        out[s:e] = np.gradient(seg, t[s:e])
    return out


def runs(mask):
    m = np.r_[False, np.asarray(mask, bool), False]
    d = np.flatnonzero(np.diff(m.astype(int)))
    return list(zip(d[::2], d[1::2] - 1))


# --------------------------------------------------------------------------
# main computation
# --------------------------------------------------------------------------
def compute(folder: Path):
    folder = Path(folder)
    ca = folder / "chase_analysis"
    allf = find_one(ca, "*_all_frames.csv")
    stem = allf.name.replace("_all_frames.csv", "")
    frames_df = pd.read_csv(allf, usecols=["frame", "time_s", "chase", "chase_id", "is_looking"])
    n = len(frames_df)
    tsf = folder / "common_timestamps.npy"
    t = np.load(tsf).astype(float).ravel() if tsf.exists() else np.array([])
    if len(t) != n:
        t = frames_df.time_s.to_numpy(float)
    fps = 1.0 / np.nanmedian(np.diff(t))
    v = "xyz".index(VERTICAL_AXIS)
    h = [i for i in range(3) if i != v]
    print(f"\n=== {stem}   frames={n}  fps~{fps:.0f}")

    # --- skull: rigid-body keypoints if available, otherwise the triangulated trajectories
    skull_roles = {"nose": ["keypoint__nose", "nose"], "left_eye": ["keypoint__left_eye", "left_eye"],
                   "right_eye": ["keypoint__right_eye", "right_eye"]}
    sk = None
    for pats in (["skull_kinematics.parquet", "skull_kinematics.csv"],
                 ["skull_and_spine_trajectories_resampled.parquet", "skull_and_spine_trajectories_resampled.csv"]):
        f = find_file(folder, pats)
        if f is not None:
            try:
                sk = load_roles(f, skull_roles, n)
                print(f"  head from: {f.relative_to(folder)}")
                break
            except ValueError as ex:
                print(f"  ({f.name} unusable: {ex})")
    if sk is None:
        raise FileNotFoundError("No skull file with nose/left_eye/right_eye found. Data files here:\n      "
                                + data_file_listing(folder))
    sk = {"keypoint__" + k: v for k, v in sk.items()}
    # --- gaze, one file per eye
    gaze_roles = {"keypoint__eyeball_center": ["keypoint__eyeball_center", "eyeball_center"],
                  "keypoint__gaze_target": ["keypoint__gaze_target", "gaze_target"]}
    gz = {}
    for side in ("left", "right"):
        f = find_file(folder, [f"{side}_gaze_kinematics.parquet", f"{side}_gaze_kinematics.csv",
                               f"*{side}*gaze*kinematics*.parquet", f"*{side}*gaze*kinematics*.csv"])
        if f is None:
            raise FileNotFoundError(f"No {side}_gaze_kinematics file found anywhere in this session. "
                                    f"Data files here:\n      " + data_file_listing(folder))
        gz[side] = load_roles(f, gaze_roles, n)
        print(f"  {side} gaze from: {f.relative_to(folder)}")
    toy_file = find_file(folder, ["toy_trajectories_resampled.parquet", "toy_trajectories_resampled.csv"])
    if toy_file is None:
        raise FileNotFoundError("No toy_trajectories_resampled file found.")
    toy_raw = read_tidy(toy_file)
    toy_names = sorted(toy_raw.trajectory.unique())
    toy = load_tidy(toy_file, toy_names, n, df=toy_raw)
    toy_c = np.nanmean(np.stack([toy[k] for k in toy_names]), 0)

    # --- head
    eye_mid = (sk["keypoint__left_eye"] + sk["keypoint__right_eye"]) / 2
    head_vec = sk["keypoint__nose"] - eye_mid
    head_yaw = yaw_of(head_vec, h)
    head_pitch = np.degrees(np.arctan2(head_vec[:, v], np.linalg.norm(head_vec[:, h], axis=1)))
    # --- each eye's gaze in world, eye-in-head
    gaze_yaw = {s: yaw_of(gz[s]["keypoint__gaze_target"] - gz[s]["keypoint__eyeball_center"], h)
                for s in gz}
    eih = {s: wrap(gaze_yaw[s] - head_yaw) for s in gz}
    gaze_c = circ_mean_deg(gaze_yaw["left"], gaze_yaw["right"])
    eye_c = wrap(gaze_c - head_yaw)
    vergence = eih["right"] - eih["left"]
    # --- angles to toy (from midpoint between the eyeballs)
    eyeball_mid = (gz["left"]["keypoint__eyeball_center"] + gz["right"]["keypoint__eyeball_center"]) / 2
    toy_yaw = yaw_of(toy_c - eyeball_mid, h)
    head_az = wrap(toy_yaw - head_yaw)
    gaze_az = wrap(toy_yaw - gaze_c)

    # --- velocities
    head_vel = angular_velocity(head_yaw, t, ANGLE_SMOOTH_FRAMES)
    gaze_vel = angular_velocity(gaze_c, t, ANGLE_SMOOTH_FRAMES)
    eye_vel = angular_velocity(eye_c, t, ANGLE_SMOOTH_FRAMES)
    eye_vel_lr = {s: angular_velocity(eih[s], t, ANGLE_SMOOTH_FRAMES) for s in gz}

    # --- gaze shifts
    supra = np.abs(gaze_vel) > GAZE_SHIFT_THRESH_DEG_S
    shifts = []
    for s, e in runs(supra):
        if shifts and s - shifts[-1][1] - 1 <= SHIFT_MERGE_GAP_FRAMES:
            shifts[-1] = (shifts[-1][0], e)
        else:
            shifts.append((s, e))
    is_shift = np.zeros(n, bool)
    shift_id = np.full(n, -1)
    for i, (s, e) in enumerate(shifts):
        is_shift[s:e + 1] = True
        shift_id[s:e + 1] = i

    chase = frames_df.chase.to_numpy(bool)
    chase_id = frames_df.chase_id.to_numpy(int)
    w = TARGETING_WINDOW_FRAMES
    gs_rows = []
    for i, (s, e) in enumerate(shifts):
        b0, b1 = max(0, s - w), s            # before: frames [s-w, s)
        a0, a1 = e + 1, min(n, e + 1 + w)    # after:  frames (e, e+w]
        cid = chase_id[s] if chase[s] else -1
        gs_rows.append(dict(
            gaze_shift_id=i, onset_frame=int(frames_df.frame.iat[s]), end_frame=int(frames_df.frame.iat[e]),
            onset_time_s=t[s], duration_ms=(t[e] - t[s]) * 1000 + 1000 / fps,
            in_chase=bool(chase[s]), chase_id=cid,
            amplitude_deg=wrap(gaze_c[min(e + 1, n - 1)] - gaze_c[max(s - 1, 0)]),
            peak_gaze_vel_deg_s=np.nanmax(np.abs(gaze_vel[s:e + 1])),
            head_amplitude_deg=wrap(head_yaw[min(e + 1, n - 1)] - head_yaw[max(s - 1, 0)]),
            eye_amplitude_deg=wrap(eye_c[min(e + 1, n - 1)] - eye_c[max(s - 1, 0)]),
            gaze_to_toy_before_deg=np.nanmean(np.abs(gaze_az[b0:b1])) if b1 > b0 else np.nan,
            gaze_to_toy_after_deg=np.nanmean(np.abs(gaze_az[a0:a1])) if a1 > a0 else np.nan,
            head_to_toy_before_deg=np.nanmean(np.abs(head_az[b0:b1])) if b1 > b0 else np.nan,
            head_to_toy_after_deg=np.nanmean(np.abs(head_az[a0:a1])) if a1 > a0 else np.nan,
            toy_dist_cm=np.linalg.norm((toy_c - eyeball_mid)[s]) / 10.0))
    gs = pd.DataFrame(gs_rows)
    if len(gs):
        gs["gaze_to_toy_change_deg"] = gs.gaze_to_toy_after_deg - gs.gaze_to_toy_before_deg
        gs["moved_toward_toy"] = gs.gaze_to_toy_change_deg < 0

    # --- fixations = valid stretches between gaze shifts
    valid = np.isfinite(gaze_vel)
    fx_rows = []
    for s, e in runs(valid & ~is_shift):
        dur = t[e] - t[s] + 1 / fps
        if dur < MIN_FIXATION_S:
            continue
        # a fixation counts only if bounded by gaze shifts on both sides (not by tracking loss)
        bounded = s > 0 and e < n - 1 and is_shift[s - 1] and is_shift[e + 1]
        fx_rows.append(dict(start_frame=int(frames_df.frame.iat[s]), end_frame=int(frames_df.frame.iat[e]),
                            duration_s=dur, bounded_by_gaze_shifts=bounded,
                            frac_in_chase=float(chase[s:e + 1].mean()),
                            chase_id=int(np.bincount(chase_id[s:e + 1][chase_id[s:e + 1] >= 0]).argmax())
                            if (chase_id[s:e + 1] >= 0).any() else -1,
                            mean_abs_gaze_to_toy_deg=np.nanmean(np.abs(gaze_az[s:e + 1])),
                            gaze_drift_deg=wrap(gaze_c[e] - gaze_c[s]),
                            gaze_rms_deg=_rms_unwrapped(gaze_c[s:e + 1]),
                            head_rms_deg=_rms_unwrapped(head_yaw[s:e + 1]),
                            head_rotation_deg=wrap(head_yaw[e] - head_yaw[s])))
    fx = pd.DataFrame(fx_rows)

    pf = pd.DataFrame({
        "frame": frames_df.frame, "time_s": t, "chase": chase, "chase_id": chase_id,
        "head_yaw_deg": head_yaw, "gaze_yaw_cyclopean_deg": gaze_c,
        "gaze_yaw_left_deg": gaze_yaw["left"], "gaze_yaw_right_deg": gaze_yaw["right"],
        "eye_in_head_left_deg": eih["left"], "eye_in_head_right_deg": eih["right"],
        "eye_in_head_cyclopean_deg": eye_c, "vergence_deg": vergence,
        "head_yaw_vel_deg_s": head_vel, "gaze_yaw_vel_deg_s": gaze_vel, "eye_yaw_vel_deg_s": eye_vel,
        "eye_yaw_vel_left_deg_s": eye_vel_lr["left"], "eye_yaw_vel_right_deg_s": eye_vel_lr["right"],
        "head_azimuth_to_toy_deg": head_az, "gaze_azimuth_to_toy_deg": gaze_az,
        "head_pitch_deg": head_pitch,
        "is_gaze_shift": is_shift, "gaze_shift_id": shift_id,
    })
    return stem, ca, pf, gs, fx, fps


def gain_fit(head_v, eye_v):
    ok = np.isfinite(head_v) & np.isfinite(eye_v) & (np.abs(head_v) > MIN_HEAD_SPEED_FOR_GAIN)
    if ok.sum() < 10:
        return np.nan, np.nan, int(ok.sum())
    fit = stats.linregress(head_v[ok], eye_v[ok])
    return fit.slope, fit.rvalue ** 2, int(ok.sum())


def _rms_unwrapped(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return np.nan
    u = np.degrees(np.unwrap(np.radians(a)))
    return float(np.sqrt(np.mean((u - u.mean()) ** 2)))


def saccade_triggered(pf, gs, fps, window_s=0.5):
    """Michaiel Fig 5B: |head| and |gaze| angle to toy around each chase gaze-shift onset."""
    W = int(round(window_s * fps))
    lags = np.arange(-W, W + 1)
    fi = {f: i for i, f in enumerate(pf.frame.to_numpy())}
    ha = np.abs(pf.head_azimuth_to_toy_deg.to_numpy())
    ga = np.abs(pf.gaze_azimuth_to_toy_deg.to_numpy())
    cid = pf.chase_id.to_numpy()
    H, G = [], []
    if len(gs):
        for _, r in gs[gs.in_chase].iterrows():
            i = fi[r.onset_frame]
            idx = i + lags
            ok = (idx >= 0) & (idx < len(pf))
            hh = np.full(len(lags), np.nan); gg = np.full(len(lags), np.nan)
            same = np.zeros(len(lags), bool)
            same[ok] = cid[idx[ok]] == r.chase_id      # stay inside the same chase
            hh[same] = ha[idx[same]]; gg[same] = ga[idx[same]]
            H.append(hh); G.append(gg)
    H = np.array(H) if H else np.full((0, len(lags)), np.nan)
    G = np.array(G) if G else np.full((0, len(lags)), np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        n = np.sum(np.isfinite(H), 0)
        out = pd.DataFrame({
            "time_from_shift_onset_s": lags / fps,
            "head_abs_az_mean_deg": np.nanmean(H, 0), "head_abs_az_sem_deg": np.nanstd(H, 0) / np.sqrt(n),
            "gaze_abs_az_mean_deg": np.nanmean(G, 0), "gaze_abs_az_sem_deg": np.nanstd(G, 0) / np.sqrt(n),
            "n_shifts": n})
    return out


def tracking_xcorr(pf, fps, max_lag_s=0.5):
    """Michaiel Fig 5E-F: correlation of angle-to-toy at time t with the change in head (or gaze)
    direction at t+lag, within chases. A positive peak at a positive lag = the head/gaze turns
    toward where the toy was, after that delay."""
    L = int(round(max_lag_s * fps))
    lags = np.arange(-L, L + 1)
    rows = []
    groups = [g for _, g in pf[pf.chase].groupby("chase_id")]
    for lag in lags:
        rec = {"lag_s": lag / fps}
        for nm, xc, yc in [("head", "head_azimuth_to_toy_deg", "head_yaw_vel_deg_s"),
                           ("gaze", "gaze_azimuth_to_toy_deg", "gaze_yaw_vel_deg_s")]:
            xs, ys = [], []
            for g in groups:
                x, y = g[xc].to_numpy(), g[yc].to_numpy()
                if lag >= 0:
                    x, y = x[:len(x) - lag] if lag else x, y[lag:]
                else:
                    x, y = x[-lag:], y[:len(y) + lag]
                xs.append(x); ys.append(y)
            x = np.concatenate(xs) if xs else np.array([]); y = np.concatenate(ys) if ys else np.array([])
            ok = np.isfinite(x) & np.isfinite(y)
            rec[f"r_{nm}"] = stats.pearsonr(x[ok], y[ok])[0] if ok.sum() > 10 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0 else np.nan
            rec[f"n_{nm}"] = int(ok.sum())
        rows.append(rec)
    return pd.DataFrame(rows)


def xcorr_peak(xc, nm):
    d = xc[(xc.lag_s >= 0)].dropna(subset=[f"r_{nm}"])
    if d.empty:
        return np.nan, np.nan
    i = d[f"r_{nm}"].idxmax()
    return d.at[i, f"r_{nm}"], d.at[i, "lag_s"] * 1000


def per_chase(pf, gs, fx, fps):
    rows = []
    for cid, g in pf[pf.chase].groupby("chase_id"):
        comp = g[~g.is_gaze_shift]
        slope, r2, nfit = gain_fit(comp.head_yaw_vel_deg_s.to_numpy(), comp.eye_yaw_vel_deg_s.to_numpy())
        dur = len(g) / fps
        n_sh = (gs.chase_id == cid).sum() if len(gs) else 0
        f = fx[(fx.chase_id == cid) & fx.bounded_by_gaze_shifts] if len(fx) else fx
        rows.append(dict(chase_id=cid, duration_s=dur, n_gaze_shifts=n_sh,
                         gaze_shift_rate_hz=n_sh / dur if dur else np.nan,
                         median_fixation_s=f.duration_s.median() if len(f) else np.nan,
                         frac_time_in_gaze_shift=g.is_gaze_shift.mean(),
                         eye_head_gain=slope, eye_head_gain_r2=r2, n_frames_gain_fit=nfit,
                         median_abs_head_az_deg=np.nanmedian(np.abs(g.head_azimuth_to_toy_deg)),
                         median_abs_gaze_az_deg=np.nanmedian(np.abs(g.gaze_azimuth_to_toy_deg)),
                         mean_vergence_deg=np.nanmean(g.vergence_deg),
                         frac_gaze_valid=np.isfinite(g.gaze_yaw_vel_deg_s).mean()))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def fig_A(pf, out, stem):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    lim = 600
    bins = np.linspace(-lim, lim, 121)
    for ax, (lab, m, col) in zip(axs[:2], [("chase frames", pf.chase, BLUE),
                                           ("non-chase frames", ~pf.chase, ORANGE)]):
        d = pf[m]
        ok = np.isfinite(d.head_yaw_vel_deg_s) & np.isfinite(d.eye_yaw_vel_deg_s)
        if ok.sum() > 10:
            ax.hist2d(d.head_yaw_vel_deg_s[ok], d.eye_yaw_vel_deg_s[ok], bins=[bins, bins],
                      norm=LogNorm(), cmap="Blues" if col == BLUE else "Oranges")
        comp = d[~d.is_gaze_shift]
        slope, r2, nfit = gain_fit(comp.head_yaw_vel_deg_s.to_numpy(), comp.eye_yaw_vel_deg_s.to_numpy())
        x = np.array([-lim, lim])
        ax.plot(x, -x, color=TEXT_2, ls=":", lw=1.2, label="perfect compensation (slope −1)")
        if np.isfinite(slope):
            ax.plot(x, slope * x, color=TEXT, lw=1.5, label=f"fit, compensatory frames: {slope:.2f}")
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xlabel("head yaw velocity (deg/s)"); ax.set_ylabel("eye-in-head velocity (deg/s)")
        ax.set_title(f"{lab}   gain = {slope:.2f} (R² {r2:.2f}, n = {nfit})", loc="left", fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
    ax = axs[2]
    vb = np.linspace(-800, 800, 161)
    for lab, m, col in [("chase", pf.chase, BLUE), ("non-chase", ~pf.chase, ORANGE)]:
        for c, ls, nm in [("head_yaw_vel_deg_s", "-", "head"), ("gaze_yaw_vel_deg_s", "--", "gaze")]:
            y = pf.loc[m, c].dropna()
            if len(y):
                ax.hist(y, vb, density=True, histtype="step", color=col, ls=ls, lw=1.5, label=f"{nm}, {lab}")
    ax.axvline(GAZE_SHIFT_THRESH_DEG_S, color=TEXT_2, lw=0.8); ax.axvline(-GAZE_SHIFT_THRESH_DEG_S, color=TEXT_2, lw=0.8)
    ax.set_yscale("log"); ax.set_xlabel("yaw velocity (deg/s)"); ax.set_ylabel("probability density")
    ax.set_title("gaze is more stable than head if dashed is narrower", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    fig.suptitle(f"A. Eye–head coupling   {stem}", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "A_eye_head_coupling.png"); plt.close(fig)


def fig_B(pf, fx, gs, out, stem, fps):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    # example trace: the longest chase
    ax = axs[0]
    if pf.chase.any():
        cid = pf[pf.chase].chase_id.value_counts().idxmax()
        idx = np.flatnonzero(pf.chase_id.to_numpy() == cid)
        a, b = max(0, idx[0] - int(fps)), min(len(pf) - 1, idx[-1] + int(fps))
        d = pf.iloc[a:b + 1]
        tt = d.time_s - pf.time_s.iat[idx[0]]
        ax.plot(tt, np.degrees(np.unwrap(np.radians(d.head_yaw_deg))), color=TEXT_2, lw=1.2, label="head")
        ax.plot(tt, np.degrees(np.unwrap(np.radians(d.gaze_yaw_cyclopean_deg))), color=BLUE, lw=1.5, label="gaze")
        ax.plot(tt, d.eye_in_head_cyclopean_deg + np.nanmedian(np.degrees(np.unwrap(np.radians(d.head_yaw_deg)))),
                color=ORANGE, lw=1, label="eye-in-head (offset)")
        for s, e in runs(d.is_gaze_shift.to_numpy()):
            ax.axvspan(tt.iat[s], tt.iat[e], color=TEXT, alpha=0.12, lw=0)
        ax.axvspan(0, pf.time_s.iat[idx[-1]] - pf.time_s.iat[idx[0]], color=BLUE, alpha=0.06, lw=0)
        ax.set_xlabel("time from chase onset (s)"); ax.set_ylabel("yaw (deg)")
        ax.set_title(f"longest chase (#{cid}); grey bars = gaze shifts", loc="left", fontsize=9)
        ax.legend(fontsize=7)
    ax = axs[1]
    bins = np.linspace(0, 1.5, 31)
    if len(fx):
        f = fx[fx.bounded_by_gaze_shifts]
        for lab, m, col in [("chase", f.frac_in_chase > 0.5, BLUE), ("non-chase", f.frac_in_chase <= 0.5, ORANGE)]:
            y = f.loc[m, "duration_s"]
            if len(y):
                ax.hist(y.clip(upper=1.5), bins, density=True, histtype="step", lw=2, color=col,
                        label=f"{lab}: median {y.median() * 1000:.0f} ms (n={len(y)})")
    ax.set_xlabel("fixation duration (s)"); ax.set_ylabel("probability density")
    ax.set_title("Michaiel et al. report ~220 ms median in mice", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    ax = axs[2]
    dur_c = pf.chase.sum() / fps
    dur_n = (~pf.chase).sum() / fps
    n_c = gs.in_chase.sum() if len(gs) else 0
    n_n = (~gs.in_chase).sum() if len(gs) else 0
    rates = [n_c / dur_c if dur_c else 0, n_n / dur_n if dur_n else 0]
    ax.bar(["chase", "non-chase"], rates, color=[BLUE, ORANGE], width=0.5)
    for i, r in enumerate(rates):
        ax.annotate(f"{r:.2f}/s", (i, r), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_ylabel("gaze shifts per second")
    ax.set_title("gaze-shift rate", loc="left", fontsize=9)
    fig.suptitle(f"B. Saccade-and-fixate   {stem}", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "B_saccade_and_fixate.png"); plt.close(fig)


def fig_C(pf, out, stem):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    d = pf[pf.chase & ~pf.is_gaze_shift]
    bins = np.linspace(-90, 90, 61)
    ax = axs[0]
    for c, lab, col in [("head_azimuth_to_toy_deg", "head", TEXT_2), ("gaze_azimuth_to_toy_deg", "gaze", BLUE)]:
        y = d[c].dropna()
        if len(y):
            ax.hist(y.clip(-90, 90), bins, density=True, histtype="step", lw=2, color=col,
                    label=f"{lab}: median |angle| {np.median(np.abs(y)):.1f}°, SD {y.std():.1f}°")
    ax.axvline(0, color=TEXT, lw=0.8)
    ax.set_xlabel("angle between toy and head / gaze direction (deg)"); ax.set_ylabel("probability density")
    ax.set_title("during chases (gaze shifts excluded)", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    ax = axs[1]
    ok = d[["head_azimuth_to_toy_deg", "gaze_azimuth_to_toy_deg"]].dropna()
    if len(ok) > 10:
        ax.hist2d(ok.head_azimuth_to_toy_deg.clip(-90, 90), ok.gaze_azimuth_to_toy_deg.clip(-90, 90),
                  bins=[bins, bins], norm=LogNorm(), cmap="Blues")
        r = stats.pearsonr(ok.head_azimuth_to_toy_deg, ok.gaze_azimuth_to_toy_deg)[0]
        ax.set_title(f"head vs gaze angle to toy (r = {r:.2f})", loc="left", fontsize=9)
    ax.plot([-90, 90], [-90, 90], color=TEXT_2, ls=":")
    ax.set_xlabel("head angle to toy (deg)"); ax.set_ylabel("gaze angle to toy (deg)")
    fig.suptitle(f"C. Is gaze aimed at the toy better than the head?   {stem}", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "C_head_vs_gaze_to_toy.png"); plt.close(fig)


def fig_D(gs, out, stem):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    if len(gs) == 0:
        axs[0].text(0.5, 0.5, "no gaze shifts detected", ha="center", transform=axs[0].transAxes)
    else:
        for lab, m, col in [("outside chase", ~gs.in_chase, ORANGE), ("in chase", gs.in_chase, BLUE)]:
            d = gs[m].dropna(subset=["gaze_to_toy_before_deg", "gaze_to_toy_after_deg"])
            if len(d) == 0:
                continue
            axs[0].scatter(d.gaze_to_toy_before_deg, d.gaze_to_toy_after_deg, s=18, color=col, alpha=0.7,
                           edgecolor="white", linewidth=0.6, label=f"{lab} (n={len(d)})")
            txt = f"{(d.moved_toward_toy).mean():.0%} moved gaze toward toy"
            if len(d) >= 6:
                p = stats.wilcoxon(d.gaze_to_toy_before_deg, d.gaze_to_toy_after_deg).pvalue
                txt += f", Wilcoxon p = {p:.3g}"
            axs[1].hist(d.gaze_to_toy_change_deg.clip(-90, 90), np.linspace(-90, 90, 37), histtype="step",
                        lw=2, color=col, density=True, label=f"{lab}: {txt}")
        axs[0].plot([0, 180], [0, 180], color=TEXT_2, ls=":")
        axs[0].set_xlim(0, 180); axs[0].set_ylim(0, 180)
        axs[0].set_xlabel("|gaze-to-toy angle| before shift (deg)")
        axs[0].set_ylabel("|gaze-to-toy angle| after shift (deg)")
        axs[0].set_title("points below the dotted line = shift moved gaze onto the toy", loc="left", fontsize=9)
        axs[0].legend(fontsize=7)
        axs[1].axvline(0, color=TEXT, lw=0.8)
        axs[1].set_xlabel("change in |gaze-to-toy angle| (deg)   (negative = toward toy)")
        axs[1].set_ylabel("probability density")
        axs[1].legend(fontsize=7, loc="upper left")
        axs[1].set_title("Michaiel et al.: in mice, saccades did not target the prey", loc="left", fontsize=9)
    fig.suptitle(f"D. Do gaze shifts target the toy?   {stem}", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "D_gaze_shift_targeting.png"); plt.close(fig)


# --------------------------------------------------------------------------
def main(folder):
    stem, ca, pf, gs, fx, fps = compute(folder)
    out = ca / "gaze_analysis"
    out.mkdir(exist_ok=True)
    pc = per_chase(pf, gs, fx, fps)
    pf.to_csv(out / f"{stem}_gaze_frames.csv", index=False)
    gs.to_csv(out / f"{stem}_gaze_shifts.csv", index=False)
    fx.to_csv(out / f"{stem}_fixations.csv", index=False)
    pc.to_csv(out / f"{stem}_gaze_per_chase.csv", index=False)
    fig_A(pf, out, stem); fig_B(pf, fx, gs, out, stem, fps); fig_C(pf, out, stem); fig_D(gs, out, stem)

    comp = pf[~pf.is_gaze_shift]
    print(f"valid gaze frames          {np.isfinite(pf.gaze_yaw_vel_deg_s).mean():.1%}")
    for lab, m in [("chase", comp.chase), ("non-chase", ~comp.chase)]:
        s, r2, k = gain_fit(comp.loc[m, "head_yaw_vel_deg_s"].to_numpy(), comp.loc[m, "eye_yaw_vel_deg_s"].to_numpy())
        print(f"eye-head gain ({lab:<9})  {s:.2f}   (R² {r2:.2f}, {k} frames; -1 = full compensation)")
    print(f"gaze shifts                {len(gs)}  ({gs.in_chase.sum() if len(gs) else 0} during chases)")
    if len(fx):
        b = fx[fx.bounded_by_gaze_shifts]
        print(f"median fixation            {b.duration_s.median() * 1000:.0f} ms (n={len(b)})")
    if len(gs) and gs.in_chase.any():
        print(f"chase gaze shifts toward toy  {gs[gs.in_chase].moved_toward_toy.mean():.0%}")
    s, *_ = gain_fit(comp.head_yaw_vel_deg_s.to_numpy(), comp.eye_yaw_vel_deg_s.to_numpy())
    if np.isfinite(s) and s > 0:
        print("  ! eye-head gain is POSITIVE: eyes move WITH the head. Check that left/right gaze and "
              "skull keypoints are from the same world frame.")
    # one-row session summary (read by development_plots.py)
    row = {"session": stem}
    for lab, m in [("chase", comp.chase), ("nonchase", ~comp.chase)]:
        g, r2, k = gain_fit(comp.loc[m, "head_yaw_vel_deg_s"].to_numpy(), comp.loc[m, "eye_yaw_vel_deg_s"].to_numpy())
        row[f"eye_head_gain_{lab}"] = g
        row[f"eye_head_gain_r2_{lab}"] = r2
        dur = pf.chase.sum() / fps if lab == "chase" else (~pf.chase).sum() / fps
        nsh = (gs.in_chase if lab == "chase" else ~gs.in_chase).sum() if len(gs) else 0
        row[f"gaze_shift_rate_hz_{lab}"] = nsh / dur if dur else np.nan
        if len(fx):
            b = fx[fx.bounded_by_gaze_shifts]
            b = b[b.frac_in_chase > 0.5] if lab == "chase" else b[b.frac_in_chase <= 0.5]
            row[f"median_fixation_s_{lab}"] = b.duration_s.median() if len(b) else np.nan
        sel = pf.chase if lab == "chase" else ~pf.chase
        row[f"mean_vergence_deg_{lab}"] = np.nanmean(pf.loc[sel, "vergence_deg"])
    cf = pf[pf.chase & ~pf.is_gaze_shift]
    row["median_abs_head_az_chase_deg"] = np.nanmedian(np.abs(cf.head_azimuth_to_toy_deg)) if len(cf) else np.nan
    row["median_abs_gaze_az_chase_deg"] = np.nanmedian(np.abs(cf.gaze_azimuth_to_toy_deg)) if len(cf) else np.nan
    cg = gs[gs.in_chase].dropna(subset=["gaze_to_toy_change_deg"]) if len(gs) else gs
    row["n_gaze_shifts_chase"] = len(cg)
    row["frac_chase_shifts_toward_toy"] = cg.moved_toward_toy.mean() if len(cg) else np.nan
    row["frac_gaze_valid"] = float(np.isfinite(pf.gaze_yaw_vel_deg_s).mean())

    # --- Michaiel Fig 5B-D: saccade-triggered angle to toy, before vs after shifts
    st = saccade_triggered(pf, gs, fps)
    st.to_csv(out / f"{stem}_saccade_triggered_angle_to_toy.csv", index=False)
    if len(cg):
        row["median_gaze_to_toy_before_shift_deg"] = cg.gaze_to_toy_before_deg.median()
        row["median_gaze_to_toy_after_shift_deg"] = cg.gaze_to_toy_after_deg.median()
        row["median_head_to_toy_before_shift_deg"] = cg.head_to_toy_before_deg.median()
        row["median_head_to_toy_after_shift_deg"] = cg.head_to_toy_after_deg.median()
        # targeting index: how much closer to the toy gaze lands than the head points, after a shift
        row["saccade_targeting_index_deg"] = (cg.head_to_toy_after_deg - cg.gaze_to_toy_after_deg).median()
    # --- Michaiel Fig 5E-F: who tracks the toy, head or gaze, and with what delay
    xc = tracking_xcorr(pf, fps)
    xc.to_csv(out / f"{stem}_tracking_xcorr.csv", index=False)
    for nm in ("head", "gaze"):
        r, lag = xcorr_peak(xc, nm)
        row[f"tracking_xcorr_{nm}_peak_r"] = r
        row[f"tracking_xcorr_{nm}_peak_lag_ms"] = lag
    # --- Michaiel Fig 4E-F: gaze vs head stability within fixations
    if len(fx):
        b = fx[fx.bounded_by_gaze_shifts]
        for lab, m in [("chase", b.frac_in_chase > 0.5), ("nonchase", b.frac_in_chase <= 0.5)]:
            row[f"median_gaze_rms_deg_{lab}"] = b.loc[m, "gaze_rms_deg"].median()
            row[f"median_head_rms_deg_{lab}"] = b.loc[m, "head_rms_deg"].median()
            row[f"stabilization_ratio_{lab}"] = row[f"median_head_rms_deg_{lab}"] / row[f"median_gaze_rms_deg_{lab}"] \
                if row[f"median_gaze_rms_deg_{lab}"] else np.nan
    # --- Michaiel Fig 2: vergence and head pitch, chase vs non-chase
    for lab, m in [("chase", pf.chase), ("nonchase", ~pf.chase)]:
        d = pf.loc[m, ["vergence_deg", "head_pitch_deg"]].dropna()
        row[f"vergence_sd_deg_{lab}"] = d.vergence_deg.std() if len(d) else np.nan
        row[f"head_pitch_sd_deg_{lab}"] = d.head_pitch_deg.std() if len(d) else np.nan
        row[f"vergence_vs_pitch_slope_{lab}"] = stats.linregress(d.head_pitch_deg, d.vergence_deg).slope \
            if len(d) > 10 and d.head_pitch_deg.std() > 0 else np.nan
    pd.DataFrame([row]).to_csv(out / f"{stem}_gaze_session_summary.csv", index=False)
    print(f"-> {out}")
    return row, pc, gs, fx


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else SESSION_PATH)

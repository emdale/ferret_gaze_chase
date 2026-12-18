#!/usr/bin/env python3
"""
run_all_sessions.py — run the whole chase + gaze pipeline on many sessions, then compare them
=============================================================================================

Put this file in the same folder as:
    chase_epochs.py, chase_qc.py, chase_analyses.py, chase_gaze_analysis.py, development_plots.py

Edit CONFIG, then:   python run_all_sessions.py

For every session (per-session outputs, same as before, inside each session folder):
  1. chase detection       -> <session>/chase_analysis/
  2. QC plots              -> <session>/chase_analysis/qc/
  3. chase plots           -> <session>/chase_analysis/analyses/
  4. gaze analysis         -> <session>/chase_analysis/gaze_analysis/
Then across sessions:
  5. development comparison -> COMPARISON_DIR/

A session that fails at a step is reported and skipped; the rest keep going.
A log of what ran and what failed is written to COMPARISON_DIR/pipeline_log.csv.
"""
from __future__ import annotations

import glob
import shutil
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import chase_epochs            # noqa: E402
import chase_qc                # noqa: E402
import chase_analyses          # noqa: E402
import chase_gaze_analysis  # noqa: E402
import development_plots       # noqa: E402

# ==========================================================================
# >>> CONFIG <<<
DATA_ROOT = "/Users/emilydale/ferret_recordings"

# Which sessions: a glob pattern inside DATA_ROOT, or an explicit list of folder names/paths.
SESSIONS = "session_*"
# SESSIONS = ["session_YYYY-MM-DD_ferret_ID_E02", "session_YYYY-MM-DD_ferret_ID_E04"]

COMPARISON_DIR = DATA_ROOT + "/_development_comparison"

# Which steps to run. Turn a step off to reuse outputs that already exist
# (e.g. only RUN_DEVELOPMENT=True to remake comparison plots after editing them).
RUN_DETECTION = True
RUN_QC = True
RUN_CHASE_PLOTS = True
RUN_GAZE = True
RUN_DEVELOPMENT = True

SKIP_IF_DONE = False   # True: don't redo a step whose outputs already exist for that session

# When chase detection is re-run, the session's old chase_analysis folder is renamed to
# chase_analysis_previous (replacing any older one) so NOTHING from an earlier run survives.
# Your filled-in QC review sheets are in there too: copy them out before the next run if you need them.
FRESH_START_ON_DETECTION = True

AGE_COL = "E_age"                                 # x-axis of development plots: "E_age" or "P_age"
AGE_LABEL = "days after eye opening (E / EO in session name)"

# Detection parameters: anything from chase_epochs.Params can be overridden here, and the
# SAME values are used for every session (important for fair comparisons across ages).
PARAM_OVERRIDES = {
    # "detection_mode": "pursuit",            # or "hoy2016" for the original head-azimuth definition
    # "pursuit_min_dur_s": 1.0,
    # "pursuit_min_dur_if_captured_s": 1.0,   # let fast successful chases count
    # "pursuit_min_toy_path_cm": 10.0,        # only count chases where the toy was moving
    # "pursuit_deviation_thresh_deg": 45.0,
    # "pursuit_speed_thresh_cm_s": 5.0,
    # "pursuit_min_toy_displacement_cm": 0.0, # 0 = also count runs at a still toy
    # "pursuit_min_steering_r": 0.1,          # turn the steering test back on
    # "ferret_neck_tol_frac": 0.5,            # turn the neck check back on
    # "exclude_bad_toy_sessions": False,      # keep every session regardless of toy tracking
}
# ==========================================================================


def find_sessions():
    if isinstance(SESSIONS, str):
        folders = sorted(glob.glob(str(Path(DATA_ROOT) / SESSIONS)))
    else:
        folders = [str(p) if Path(p).is_absolute() else str(Path(DATA_ROOT) / p) for p in SESSIONS]
    folders = [Path(f) for f in folders if Path(f).is_dir() and not Path(f).name.startswith("_")]
    resolved = []
    for f in folders:
        d = resolve_data_folder(f)
        if d is None:
            print(f"  ! {f.name}: no {MARKER_FILE}.* found inside it (at any depth) -> skipped")
        else:
            resolved.append(d)
    return resolved


MARKER_FILE = "skull_and_spine_trajectories_resampled"


def resolve_data_folder(session_dir: Path):
    """The folder holding the pipeline output: the session folder itself, or a subfolder such as
    full_recording/analyzable_output. Picks the shallowest match."""
    if list(session_dir.glob(f"{MARKER_FILE}.*")):
        return session_dir
    hits = sorted(session_dir.rglob(f"{MARKER_FILE}.*"), key=lambda p: len(p.parts))
    hits = [h for h in hits if "chase_analysis" not in h.parts]
    return hits[0].parent if hits else None


def done(folder: Path, step: str) -> bool:
    ca = folder / "chase_analysis"
    return {
        "detection": bool(list(ca.glob("*_all_frames.csv"))),
        "qc": bool(list((ca / "qc").glob("*_qc_review_sheet.csv"))) if (ca / "qc").exists() else False,
        "chase_plots": (ca / "analyses" / "chase_descriptive_stats.csv").exists(),
        "gaze": bool(list((ca / "gaze_analysis").glob("*_gaze_session_summary.csv")))
        if (ca / "gaze_analysis").exists() else False,
    }[step]


def is_excluded(folder: Path):
    """True (plus reason) if chase detection excluded this session for poor toy tracking."""
    import json
    pj = list((folder / "chase_analysis").glob("*_chase_params.json"))
    if not pj:
        return False, ""
    res = json.load(open(pj[0])).get("resolved", {})
    return bool(res.get("session_excluded")), res.get("toy_tracking", {}).get("toy_tracking_problems", "")


def main():
    folders = find_sessions()
    if not folders:
        root = Path(DATA_ROOT)
        msg = [f"No sessions found for {SESSIONS!r} in {DATA_ROOT}"]
        if not root.exists():
            msg.append("  -> DATA_ROOT does not exist. Check spelling/capitals. Its parent contains:")
            parent = root.parent
            msg += [f"       {p.name}" for p in sorted(parent.iterdir())[:30]] if parent.exists() else \
                   [f"       (parent {parent} does not exist either)"]
        else:
            items = sorted(root.iterdir())
            msg.append(f"  -> DATA_ROOT exists and contains {len(items)} items, e.g.:")
            msg += [f"       {'[folder] ' if p.is_dir() else '[file]   '}{p.name}" for p in items[:30]]
            msg.append("  Edit SESSIONS (pattern or list) to match the folder names above.")
        sys.exit("\n".join(msg))
    print(f"Found {len(folders)} sessions:")
    for f in folders:
        print("   ", f.relative_to(DATA_ROOT) if str(f).startswith(str(DATA_ROOT)) else f)

    params = chase_epochs.Params()
    for k, v in PARAM_OVERRIDES.items():
        if not hasattr(params, k):
            sys.exit(f"Unknown parameter in PARAM_OVERRIDES: {k}")
        setattr(params, k, v)

    steps = [
        ("detection", RUN_DETECTION, lambda f: chase_epochs.analyze_session(f, params)),
        ("qc", RUN_QC, lambda f: chase_qc.main(f)),
        ("chase_plots", RUN_CHASE_PLOTS, lambda f: chase_analyses.session_plots(f)),
        ("gaze", RUN_GAZE, lambda f: chase_gaze_analysis.main(f)),
    ]
    log = []
    for i, f in enumerate(folders, 1):
        print(f"\n################ [{i}/{len(folders)}] {f.name}")
        if RUN_DETECTION and FRESH_START_ON_DETECTION and not (SKIP_IF_DONE and done(f, "detection")):
            ca, prev = f / "chase_analysis", f / "chase_analysis_previous"
            if ca.exists():
                if prev.exists():
                    shutil.rmtree(prev)
                ca.rename(prev)
                print(f"  previous results moved to {prev.name}/ (fresh start)")
        for name, on, fn in steps:
            if not on:
                continue
            if name in ("chase_plots", "gaze"):
                excl, why = is_excluded(f)
                if excl:
                    print(f"  {name}: skipped, session excluded for poor toy tracking ({why})")
                    log.append(dict(session=f.name, step=name, status="skipped (excluded: toy tracking)",
                                    seconds=0, error=why))
                    continue
            if SKIP_IF_DONE and done(f, name):
                print(f"  {name}: already done, skipping")
                log.append(dict(session=f.name, step=name, status="skipped (done)", seconds=0, error=""))
                continue
            t0 = time.time()
            try:
                fn(f)
                log.append(dict(session=f.name, step=name, status="ok", seconds=round(time.time() - t0, 1),
                                error=""))
            except SystemExit as ex:
                print(f"  !! {name} stopped: {ex}")
                log.append(dict(session=f.name, step=name, status="FAILED", seconds=round(time.time() - t0, 1),
                                error=str(ex)))
            except Exception as ex:
                print(f"  !! {name} FAILED: {ex}")
                traceback.print_exc(limit=2)
                log.append(dict(session=f.name, step=name, status="FAILED", seconds=round(time.time() - t0, 1),
                                error=f"{ex.__class__.__name__}: {ex}"))
                if name == "detection":   # later steps need detection output
                    break

    Path(COMPARISON_DIR).mkdir(parents=True, exist_ok=True)
    # why candidates were rejected, all sessions (to see which rule removes the most chases)
    import re as _re
    rej, kept = [], 0
    for f in folders:
        for hit in (f / "chase_analysis").glob("*_rejected_chases.csv"):
            if hit.stat().st_size > 2:
                r = pd.read_csv(hit)
                if "reject_reason" in r:
                    for why in r.reject_reason.dropna():
                        for part in str(why).split("; "):
                            rej.append(_re.sub(r"[-+]?\d*\.?\d+%?", "#", part).strip())
        for hit in (f / "chase_analysis").glob("*_chase_summary.csv"):
            if hit.stat().st_size > 2:
                kept += len(pd.read_csv(hit))
    if rej:
        tally = pd.Series(rej).value_counts().rename_axis("reason (numbers replaced by #)").reset_index(name="n_candidates")
        tally.to_csv(Path(COMPARISON_DIR) / "rejection_reasons_all_sessions.csv", index=False)
        print(f"\n################ chases kept: {kept}.  Why other candidates were rejected "
              f"(one candidate can fail several rules):")
        print(tally.to_string(index=False))

    # toy tracking quality, all sessions in one table (to see the spread and tune limits)
    q = []
    for f in folders:
        hit = list((f / "chase_analysis").glob("*_toy_tracking_quality.csv"))
        if hit:
            q.append(pd.read_csv(hit[0]))
    if q:
        q = pd.concat(q, ignore_index=True)
        q.to_csv(Path(COMPARISON_DIR) / "toy_tracking_quality_all_sessions.csv", index=False)
        print("\n################ toy tracking quality")
        cols = ["session", "toy_bad_frac", "toy_bad_detected_frac", "toy_missing_frac", "toy_unfilled_frac",
                "toy_bad_events_per_min", "session_excluded", "toy_tracking_problems"]
        print(q[[c for c in cols if c in q]].round(3).fillna("").to_string(index=False))
    if RUN_DEVELOPMENT:
        print("\n################ development comparison")
        development_plots.run(folders, COMPARISON_DIR, AGE_COL, AGE_LABEL)

    log = pd.DataFrame(log)
    log.to_csv(Path(COMPARISON_DIR) / "pipeline_log.csv", index=False)
    if len(log):
        failed = log[log.status == "FAILED"]
        print(f"\nSteps run: {len(log)},  failed: {len(failed)}")
        if len(failed):
            print(failed[["session", "step", "error"]].to_string(index=False))
    print(f"\nLog: {Path(COMPARISON_DIR) / 'pipeline_log.csv'}")


if __name__ == "__main__":
    main()

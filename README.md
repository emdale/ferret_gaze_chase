# Ferret chase + gaze pipeline

Detects chases of a magnet-dragged toy in freely moving developing ferrets, analyses gaze relative to
the toy during those chases (after Michaiel, Abe & Niell 2020, *eLife*), and compares everything
across development.

## Setup (with uv)

This project uses [uv](https://docs.astral.sh/uv/) to manage Python and the packages.

1. Install uv once (macOS/Linux): `curl -LsSf https://astral.sh/uv/install.sh | sh`
   (or `brew install uv`). Open a new terminal afterwards.
2. In this folder, create the environment: `uv sync`
   This makes a `.venv/` folder with Python 3.11 and the exact package versions in `uv.lock`.
3. Open `run_all_sessions.py` and set `DATA_ROOT` to the folder that contains your `session_*` folders
   (it ships as the placeholder `/path/to/analyzable_outputs`).
4. Run everything:

```bash
uv run python run_all_sessions.py
```

`uv run` always uses this project's environment, so there is nothing to activate.
In VS Code, choose the interpreter `.venv/bin/python` (Cmd+Shift+P → "Python: Select Interpreter")
to run scripts with the Run button.

Without uv: `pip install -r requirements.txt`, then `python run_all_sessions.py`.

The other scripts can also be run on their own. Each has its own path setting at the top
(`SESSION_PATH`, `SUMMARY_FILES` or `SESSIONS_GLOB`), or you can pass a folder on the command line.
When run through `run_all_sessions.py`, only `DATA_ROOT` matters.

---

## 1. How the scripts fit together

```
            run_all_sessions.py   (finds every session_* folder, runs each step, logs everything)
                     │
   for each session  ▼
   ┌──────────────────────────────────────────────────────────────────────────┐
   │ chase_epochs.py ──► chase_qc.py          (QC plots + review sheet)       │
   │        │        ──► chase_analyses.py    (speed / duration plots)        │
   │        └──────────► chase_gaze_analysis.py (Michaiel-style gaze analysis)│
   └──────────────────────────────────────────────────────────────────────────┘
                     │  all sessions
                     ▼
            development_plots.py  (gaze-to-toy measures vs age, stats)
```

| Script | What it does | Main outputs (inside each session's `.../analyzable_output/`) |
|---|---|---|
| **run_all_sessions.py** | Driver. Finds sessions, applies the same settings (`PARAM_OVERRIDES`) to all, runs each step, skips excluded sessions, starts each re-run fresh (old results → `chase_analysis_previous/`). | `_development_comparison/pipeline_log.csv`, `rejection_reasons_all_sessions.csv`, `toy_tracking_quality_all_sessions.csv` |
| **chase_epochs.py** | Cleans ferret + toy tracking, detects chase epochs, rejects candidates that fail any rule (with reasons), checks toy tracking quality. | `chase_analysis/`: `_chase_summary.csv` (1 row/chase), `_rejected_chases.csv` (1 row/rejected candidate + reason), `_all_frames.csv` (every frame, `chase` True/False + all criteria and bad-tracking flags), `_chase_frames.csv` (frames of each chase ± padding), `_looking_epochs.csv`, `_toy_tracking_quality.csv`, `_session_traces.parquet`, `_chase_params.json` |
| **chase_qc.py** | Plots to check detection by eye, plus a sheet for scoring against video. | `chase_analysis/qc/`: `_qc_overview.pdf` (60 s/page, signals + thresholds + criteria raster), `_qc_chases.pdf` (1 page/chase), `_qc_rejected_candidates.pdf` (1 page/rejected candidate, reason in red), `_qc_distributions.png` (thresholds + sensitivity), `_qc_review_sheet.csv` (REVIEW_ columns to fill in) |
| **chase_analyses.py** | Basic per-session chase plots. | `chase_analysis/analyses/`: mean-speed, peak-speed and duration histograms, peak speed vs distance closed / closest approach, `chase_descriptive_stats.csv` |
| **chase_gaze_analysis.py** | Michaiel et al. 2020 analyses: eye–head coupling, saccade-and-fixate, head vs gaze aim at toy, saccade targeting, tracking cross-correlation, gaze stabilization, vergence. | `chase_analysis/gaze_analysis/`: `_gaze_frames.csv`, `_gaze_shifts.csv`, `_fixations.csv`, `_gaze_per_chase.csv`, `_gaze_session_summary.csv`, `_saccade_triggered_angle_to_toy.csv`, `_tracking_xcorr.csv`, figures A–D |
| **development_plots.py** | Collects all sessions and plots gaze-to-toy measures against age (one line per ferret). Excluded sessions are left out and listed. | `_development_comparison/`: figures 1–5, `supplementary/`, `tables/` (`session_metrics.csv`, `all_gaze_shifts.csv`, `development_stats.csv`, `excluded_sessions.csv`), `README_how_to_read_these_figures.md` |

---

## 2. Specifications we decided on (as implemented)

All values are settings in `chase_epochs.Params` (top of `chase_epochs.py`) unless stated otherwise.
Override any of them for all sessions at once in `PARAM_OVERRIDES` in `run_all_sessions.py`.

### 2.1 Data and sessions
| Decision | Implementation |
|---|---|
| Input layout | Pipeline "tidy" files: `frame, timestamp, trajectory, component, value, units`; mm; ~120 fps; time from `common_timestamps.npy` |
| Session discovery | Every `session_*` folder in `DATA_ROOT`; data found directly inside or in a subfolder (e.g. `full_recording/analyzable_output`) |
| Age | Parsed from the folder name: `E02` and `EO2` both → 2 (assumed = days after eye opening); x-axis of all development plots |
| Vertical axis | Detected automatically (z in your data); all directions are measured in the horizontal plane |
| Keypoints | nose; **head centre = midpoint of left_eye/right_eye** (matches the skull reference frame: origin between the eyes, x-axis to the nose); **body = mean of spine_t1 + sacrum**; **toy = mean of toy_face, toy_top, toy_tail** |
| Same settings for every session | Required for fair comparison across ages (`PARAM_OVERRIDES`) |

### 2.2 Chase definition: `detection_mode = "pursuit"` (default)
Chosen instead of the Hoy et al. 2016 / Michaiel et al. 2020 head-azimuth definition because a head
sweeping past the toy produced false chases, and because selecting chases by head direction would
make head/gaze-to-toy analyses circular. **Chases are defined by the ferret's body moving toward the
toy; head and gaze are not used**, so they stay unbiased outcome measures. The original definition is
still available as `detection_mode = "hoy2016"`.

**Per frame** (body velocity smoothed over 0.2 s):

| Rule | Value | Setting |
|---|---|---|
| Body is moving | speed > **5 cm/s** (lowered from 10 for young ferrets) | `pursuit_speed_thresh_cm_s` |
| Moving toward the toy | angle between travel direction and direction to toy < **45°** | `pursuit_deviation_thresh_deg` |

**Forming candidates**

| Step | Value | Setting |
|---|---|---|
| Bridge short pauses/swerves | gaps < **0.5 s** | `pursuit_merge_gap_s` |
| Ignore tiny fragments | candidates shorter than 0.5 s are dropped before testing | (fixed) |
| Movement onset | walk back up to **1 s** while speed toward the toy > **2 cm/s** | `onset_lookback_s`, `pursuit_onset_toward_cm_s` |
| End | last frame meeting the per-frame rules, or **capture** (nose within **3 cm** of toy), whichever is first | `capture_dist_cm` |

**A candidate becomes a chase only if ALL of these pass** (otherwise it goes to `_rejected_chases.csv` with every reason it failed):

| Rule | Value | Setting |
|---|---|---|
| Duration | ≥ **1 s** (lowered from 2 s) | `pursuit_min_dur_s` |
| Mostly moving toward the toy | ≥ **60%** of frames pass the per-frame rules | `pursuit_min_frac_frames` |
| Efficiency | ≥ **0.6** of distance travelled was directed at the toy | `pursuit_min_efficiency` |
| Real travel | body path ≥ **20 cm** | `pursuit_min_path_cm` |
| Not a tangled path | straightness (net displacement / path length) ≥ **0.5** | `pursuit_min_straightness` |
| Head and body agree | both move toward the toy, in similar directions (cosine > 0.5) | `pursuit_head_body_agree` |
| The ferret did the closing | ferret's own movement ≥ **50%** of the distance closed (not the toy coming to it) | `pursuit_min_ferret_share_of_closing` |
| Heading at the toy on average | mean angle travel vs toy ≤ **30°** | `pursuit_max_mean_deviation_deg` |
| A real following event | toy gets ≥ **5 cm** from where it started (set 0 to also count runs at a still toy) | `pursuit_min_toy_displacement_cm` |
| Tracking OK | ≤ **10%** frames missing; ≤ **10%** frames with bad ferret tracking; ≤ **25%** frames with repaired toy tracking | `pursuit_max_missing_frac`, `pursuit_max_ferret_bad_frac`, `pursuit_max_toy_bad_frac` |

**Tried and switched off** (still available):

| Rule | Status | To turn on |
|---|---|---|
| Steering test (ferret turns toward the toy ~0.15 s after it is off-axis) | off; `steering_r` is still reported per chase | `pursuit_min_steering_r = 0.1` (or 0.2) |
| Minimum-duration exemption for chases ending in capture | off | `pursuit_min_dur_if_captured_s = 1.0` |
| Toy path length (sum of movement) | off (replaced by max displacement, which ignores jitter) | `pursuit_min_toy_path_cm` |
| Ferret moved ≥ 25% of the starting distance | only used in `hoy2016` mode | `min_progress_frac` |

### 2.3 Tracking clean-up (before detection)

**Ferret.** A frame is *bad* if any of these happen; bad frames ± **2** frames are blanked, gaps ≤ 0.1 s
are filled, longer gaps stay missing:

| Check | Value | Setting |
|---|---|---|
| Skull not rigid (nose and eyes only; ears off) | a distance changes by > max(**25%**, **4 mm**) from its session median, after a 5-frame running median | `ferret_rigid_tol_frac`, `ferret_rigid_tol_mm`, `ferret_rigid_smooth_frames`, `ferret_rigid_include_ears` |
| Head flip / keypoint swap | head direction jumps > **60° in one frame** | `ferret_max_head_jump_deg` |
| Jump | head or body > **400 cm/s**, or head > **3 cm** from its 0.25 s running median | `ferret_max_speed_cm_s`, `ferret_outlier_cm` |
| Neck length | off (the neck is flexible) | `ferret_neck_tol_frac` |

**Toy.** A magnet-dragged toy cannot teleport. A frame is *bad* if the toy moves > **200 cm/s** frame to
frame or sits > **5 cm** from its 0.25 s running median; bad frames ± **1** frame are blanked and filled
from good frames (up to 0.25 s).

| Session rule | Value | Setting |
|---|---|---|
| Exclude session | > **10%** of frames bad or missing (no chases; skipped by gaze + development steps; listed in `excluded_sessions.csv`) | `toy_max_bad_frac`, `exclude_bad_toy_sessions` |

### 2.4 Other per-session definitions
| Item | Definition |
|---|---|
| Looking epoch (descriptive only, not used for detection) | toy within **45°** of head direction for ≥ 0.1 s (gaps < 0.1 s bridged) |
| `chase` column in `_all_frames.csv` | True for frames inside an accepted chase |
| Pursuit-strategy measures per chase | mean deviation (≈0 = pure pursuit), line-of-sight rotation rate (≈0 while closing = interception / constant bearing), steering_r, ferret share of closing, straightness, toy displacement |
| Re-runs | old `chase_analysis/` is renamed `chase_analysis_previous/`; stale QC/plot files removed (copy filled-in review sheets out first) |

### 2.5 Gaze analysis (`chase_gaze_analysis.py`, after Michaiel et al. 2020)
All angles from world-frame 3D geometry, so no sign conventions are assumed.

| Measure | Definition |
|---|---|
| Head direction | eye midpoint → nose (skull_kinematics if present, else skull trajectories) |
| Gaze (each eye) | eyeball_center → gaze_target; **cyclopean gaze** = circular mean of both eyes |
| Eye-in-head | gaze − head (+ = leftward); **vergence** = right − left eye-in-head |
| Gaze shift (saccade) | \|gaze velocity\| > **180°/s** (Michaiel), runs ≤ 2 frames apart merged |
| Fixation | stretch between two gaze shifts |
| Eye–head gain | slope of eye velocity vs head yaw velocity, non-saccade frames with \|head\| > 30°/s (−1 = full compensation) |
| Saccade targeting | \|gaze-to-toy angle\| averaged over 3 frames before vs after each shift; targeting index = head error − gaze error after the shift |
| Tracking cross-correlation | angle-to-toy at t vs head (or gaze) yaw velocity at t + lag, ±0.5 s, within chases |
| Gaze stabilization | RMS of gaze and head direction within fixations; ratio head/gaze |

### 2.6 Development comparison (`development_plots.py`)
| Decision | Implementation |
|---|---|
| Focus | gaze relative to the toy; toy-controlled measures (toy speed, start distance, captures) removed |
| Figures | 1 who aims (head vs gaze), 2 saccades and the toy, 3 tracking the toy, 4 gaze stabilization, 5 binocular alignment; supplementary ferret-only chase behaviour |
| Plot style | one line per ferret, one marker per session, x = days after eye opening |
| Stats | Spearman across sessions; mixed model `measure ~ age + (1 | ferret)` (`statsmodels`) |

---

## 3. Tuning, in order of what to check first

1. Look at `rejection_reasons_all_sessions.csv`: the top reason is removing the most chases.
2. Check a few of those in `_qc_rejected_candidates.pdf` and the video before changing a value.
3. Look at `toy_tracking_quality_all_sessions.csv` before trusting session exclusion.
4. Put any change in `PARAM_OVERRIDES` so every session uses it, then re-run with all switches on.

Requirements: `numpy pandas scipy matplotlib pyarrow statsmodels` (pinned in `uv.lock`; also listed in `requirements.txt` for pip).

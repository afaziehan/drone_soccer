# Drone Soccer – Goal-Scoring Sequence and Flight-Trajectory Analysis

A Python project that takes a **drone-soccer match video** as input, finds every
goal automatically, reconstructs the **whole attacking sequence** of the scoring
drone (the "striker"), and answers the five questions of the analysis brief
(`drone-soccer.jpeg`):

| # | Question | What the program measures |
|---|----------|---------------------------|
| 1 | **Preparation** – where does the striker begin its attack? | start position, field zone (defensive third / midfield / attacking third), height relative to the goal, distance to goal |
| 2 | **Approach** – which direction and trajectory does it follow? | start of the final approach, duration, path length, straightness, turning, mean / max speed, approach direction |
| 3 | **Defensive interaction** – avoid, bypass or encounter defenders? | other drones within the pressure radius, closest distance, contact frames, defender between striker and goal → *encountered (contact) / bypassed defender / pressured, no contact / unopposed* |
| 4 | **Scoring attempt** – does it pass through the goal? | goal confirmed by the ring's own sensor light; entry direction and speed; closest pass to the hoop centre |
| 5 | **Outcome** – what distinguishes successful and unsuccessful attempts? | every approach into the goal zone is an *attempt*; goals vs misses are compared on the same features |

Results are written as **CSV tables**, **charts (PNG)**, a **Markdown report**,
and, for **every goal, a drone-tracking chart** of the attacking sequence.

**Dataset.** The 47 match videos in `inputs/` were recorded at the Drone Soccer Malaysia
Madani competition (Putrajaya, Malaysia, 4–6 April 2026) with a hand-held DJI Osmo Pocket 4
at 3× digital zoom (1920×1080, 28–30 fps), one video per match. The videos show identifiable
people and are available from the authors on reasonable request; they are not part of this
repository.

---

## 1. Background: the game

The full game rules are in [`Dron futbol en.pdf`](Dron%20futbol%20en.pdf) in this repository
(teams, drone specifications, playing field, game time, scoring and refereeing). The points that matter for
this analysis are summarised below.

* Two teams of 3 drones each (2 attackers + 1 defender), in a fully netted
  cage of 6 × 3 × 3 m.
* Drones are 20 cm spherical cages with LED lights.
* The goal is an **air ring 40 cm in diameter**, 2–2.5 m high.
* *"A goal is counted only if the drone completely passes through the goal
  ring. Goals are automatically recorded by a sensor system."*
* The venue of the analysed dataset deviates from the regulation cage: its netted field
  is 8 × 4 m, with the two rings on the centre line 6 m apart, 1 m from each end net
  (see `drone_soccer.jpeg` and *Field geometry and calibration* below).

The key observation in the footage: the goal ring is an LED hoop that glows
**white** and turns **red** for about 1–2 s when the sensor registers a goal.
That colour change is the ground truth this project uses for goals, so goals
are not guessed from trajectories.

---

## 2. Installation

Everything lives inside this folder. The conda environment is created with a
**local prefix** (`./drone_env`), so nothing is installed elsewhere.

```bash
cd drone_soccer
conda env create -p ./drone_env -f environment.yml      # one time
conda activate ./drone_env
```

(Without conda: `python -m venv .venv && .venv/bin/pip install -r requirements.txt`.)

Dependencies: Python 3.11, OpenCV, NumPy, SciPy, pandas, Matplotlib.

---

## 3. Usage

```bash
# full analysis of one match
python run_analysis.py match_31.mp4

# also write an annotated tracking video (rings, goal light, drone tracks)
python run_analysis.py match_31.mp4 --video-out

# re-run analysis / plots only, from the saved per-frame CSVs (seconds instead of minutes)
python run_analysis.py match_31.mp4 --reuse

# other options
python run_analysis.py match_32.mp4 --out results/m32 --window 6       # 6 s pre-goal window
python run_analysis.py match_33.mp4 --right-ring 690,280,62           # manual ring if auto-detection fails
python run_analysis.py match_32.mp4 --stab-ymax 0.6                  # stabilise on the static upper scene only
                                                                     # (foreground spectators fooled the stabiliser)
python run_analysis.py match_32.mp4 --reuse --verified-goals results/match_32/verified_goals.csv
                                                                     # keep only hand-verified goal events
python run_analysis.py match_31.mp4 --teams colour                     # try LED-colour team clustering
```

On this machine `match_31.mp4` (106 s, 1080p) takes about **3 minutes** for
the full run. Stabilisation is cached in `results/<match>/cache/`.

All tunable thresholds are in one place: `dsa/config.py`.

---

## 4. How it works: the processing pipeline

```
 match video
     │
     ▼
 ┌──────────────────────┐   ORB features + RANSAC homography of every frame
 │ 1  Stabilisation     │── onto one reference frame (the camera is hand-held)
 └──────────────────────┘   → camera-motion-free coordinates for everything below
     │
     ▼
 ┌──────────────────────┐   rings = hollow, elliptical, bright white/red LED blobs,
 │ 2  Goal-ring finder  │── clustered over ~300 sample frames
 └──────────────────────┘   + temporal-median background + map of fixed lights
     │
     ▼  (per frame)
 ┌──────────────────────┐   re-locate each hanging ring (they swing) and measure
 │ 3  Goal light        │── the share of RED pixels on the hoop
 └──────────────────────┘
 ┌──────────────────────┐   pixels that are LED-coloured AND differ from background
 │ 4  Drone detection   │── AND are not a fixed light/ring → blobs → drones
 └──────────────────────┘
 ┌──────────────────────┐   constant-velocity Kalman filter + Hungarian matching
 │ 5  Tracking          │── → drone tracks (id, x, y per frame)
 └──────────────────────┘
     │
     ▼
 ┌──────────────────────┐   hysteresis on the red share, blinking pulses merged
 │ 6  Goal events       │── → goal onset / end per ring
 └──────────────────────┘
 ┌──────────────────────┐   striker = drone closest to the hoop centre just before
 │ 7  Sequence analysis │── the light turns red; its path is followed back in time
 └──────────────────────┘   (track fragments re-linked); phases 1-4 + features
 ┌──────────────────────┐   any drone entering the goal zone while closing in =
 │ 8  Attempts          │── attempt; success = goal light by that drone
 └──────────────────────┘
     │
     ▼
 CSV tables · charts · per-goal tracking charts · report.md · annotated video
```

### Step details

**1 – Stabilisation (`dsa/stabilize.py`).** The phone camera moves, so each
frame (processed at half resolution) is matched to frame 0 with 4000 ORB
features, a ratio test and a RANSAC homography. If a frame has too few
inliers, the homography is chained through the previous frame. Every later
measurement uses these stabilised coordinates.

**2 – Goal rings (`dsa/rings.py`).** In sample frames, connected components of
bright white or red pixels are tested for being a hoop: elliptical fit,
plausible size, low fill ratio and a dark centre. Detections are clustered
over time, and the two strongest clusters become the left and right goals.

**3 – Goal light.** The rings hang from the roof and swing, so in every frame
the hoop is found again in a window around its anchor, using temporal
continuity. Each lit hoop pixel is labelled *red* (red hue, saturation ≥ 45,
so an over-exposed pink hoop still counts) or *white*. The per-frame signal is
`red_frac = red / (red + white)`. When the hoop merges with a background light
strip, only lit pixels inside a disc around its last position are used.

**4 – Drone detection (`dsa/detection.py`).** A drone pixel must be
*saturated & bright* (LED), *different from the temporal-median background*
(moving), and *outside the fixed-light mask* (LED poles, roof light bars, the
hoops). Pixels are closed into blobs, and fragments of one cage are merged.
Blobs are rejected if they are pure red (roof strips, a lit hoop), have no
LED hue (people), or lie mostly next to a fixed light (parallax residue of
the poles near the camera).

**5 – Tracking (`dsa/tracking.py`).** Kalman filter with state (x, y, vx, vy).
Detections are assigned with the Hungarian algorithm under a distance gate
that grows while a track coasts. Tracks that barely move are dropped (parked
drones, artefacts).

**6 – Goal events (`dsa/goals.py`).** 3-frame median smoothing, then
hysteresis (on ≥ 0.45, off < 0.25). Short gaps are bridged, blink pulses
less than 0.6 s apart are merged, and very short flashes are ignored.

**7 – Sequence analysis (`dsa/analysis.py`).** For each goal:

* **Striker:** the track that passes closest to the hoop centre in the 1.2 s
  before the light turns red.
* **Path:** followed back up to 5 s (but never before the previous goal).
  Broken track fragments are re-linked by position, timing gap and LED colour.
* **Phase markers** used in the charts:
  1. *Preparation:* start of the sequence
  2. *Approach start:* from here the distance to the goal keeps decreasing
  3. *Defensive interaction:* moment of closest approach of another drone
  4. *Scoring point:* closest pass through the hoop
* **Metric scale:** the hoop's diameter in pixels corresponds to 0.40 m.
* **Field zones:** thirds of the line between the two rings.
* **Defence classification:** during the final approach, using the pressure
  radius (3 hoop diameters ≈ 1.2 m) and the contact radius (0.6 diameters
  ≈ 0.24 m).

**8 – Attempts.** Any drone entering the goal zone (1.2 hoop diameters) while
moving towards the ring, outside a goal sequence, is an unsuccessful attempt.
The 16 goals are the successful attempts. Both use the same feature function,
so the comparison is fair.

---

## 5. Outputs (`results/<match>/`)

```
report.md                       summary with headline findings + all figures
reference_frame.jpg             the stabilised reference view
annotated_tracking.mp4          (with --video-out) rings, goal light, tracks
data/
  goal_events.csv               goal light on/off per goal (frame, time, duration)
  goal_sequences.csv            one row per goal – all five-stage features
  goal_sequence_paths.csv       per-frame striker / other-drone positions of every sequence
  scoring_attempts.csv          all attempts (goals + misses) with features
  drone_tracks.csv              all drone tracks (raw + coasted points)
  drone_detections.csv          raw per-frame detections
  ring_state_per_frame.csv      ring position and red share per frame
  track_colours_teams.csv       LED colour signature per track
  video_meta.json               fps, size, ring geometry, stabilisation quality
plots/
  01_goal_timeline.png          goal-light signal per ring, cumulative goals, misses
  02_goals_table.png            summary table of all goal sequences
  03_attack_origins.png         where attacks begin (Preparation)
  04_sequence_categories.png    start zone, defensive interaction, entry direction
  05_success_vs_failure.png     goals vs misses (Outcome)
  06_all_goal_paths.png         striker paths of every goal (small multiples)
  07_drone_occupancy.png        heat map of where drones fly
  goals/goal_NN.png             ★ drone-tracking chart for every goal
```

Each **`goals/goal_NN.png`** has four panels:
(a) striker path on the stabilised video frame, coloured by time to goal, with
phase markers 1–4 and the defenders' paths in red;
(b) a schematic in the style of the analysis brief (blue phase markers, red
defenders at the interaction moment, green dashed trajectory, yellow goal);
(c) striker-to-goal and striker-to-nearest-drone distance over time;
(d) the written answers to questions 1–5.

Colours mean the same thing in every chart: **blue = striker**,
**red = defenders / other drones**, **yellow = goal ring**,
**orange = unsuccessful attempt**.

---

## 6. Results for `match_31.mp4`

* **16 goals in 106 s**, all on the **right** ring (one every 6.6 s). The left
  ring never showed the goal light in this video.
* **34 scoring attempts**, 16 successful (**47 % conversion**).
* **Preparation:** attacks start in the attacking third (7) or midfield (6),
  mostly **below** goal height (10/16), then climb to the hoop.
* **Approach:** short. Median 1.4 s at about 1.0 m/s. Most entries are
  **from the left, flying rightwards** (10/16), i.e. straight down the field
  towards the goal.
* **Defensive interaction:** bypassed defender 7, contact 5, unopposed 3,
  pressured without contact 1.
* **Outcome:** the clearest difference between goals and misses is
  **accuracy at the hoop**. Goals pass a median of **4 cm** from the hoop centre,
  misses **21 cm**. Goals also enter faster (1.33 vs 0.99 m/s) and with fewer
  drones in the pressure zone. Approach speed and path straightness barely
  differ.

---

## 7. Limitations

* **Single side-view camera:** depth across the pitch is not observable.
  Distances between drones are *projected*, so they can under-estimate
  separation; "contact" means overlapping in the image within 0.24 m.
* **Metric scale** comes from the hoop and is exact only at the goal's depth.
  Speeds are approximate.
* **Teams:** every drone carries the same blue LED band with red/green
  navigation lights, whose visible mix changes with orientation. Team identity
  therefore cannot be read reliably from colour. By default every non-striker
  drone near the striker counts as a potential defender. `--teams colour`
  enables experimental LED-colour clustering.
* **Tracking** breaks when drones overlap, fly in front of the LED poles, or
  are hidden (e.g. a spectator stands in front of the camera from ~95 s on).
  The striker path is re-linked over short gaps, but a wrong link is possible
  in crowded moments.
* **Goal detection** relies on the ring's red sensor light. It is robust here
  (16/16 goals match a manual frame-by-frame check), but other venues may use
  a different light colour (adjust `ring_masks` in `dsa/rings.py`).

---

## 8. Code layout

```
run_analysis.py      command-line entry point
environment.yml      conda environment (python 3.11 + opencv, numpy, scipy, pandas, matplotlib)
requirements.txt     pip alternative
dsa/
  config.py          all parameters
  stabilize.py       ORB/RANSAC camera stabilisation
  rings.py           goal-ring localisation + goal-light measurement
  detection.py       background model, fixed-light mask, drone detection
  tracking.py        Kalman + Hungarian multi-drone tracker
  pipeline.py        video → per-frame data (rings, detections, tracks), annotated video
  goals.py           goal events from the goal-light signal
  analysis.py        striker path reconstruction, five-stage features, attempts
  plots.py           all charts incl. the per-goal tracking charts
  flight.py          RO1-RO3: trajectory reconstruction, flight metrics, primitives, patterns
  plots_flight.py    RO1-RO3 charts (plots 08-15)
  report.py          Markdown report (goal sections + RO1-RO3 sections)
tools/
  run_all.py         batch run of all inputs + cross-match comparison
  compare_matches.py cross-match comparison (RO2/RO3)
```

## Verifying goals by eye (`tools/`)

The ring-light detector also fires when a red drone cage passes in front of a
white hoop, so every match is checked visually before reporting:

```bash
python tools/ring_coverage.py match_33          # angular red coverage + refined onset per candidate
python tools/verify_goals.py match_33           # contact sheets -> results/match_33/verify/sheet_*.jpg
python tools/verify_goals.py match_33 0 5 36    # dense 12-frame strips for unclear events
# write results/match_33/verified_goals.csv  (ring,onset_frame,end_frame[,note])
python run_analysis.py inputs/match_33.mp4 --reuse --verified-goals results/match_33/verified_goals.csv
```

---

## 9. Research objectives: flight trajectories and performance (`dsa/flight.py`)

Every run now also analyses **all flights of all drones**, not only the goal sequences:

| Objective | What the pipeline does | Main outputs |
|---|---|---|
| **RO1** Extract and reconstruct flight trajectories | Tracker fragments are linked into continuous flights by a global end→start assignment (constant-velocity prediction, time gap, LED colour). Gaps ≤ 0.5 s are interpolated. Flights are split at physically impossible jumps (> 8 m/s between measurements, i.e. identity swaps). The pipeline then applies a 5-frame running median and a Savitzky-Golay fit, which gives position, velocity, acceleration, jerk, heading, turn rate and curvature. Positions are converted to **metric field coordinates**: X = along the field from the left ring, Z = height relative to the rings. A pinhole camera is calibrated per match from the 40 cm rings and their 6 m separation, and each viewing ray is intersected with the field's centre plane and kept inside the 8 × 4 m footprint | `data/trajectories.csv`, plots 08–10 |
| **RO2** Quantify flight performance | Per flight: speed (mean / p95 / max, CV), acceleration, braking, RMS jerk, path efficiency, straightness, turn rate, direction reversals, altitude control (height SD, climb/descent rates), field use, hover share, **hover drift**, **positional jitter**, smoothness (**SPARC**, **log dimensionless jerk**). Composite **agility index** (peak speed, acceleration, turn rate) and **control index** (smoothness, −jitter, −hover drift, efficiency). Flights are tagged goal-scoring / attempt without goal / other | `data/flight_metrics.csv`, plots 11–12 |
| **RO3** Identify movement patterns and control variation | Per-frame **movement primitives** (hover, cruise, sprint, climb, descend, turn) → segments, time budget, **transition matrix**. 1.5 s windows are clustered into **movement patterns**: hover windows form P0, and the moving windows are clustered by k-means on speed-normalised shape features, with k chosen by silhouette. **Control variation**: between-flight CV, Spearman trend over match time, and Kruskal-Wallis by flight role. Across matches: `tools/compare_matches.py` | `data/movement_segments.csv`, `primitive_transitions.csv`, `movement_windows.csv`, `movement_patterns.csv`, `control_variation.csv`, plots 13–15, `<root>/cross_match/` |

```bash
python run_analysis.py inputs/match_33.mp4 --reuse --verified-goals results/match_33/verified_goals.csv
python run_analysis.py inputs/match_33.mp4 --reuse --ring-separation 6.0   # ring centre distance (default 6 m; 0 = uncalibrated)
python tools/run_all.py --out results_ro --jobs 4      # every video in inputs/ + cross-match comparison
python tools/compare_matches.py results_ro             # cross-match comparison only
```

All parameters are in the RO1 / RO2-RO3 blocks of `dsa/config.py`.

**Field geometry and calibration.** The field is an 8 × 4 m net with the rings on its centre line, 1 m from each end and 6 m apart (`ring_separation_m`, `goal_inset_m` and `field_width_m` in `dsa/config.py`). The 40 cm ring diameter gives each ring's distance as f/s. The known 6 m separation then fixes the focal length f, which is solved in 46 of 47 matches; the median is used as a fallback when the rings look the same size. The calibration recovers the 3× digital zoom used for recording (about 26° horizontal field of view). The camera stood 8–13 m from the rings and looked only about 21° off the field axis. Most of the ring-to-ring distance therefore lies in depth. A single camera cannot tell how far across the 4 m width a drone is, so the along-field position of an off-centre drone is uncertain by about ±3 m, while heights are well determined. `flight_summary.json` reports `focal_px`, the camera distances, `view_angle_deg`, `share_constrained` (points the footprint had to hold inside the field), `x_uncertainty_median_m`, and a size check (`size_ratio_median` ≈ 1 means the drone blobs match a 20 cm cage at the reconstructed distance). The earlier uncalibrated model is still available with `--ring-separation 0`. Its per-flight metrics are in `results_ro/cross_match/flight_metrics_all_uncalibrated.csv` (rankings agree, Spearman ρ 0.63–0.98).


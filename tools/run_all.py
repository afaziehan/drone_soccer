#!/usr/bin/env python
"""Run the full pipeline (goal sequences + RO1-RO3 flight analysis) on every video in inputs/.

    python tools/run_all.py [--out results_ro] [--jobs 4] [matches ...]

* Matches already processed in results/<match>/ (per-frame CSVs exist) are not
  re-processed from video: their per-frame data, reference frame and verified
  goal list are copied to the new folder and analysed with --reuse.
* Other matches are processed from video with --stab-ymax 0.6 (foreground
  spectators are in the footage at this venue) and auto-detected rings. Their goals
  are NOT hand-verified: check <out>/<match>/reference_frame.jpg and the goal
  events as described in README (tools/ring_coverage.py, tools/verify_goals.py).
* Afterwards tools/compare_matches.py writes <out>/cross_match/.
"""
import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

# per-match settings established while verifying goals (see README / project notes)
SETTINGS = {
    "match_31": [],
    "match_32": ["--stab-ymax", "0.6"],
    "match_33": ["--stab-ymax", "0.6", "--left-ring", "150,310,100", "--right-ring", "680,327,62"],
    "match_34": ["--stab-ymax", "0.6", "--left-ring", "117,315,100", "--right-ring", "695,333,62"],
    "match_35": ["--stab-ymax", "0.6", "--left-ring", "125,311,100", "--right-ring", "657,343,71"],
    "match_36": ["--stab-ymax", "0.6", "--left-ring", "125,292,100", "--right-ring", "673,325,62"],
    "match_37": ["--stab-ymax", "0.6", "--left-ring", "169,311,100", "--right-ring", "684,325,63"],
    "match_38": ["--stab-ymax", "0.6", "--left-ring", "136,349,100", "--right-ring", "662,353,60"],
    "match_39": ["--stab-ymax", "0.6"],
    "match_40": ["--stab-ymax", "0.6", "--left-ring", "234,324,100", "--right-ring", "711,323,62"],
    # manual rings set from the reference frames after the first batch (auto-detection failed)
    "match_42": ["--stab-ymax", "0.6", "--left-ring", "210,305,95", "--right-ring", "652,305,65"],
    "match_43": ["--stab-ymax", "0.6", "--left-ring", "150,300,105", "--right-ring", "635,312,60"],
    "match_44": ["--stab-ymax", "0.6", "--left-ring", "188,290,105", "--right-ring", "689,290,62"],
    "match_50": ["--stab-ymax", "0.6", "--left-ring", "245,327,105", "--right-ring", "700,337,65"],
    "match_60": ["--stab-ymax", "0.6", "--left-ring", "213,320,110", "--right-ring", "712,351,62"],
    "match_65": ["--stab-ymax", "0.6", "--left-ring", "182,265,120", "--right-ring", "708,319,60"],
    "match_67": ["--stab-ymax", "0.6", "--left-ring", "188,307,115", "--right-ring", "657,339,60"],
    "match_81": ["--stab-ymax", "0.6", "--left-ring", "148,300,105", "--right-ring", "622,325,56"],
}
DEFAULT = ["--stab-ymax", "0.6"]
RAW = ["video_meta.json", "ring_state_per_frame.csv", "drone_detections.csv", "drone_tracks.csv"]


def run_one(video, out_root, extra):
    m = video.stem
    out = out_root / m
    out.mkdir(parents=True, exist_ok=True)
    old = ROOT / "results" / m
    args = [PY, str(ROOT / "run_analysis.py"), str(video), "--out", str(out)] + SETTINGS.get(m, DEFAULT) + extra
    if all((old / "data" / f).exists() for f in RAW) and (old / "reference_frame.jpg").exists():
        (out / "data").mkdir(exist_ok=True)
        for f in RAW:
            shutil.copy2(old / "data" / f, out / "data" / f)
        shutil.copy2(old / "reference_frame.jpg", out / "reference_frame.jpg")
        args.append("--reuse")
        mode = "reuse"
    else:
        mode = "video"
    if (old / "verified_goals.csv").exists():
        shutil.copy2(old / "verified_goals.csv", out / "verified_goals.csv")
    if (out / "verified_goals.csv").exists():
        args += ["--verified-goals", str(out / "verified_goals.csv")]
    with open(out / "run.log", "w") as log:
        r = subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    status = "ok" if r.returncode == 0 else f"FAILED ({r.returncode})"
    print(f"{m}: {mode} -> {status}", flush=True)
    return m, mode, status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("matches", nargs="*", help="match names (default: all videos in inputs/)")
    ap.add_argument("--out", default="results_ro")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--extra", default="", help="extra arguments for run_analysis.py, e.g. '--ring-separation 5'")
    a = ap.parse_args()
    out_root = ROOT / a.out
    vids = sorted((ROOT / "inputs").glob("match_*.mp4"), key=lambda p: int(p.stem.split("_")[1]))
    if a.matches:
        vids = [v for v in vids if v.stem in a.matches]
    # already-processed matches are quick; do them first
    vids.sort(key=lambda v: not (ROOT / "results" / v.stem / "data" / "drone_tracks.csv").exists())
    print(f"{len(vids)} matches -> {out_root}  ({a.jobs} parallel jobs)", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda v: run_one(v, out_root, a.extra.split()), vids))
    failed = [m for m, _, s in res if s != "ok"]
    print(f"finished: {len(res) - len(failed)} ok, {len(failed)} failed {failed}", flush=True)
    subprocess.run([PY, str(ROOT / "tools" / "compare_matches.py"), str(out_root)], cwd=ROOT)


if __name__ == "__main__":
    main()

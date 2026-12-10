#!/usr/bin/env python3
"""
rerun_02_04_05.py - rerun 02 (spatial QC), 04 (export) and 05 (plots) on every recording.

03 (histology ROI overlay) is NOT rerun: it is interactive, and the ROI it assigns by depth uses the
Phy cluster ids, which the bug did not affect. The ROI labels are kept.

Sessions: every row of Mouse_Bible.xlsx (sheet 'ephys_data') whose results_<conditions>/phy_output
exists. For each session the script:
  1. checks the backup was made (backup_before_rerun.py): results_<conditions>/label_backups/ exists
     and no analysis_python_<ROI>/ folder is left -> otherwise the session is SKIPPED
  2. writes mouse_id / day / experiment / recording (and ROI for 05) into configs/config.yaml
  3. runs 02_run_analysis.py, then 04_ephys_analysis.py, then the 05 plot script once per ROI that 04
     exported (VPM and/or POm). A failed step stops that session; the next session continues.
The original config.yaml is restored at the end, also after an error or Ctrl+C.

Default is a DRY RUN (lists the sessions and what would run). Add --run to do it.
Per-session output goes to rerun_logs/<mouse>_d<day>.log; a summary CSV to rerun_logs/summary_<time>.csv.

Usage (from the folder with the 0x_*.py scripts, spike_pipeline environment active):
  python rerun_02_04_05.py                          # dry run: which sessions, which steps
  python rerun_02_04_05.py --run                    # everything
  python rerun_02_04_05.py --run --mice kl10 kl22   # only these mice
  python rerun_02_04_05.py --run --steps 04 05      # e.g. if 02 is already done
Options: --plot-script (default 05_plot_ephys_update.py)   --config PATH
"""
import argparse
import csv
import datetime
import os
import re
import shutil
import subprocess
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROIS = ("VPM", "POm")
STEP_SCRIPT = {"02": "02_run_analysis.py", "04": "04_ephys_analysis.py"}


def read_user(config_path):
    m = re.search(r"^user:\s*['\"]?([^'\"\s#]+)", open(config_path).read(), re.M)
    if not m:
        sys.exit(f"No 'user:' line in {config_path}")
    return m.group(1)


def set_config(config_path, original, **values):
    """Write `original` with the given top-level keys replaced (added if missing). Comments are kept."""
    text = original
    for key, val in values.items():
        line = f"{key}: {val}"
        pattern = re.compile(rf"^{key}:.*$", re.M)
        text = pattern.sub(line, text, count=1) if pattern.search(text) else text.rstrip("\n") + f"\n{line}\n"
    with open(config_path, "w") as fh:
        fh.write(text)


def sessions_from_bible(data_root, user):
    bible = os.path.join(data_root, "Mouse_Bible.xlsx")
    df = pd.read_excel(bible, sheet_name="ephys_data")
    out = []
    for _, r in df.iterrows():
        if pd.isna(r.get("mouse_id")) or pd.isna(r.get("day")) or pd.isna(r.get("conditions")):
            continue
        mouse, cond = str(r["mouse_id"]).strip(), str(r["conditions"]).strip()
        try:   # Mouse_Bible sometimes has text here (e.g. 'no recording'): report, don't guess
            day, exp, rec = int(r["day"]), int(r["experiment"]), int(r["recording"])
        except (TypeError, ValueError):
            print(f"  Mouse_Bible row {mouse}: day/experiment/recording not a number "
                  f"({r.get('day')!r}, {r.get('experiment')!r}, {r.get('recording')!r}) -> not run")
            continue
        res = os.path.join(data_root, mouse, f"day_{day}", f"results_{cond}")
        if not os.path.isfile(os.path.join(res, "phy_output", "cluster_group.tsv")):
            continue
        out.append(dict(mouse=mouse, day=day, conditions=cond, results=res,
                        day_dir=os.path.dirname(res), experiment=exp, recording=rec))
    return out


def backup_ok(s):
    """The backup script must have run: labels backed up and old export folders renamed."""
    if not os.path.isdir(os.path.join(s["results"], "label_backups")):
        return False, "no label_backups/ in results folder (run backup_before_rerun.py first)"
    left = [f"analysis_python_{r}" for r in ROIS if os.path.isdir(os.path.join(s["day_dir"], f"analysis_python_{r}"))]
    if left:
        return False, f"old export still in place: {', '.join(left)} (run backup_before_rerun.py first)"
    return True, ""


def run_step(cmd_script, log_fh):
    t0 = time.time()
    log_fh.write(f"\n{'=' * 70}\n$ python {cmd_script}   ({datetime.datetime.now():%H:%M:%S})\n{'=' * 70}\n")
    log_fh.flush()
    p = subprocess.run([sys.executable, cmd_script], cwd=HERE, stdout=log_fh, stderr=subprocess.STDOUT,
                       env={**os.environ, "MPLBACKEND": "Agg"})   # no plot windows
    return p.returncode, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(HERE), "configs", "config.yaml"),
                    help="config the 0x scripts read (default: ../configs/config.yaml, as they compute it)")
    ap.add_argument("--steps", nargs="+", default=["02", "04", "05"], choices=["02", "04", "05"])
    ap.add_argument("--plot-script", default="05_plot_ephys_update.py")
    ap.add_argument("--mice", nargs="*")
    ap.add_argument("--run", action="store_true", help="actually run (default: dry run)")
    args = ap.parse_args()

    if not os.path.isfile(args.config):
        sys.exit(f"Config not found: {args.config}")
    for s in [STEP_SCRIPT[k] for k in args.steps if k in STEP_SCRIPT] + ([args.plot_script] if "05" in args.steps else []):
        if not os.path.isfile(os.path.join(HERE, s)):
            sys.exit(f"Script not found next to this one: {s}")

    user = read_user(args.config)
    data_root = f"/mnt/multiverse/homes/{user}/data"
    sessions = sessions_from_bible(data_root, user)
    if args.mice:
        sessions = [s for s in sessions if s["mouse"] in args.mice]
    print(f"{'RUN' if args.run else 'DRY RUN'} | {len(sessions)} sessions | steps {' '.join(args.steps)} | "
          f"config {args.config}")

    original = open(args.config).read()
    log_dir = os.path.join(HERE, "rerun_logs")
    summary, t_start = [], time.time()
    try:
        for i, s in enumerate(sessions, 1):
            tag = f"{s['mouse']} d{s['day']} ({s['conditions']}, exp {s['experiment']} rec {s['recording']})"
            ok, why = backup_ok(s) if "02" in args.steps or "04" in args.steps else (True, "")
            if not ok:
                print(f"[{i}/{len(sessions)}] {tag}: SKIPPED - {why}")
                summary.append(dict(session=tag, step="-", status="SKIPPED", detail=why, minutes=""))
                continue
            if not args.run:
                print(f"[{i}/{len(sessions)}] {tag}: would run {' '.join(args.steps)}")
                continue

            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, f"{s['mouse']}_d{s['day']}.log")
            print(f"[{i}/{len(sessions)}] {tag}  (log: {os.path.relpath(log_path, HERE)})")
            base = dict(mouse_id=s["mouse"], day=s["day"], experiment=s["experiment"], recording=s["recording"])
            with open(log_path, "a") as log_fh:
                plan = [(k, STEP_SCRIPT[k], None) for k in ("02", "04") if k in args.steps]
                if "05" in args.steps:
                    plan.append(("05", args.plot_script, "per ROI"))
                for step, script, per in plan:
                    rois = [r for r in ROIS if os.path.isdir(os.path.join(s["day_dir"], f"analysis_python_{r}"))] \
                        if per else [None]
                    if per and not rois:
                        print(f"    05: no analysis_python_<ROI> folder to plot")
                        summary.append(dict(session=tag, step="05", status="SKIPPED", detail="no export", minutes=""))
                        continue
                    failed = False
                    for roi in rois:
                        set_config(args.config, original, **base, **({"ROI": roi} if roi else {}))
                        rc, dt = run_step(script, log_fh)
                        label = f"{step}{' ' + roi if roi else ''}"
                        status = "ok" if rc == 0 else f"FAILED (exit {rc})"
                        print(f"    {label}: {status}  {dt / 60:.1f} min")
                        summary.append(dict(session=tag, step=label, status=status, detail="", minutes=f"{dt / 60:.1f}"))
                        failed |= rc != 0
                    if failed:
                        print(f"    stopping this session; see {os.path.relpath(log_path, HERE)}")
                        break
    finally:
        with open(args.config, "w") as fh:          # always restore the original config
            fh.write(original)

    if args.run:
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, f"summary_{datetime.datetime.now():%Y-%m-%d_%H%M}.csv")
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["session", "step", "status", "detail", "minutes"])
            w.writeheader()
            w.writerows(summary)
        n_fail = sum(r["status"].startswith("FAILED") for r in summary)
        print(f"\nDone in {(time.time() - t_start) / 60:.0f} min | {n_fail} failed steps | summary: {path}")
        print("config.yaml restored to its original content.")
    else:
        print("\nNothing was run. Add --run to run it.")


if __name__ == "__main__":
    main()

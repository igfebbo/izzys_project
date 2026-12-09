#!/usr/bin/env python3
"""
backup_before_rerun.py - back up the outputs that the cluster-ID fixes will regenerate.

Run it ONCE per data root, BEFORE rerunning 02 and the export. Nothing is ever deleted or
overwritten: if a backup target already exists, that item is skipped and reported.

Default is a DRY RUN (prints what it would do). Add --apply to actually do it.

For every session folder <root>/<mouse>/day_<n>/:
  02 output  results_*/phy_output/cluster_group.tsv, cluster_info.tsv   -> COPIED to
             results_*/label_backups/<tag>/
             results_*/sorting_analyzer_spatial/                        -> MOVED there
             (02 rewrites the .tsv files and deletes/rebuilds the analyzer)
             Skipped where results_*/label_backups/ already exists (backed up before, e.g. if44 d1).
  export     --profile kathi : analysis_python_<ROI>/   (04 export; 05 plots are inside it)
             --profile izzy  : analysis_<N>/            (MATLAB TTLOE export, e.g. analysis_1)
             -> RENAMED to <name>_<tag>   (only in sessions with a results_*/phy_output, i.e. that can be re-exported)
             good_clusters_*.npy / .mat in the day folder -> COPIED into each renamed folder
             (the export overwrites them; kept as a record of the old unit list)
  03 output  (--profile kathi --copy-histology only)
             <root>/<mouse>/<mouse>_histology/probe_alignment/ -> COPIED to probe_alignment_<tag>
             (copy, not rename: the clicked probe-tip coordinates stay in place. 0.9-2.8 GB per mouse.)
             ROI labels written by 03 live in the .tsv files above and are already backed up.

Every action is written to backup_log_<tag>_<time>.csv in the current directory.

Usage:
  python backup_before_rerun.py --profile kathi --root /mnt/multiverse/homes/kathi/data            # dry run
  python backup_before_rerun.py --profile kathi --root /mnt/multiverse/homes/kathi/data --apply
  python backup_before_rerun.py --profile izzy  --root /mnt/multiverse/homes/izzy/data  --apply
Options: --mice kl10 kl22 (only these mice)   --tag before_idfix_2026-12-09   --copy-histology
"""
import argparse
import csv
import datetime
import glob
import os
import re
import shutil
import sys

EXPORT_PATTERN = {
    "kathi": re.compile(r"^analysis_python_[A-Za-z0-9]+$"),   # 04 export (+ 05 plots inside)
    "izzy":  re.compile(r"^analysis_\d+$"),                    # MATLAB TTLOE export
}
LABEL_FILES = ("cluster_group.tsv", "cluster_info.tsv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True, choices=sorted(EXPORT_PATTERN))
    ap.add_argument("--root", required=True, help="data root, e.g. /mnt/multiverse/homes/kathi/data")
    ap.add_argument("--tag", default=f"before_idfix_{datetime.date.today().isoformat()}")
    ap.add_argument("--mice", nargs="*", help="only these mice (default: all)")
    ap.add_argument("--copy-histology", action="store_true", help="kathi only: copy probe_alignment folders")
    ap.add_argument("--apply", action="store_true", help="actually do it (default: dry run)")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        sys.exit(f"Data root not found: {root}")
    mode = "APPLY" if args.apply else "DRY RUN"
    log_rows = []

    def act(kind, src, dst, fn):
        """Do one action (unless dry run). Never overwrites: an existing target is skipped."""
        if os.path.exists(dst):
            status = "SKIPPED: target already exists"
        elif not args.apply:
            status = "would do"
        else:
            try:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                fn(src, dst)
                status = "done"
            except Exception as e:                                  # report and carry on
                status = f"FAILED: {type(e).__name__}: {e}"
        print(f"  [{status}] {kind}: {os.path.relpath(src, root)} -> {os.path.relpath(dst, root)}")
        log_rows.append(dict(time=datetime.datetime.now().isoformat(timespec="seconds"),
                             action=kind, source=src, target=dst, status=status))

    print(f"=== {mode} | profile {args.profile} | root {root} | tag {args.tag} ===")
    sessions = sorted(glob.glob(os.path.join(root, "*", "day_*")))
    if args.mice:
        sessions = [s for s in sessions if os.path.basename(os.path.dirname(s)) in args.mice]
    sessions = [s for s in sessions if os.path.isdir(s)]

    for day in sessions:
        print(f"\n{os.path.relpath(day, root)}")
        # ---- 02 output: label files + spatial analyzer, in every results_*/ with a Phy folder ----
        has_phy = False
        for res in sorted(glob.glob(os.path.join(day, "results_*"))):
            phy = os.path.join(res, "phy_output")
            if not os.path.isfile(os.path.join(phy, "cluster_group.tsv")):
                continue
            has_phy = True
            if os.path.isdir(os.path.join(res, "label_backups")):
                # Backed up before (e.g. if44 d1, done by hand before its 02 rerun). Its current files may
                # already be the FIXED ones, so they must not be stored as 'before'.
                print(f"  [SKIPPED: label_backups/ already exists] {os.path.relpath(res, root)}")
                log_rows.append(dict(time=datetime.datetime.now().isoformat(timespec="seconds"),
                                     action="labels+analyzer", source=res, target="",
                                     status="SKIPPED: label_backups/ already exists"))
                continue
            bdir = os.path.join(res, "label_backups", args.tag)
            for f in LABEL_FILES:
                if os.path.isfile(os.path.join(phy, f)):
                    act("copy labels", os.path.join(phy, f), os.path.join(bdir, f), shutil.copy2)
            analyzer = os.path.join(res, "sorting_analyzer_spatial")
            if os.path.isdir(analyzer):
                act("move analyzer", analyzer, os.path.join(bdir, "sorting_analyzer_spatial"), shutil.move)

        # ---- export folders: rename (+ keep the old good_clusters lists inside) ----
        exports = [d for d in sorted(os.listdir(day))
                   if EXPORT_PATTERN[args.profile].match(d) and os.path.isdir(os.path.join(day, d))]
        if exports and not has_phy:
            # No Phy folder -> this session cannot be re-exported; renaming would leave nothing in its place
            print(f"  (export left in place: no results_*/phy_output to re-export from: {', '.join(exports)})")
            continue
        lists = sorted(glob.glob(os.path.join(day, "good_clusters_*.npy")) +
                       glob.glob(os.path.join(day, "good_clusters_*.mat")))
        for d in exports:
            src, dst = os.path.join(day, d), os.path.join(day, f"{d}_{args.tag}")
            act("rename export", src, dst, os.rename)
            for f in lists:   # copy into the renamed folder (or where it will be, in a dry run)
                act("copy unit list", f, os.path.join(dst, os.path.basename(f)), shutil.copy2)
        if not exports:
            print("  (no export folder to rename)")

    # ---- 03 output: histology probe_alignment folders (copy) ----
    if args.copy_histology:
        if args.profile != "kathi":
            print("\n--copy-histology only applies to --profile kathi; ignored.")
        else:
            print("\nHistology (03)")
            for pa in sorted(glob.glob(os.path.join(root, "*", "*_histology", "probe_alignment"))):
                mouse = os.path.basename(os.path.dirname(os.path.dirname(pa)))
                if args.mice and mouse not in args.mice:
                    continue
                act("copy histology", pa, f"{pa}_{args.tag}", shutil.copytree)

    # ---- summary + log ----
    n = lambda s: sum(r["status"].startswith(s) for r in log_rows)
    print(f"\n=== {mode} summary: {len(log_rows)} actions | done {n('done')} | would do {n('would')} | "
          f"skipped {n('SKIPPED')} | failed {n('FAILED')} ===")
    log = f"backup_log_{args.tag}_{datetime.datetime.now():%H%M%S}.csv"
    with open(log, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["time", "action", "source", "target", "status"])
        w.writeheader()
        w.writerows(log_rows)
    print(f"Log: {os.path.abspath(log)}")
    if not args.apply:
        print("Nothing was changed. Rerun with --apply to do it.")
    if n("FAILED"):
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import glob
import os
import pandas as pd

csvs = sorted(glob.glob("all_clusters_running_*.csv"))
print("Files to check:", csvs)

for p in csvs:
    fname = os.path.basename(p)
    parts = fname.replace(".csv", "").split("_")
    mouse_token = next((t for t in parts if t.startswith("if")), None) or "UNKNOWN"
    print(f"Fixing {p}: setting mouse -> {mouse_token}")

    df = pd.read_csv(p)
    df['mouse'] = mouse_token

    # backup original
    bk = p + ".bak"
    if not os.path.exists(bk):
        df.to_csv(bk, index=False)

    # overwrite CSV
    df.to_csv(p, index=False)

print("Done. CSVs updated (backups *.csv.bak).")

import pickle
import numpy as np
import os
from scipy.stats import sem

files = [
    "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl",
    "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial.pkl"
]

bin_to_vals = {}
for f_path in files:
    with open(f_path, "rb") as f:
        d = pickle.load(f)
    for cid, info in d['cluster_data'].items():
        if info.get('status') == 'responsive' and info.get('shank', 0) > 1.0:
            if 'bin_tsi_details' in info:
                for b in info['bin_tsi_details']:
                    b_idx = b['bin_idx']
                    abs_tsi = abs(b['tsi'])
                    if b_idx not in bin_to_vals:
                        bin_to_vals[b_idx] = []
                    bin_to_vals[b_idx].append(abs_tsi)

print(f"{'Bin':<5} {'Count':<8} {'Mean':<10} {'SEM':<10}")
for b in sorted(bin_to_vals.keys()):
    v = bin_to_vals[b]
    s = sem(v)
    m = np.mean(v)
    print(f"{b:<5} {len(v):<8} {m:<10.3f} {s:<10.4f}")

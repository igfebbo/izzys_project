import pickle
import numpy as np

files = [
    "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl",
    "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial.pkl"
]

for f_path in files:
    print(f"--- Checking {f_path} ---")
    with open(f_path, "rb") as f:
        d = pickle.load(f)
    
    baseline_events = 0
    post_stim_events = 0
    total_clusters = len(d['cluster_data'])
    
    for cid, info in d['cluster_data'].items():
        if info.get('bin_tsi_details'):
            for b_info in info['bin_tsi_details']:
                if b_info.get('is_selective'):
                    # bin_idx 0 corresponds to start time.
                    # We know start is -1000ms, bin is 200ms.
                    # so bins 0, 1, 2, 3, 4 are < 0. (0=-1.0, 1=-0.8, 2=-0.6, 3=-0.4, 4=-0.2)
                    # bin 5 starts at 0.0.
                    if b_info['bin_idx'] < 5:
                        baseline_events += 1
                    else:
                        post_stim_events += 1
    
    print(f"Total Clusters: {total_clusters}")
    print(f"Total Selective Events: {baseline_events + post_stim_events}")
    print(f"  - Baseline (t < 0): {baseline_events}")
    print(f"  - Post-Stim (t >= 0): {post_stim_events}")

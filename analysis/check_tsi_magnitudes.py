import pickle
import numpy as np

files = [
    "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial_FDR_0.01.pkl",
    "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial_FDR_0.01.pkl"
]

for f_path in files:
    with open(f_path, "rb") as f:
        data = pickle.load(f)
    print(f"\nMouse: {data['mouse']}")
    for cid, info in data['cluster_data'].items():
        sel_bins = [b for b in info.get('bin_tsi_details', []) if b.get('is_selective')]
        if sel_bins:
            tsi_vals = [b['tsi'] for b in sel_bins]
            print(f"  CID {cid}: {len(sel_bins)} selective bins. Avg TSI: {np.mean(tsi_vals):.3f}, Max TSI: {np.max(tsi_vals):.3f}")

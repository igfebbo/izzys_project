import pickle
import numpy as np

path = "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl"
with open(path, 'rb') as f:
    data = pickle.load(f)

for cid, info in data['cluster_data'].items():
    if info.get('is_responsive'):
        details = info.get('bin_tsi_details', [])
        tsis = [d['tsi'] for d in details]
        zero_bins = [i for i, v in enumerate(tsis) if v == 0]
        print(f"Cluster {cid}: {len(zero_bins)}/35 bins have TSI=0")
        if len(zero_bins) < 35:
            print(f"Example non-zero TSI: {next(v for v in tsis if v != 0)}")
        break

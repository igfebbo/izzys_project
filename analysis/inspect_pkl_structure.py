import pickle
import numpy as np

path = "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl"
with open(path, 'rb') as f:
    data = pickle.load(f)

# Look at one responsive cluster
for cid, info in data['cluster_data'].items():
    if info.get('is_responsive'):
        print(f"Cluster {cid} (Shank {info.get('shank')}):")
        details = info.get('bin_tsi_details', [])
        print(f"Number of bins: {len(details)}")
        if details:
            print("First few bins:")
            for b in details[:5]:
                print(f"  Bin {b['bin_idx']}: TSI={b['tsi']:.3f}, Selective={b['is_selective']}, P={b['p_val']:.4f}")
        break

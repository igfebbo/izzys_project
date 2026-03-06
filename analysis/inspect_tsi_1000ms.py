import pickle
import numpy as np

files = [
    "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl",
    "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial.pkl"
]

target_bin = 10 # 1000ms post-stimulus (bin 5 is onset)

print(f"{'Mouse':<10} {'Cluster':<10} {'TSI @ 1000ms':<15} {'|TSI| @ 1000ms':<15}")
print("-" * 50)

all_abs_tsis = []

for f_path in files:
    with open(f_path, 'rb') as f:
        data = pickle.load(f)
    
    mouse = data['mouse']
    for cid, info in data['cluster_data'].items():
        if info.get('status') == 'responsive' and info.get('shank', 0) > 1.0:
            if 'bin_tsi_details' in info:
                for b in info['bin_tsi_details']:
                    if b['bin_idx'] == target_bin:
                        tsi = b['tsi']
                        abs_tsi = abs(tsi)
                        all_abs_tsis.append(abs_tsi)
                        print(f"{mouse:<10} {cid:<10} {tsi:<15.3f} {abs_tsi:<15.3f}")

if all_abs_tsis:
    print("-" * 50)
    print(f"Mean |TSI| @ 1000ms: {np.mean(all_abs_tsis):.3f}")
    print(f"Number of units: {len(all_abs_tsis)}")
else:
    print("No data found for the target bin.")

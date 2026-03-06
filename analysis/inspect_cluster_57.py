import pickle
import os

pkl_path = "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl"

if not os.path.exists(pkl_path):
    print("File not found")
    exit()

with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

cid = 57
if cid not in data['cluster_data']:
    print(f"Cluster {cid} not found in {pkl_path}")
    exit()

info = data['cluster_data'][cid]
print(f"--- Cluster {cid} Analysis ---")
print(f"Status: {info['status']}")
print(f"Responsive: {info['is_responsive']}")

if 'bin_tsi_details' in info:
    print(f"{'Bin':<5} {'Time(ms)':<10} {'TSI':<10} {'Selective?':<10} {'p-val':<10}")
    print("-" * 50)
    for b in info['bin_tsi_details']:
        # Bin 0 is -1000ms. Bin size 200ms.
        # Time = -1000 + (bin * 200)
        t_start = -1000 + (b['bin_idx'] * 200)
        sel_str = "*" if b['is_selective'] else ""
        print(f"{b['bin_idx']:<5} {t_start:<10} {b['tsi']:.4f}     {sel_str:<10} {b.get('p_val', 1.0):.4f}")
else:
    print("No TSI details found.")

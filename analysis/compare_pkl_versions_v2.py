import pickle
import numpy as np
import os

path_old = "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_analysis.pkl"
path_new = "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl"

if not os.path.exists(path_old):
    print(f"Old path not found: {path_old}")
if not os.path.exists(path_new):
    print(f"New path not found: {path_new}")

if os.path.exists(path_old) and os.path.exists(path_new):
    with open(path_old, 'rb') as f:
        old_data = pickle.load(f)
    with open(path_new, 'rb') as f:
        new_data = pickle.load(f)

    # Find a common responsive cluster
    common_cids = set(old_data['cluster_data'].keys()) & set(new_data['cluster_data'].keys())
    resp_cids = [cid for cid in common_cids if old_data['cluster_data'][cid].get('status') == 'responsive']

    if not resp_cids:
        print("No common responsive clusters found.")
    else:
        cid = resp_cids[0]
        print(f"Comparing Cluster {cid}:")
        
        old_info = old_data['cluster_data'][cid]
        new_info = new_data['cluster_data'][cid]
        
        print("Old bins sample:")
        for b in old_info['bin_tsi_details'][:3]:
            print(f"  Bin {b['bin_idx']}: TSI={b['tsi']:.3f}, Selective={b['is_selective']}")
            
        print("\nNew bins sample:")
        for b in new_info['bin_tsi_details'][5:8]: 
            print(f"  Bin {b['bin_idx']}: TSI={b['tsi']:.3f}, Selective={b['is_selective']}")

        old_1000 = next((b['tsi'] for b in old_info['bin_tsi_details'] if b['bin_idx'] == 5), None)
        new_1000 = next((b['tsi'] for b in new_info['bin_tsi_details'] if b['bin_idx'] == 10), None)
        
        print(f"\nTSI at 1000ms: Old={old_1000}, New={new_1000}")
        if old_1000 and new_1000:
             print(f"Difference: {old_1000 - new_1000}")

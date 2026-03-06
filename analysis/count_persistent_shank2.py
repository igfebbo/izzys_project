import pickle
import os

files = {
    "if31": "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl",
    "if33": "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial.pkl"
}

print(f"{'Mouse':<10} {'Shank 2 Persistent Neurons':<30}")
print("-" * 40)

for mouse, path in files.items():
    if not os.path.exists(path):
        print(f"{mouse:<10} File not found")
        continue
        
    with open(path, 'rb') as f:
        data = pickle.load(f)
        
    persistent_count = 0
    total_good = 0
    
    for cid, info in data['cluster_data'].items():
        # Shank 2 is s_val > 1.0
        if info.get('shank', 0) > 1.0:
            status = info.get('status', '')
            # Persistent means it's not 'non_persistent' and not 'mua_or_noise'
            if status in ['responsive', 'unresponsive']:
                persistent_count += 1
            if status != 'mua_or_noise':
                total_good += 1
                
    print(f"{mouse:<10} {persistent_count}")

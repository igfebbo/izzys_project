import pickle

files = [
    "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl",
    "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial.pkl"
]

for f_path in files:
    with open(f_path, 'rb') as f:
        data = pickle.load(f)
    
    persistent_s2 = 0
    responsive_s2 = 0
    
    for cid, info in data['cluster_data'].items():
        if info.get('shank', 0) > 1.0:
            status = info.get('status')
            if status in ['responsive', 'unresponsive']:
                persistent_s2 += 1
            if status == 'responsive':
                responsive_s2 += 1
                
    print(f"--- {f_path} ---")
    print(f"Persistent Shank 2: {persistent_s2}")
    print(f"Responsive Shank 2: {responsive_s2}")
    print(f"Diff (Persistent but Unresponsive): {persistent_s2 - responsive_s2}")

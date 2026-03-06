import pickle

files = [
    "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl",
    "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial.pkl"
]

total_responsive_s2 = 0
for f_path in files:
    with open(f_path, 'rb') as f:
        data = pickle.load(f)
    
    count = 0
    for cid, info in data['cluster_data'].items():
        if info.get('status') == 'responsive' and info.get('shank', 0) > 1.0:
            count += 1
    print(f"{f_path}: {count} responsive Shank 2 clusters")
    total_responsive_s2 += count

print(f"Total Shank 2 responsive clusters: {total_responsive_s2}")

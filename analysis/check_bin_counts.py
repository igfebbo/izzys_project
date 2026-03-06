import pickle

files = [
    "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl",
    "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial.pkl"
]

for f_path in files:
    print(f"--- {f_path} ---")
    with open(f_path, 'rb') as f:
        data = pickle.load(f)
    
    bin_counts = {}
    for cid, info in data['cluster_data'].items():
        if 'bin_tsi_details' in info:
            n = len(info['bin_tsi_details'])
            bin_counts[n] = bin_counts.get(n, 0) + 1
    
    print(f"Bin count distribution: {bin_counts}")

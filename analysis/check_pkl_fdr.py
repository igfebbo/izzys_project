import pickle

file_path = "/home/izzy/data/if46/day_2/analysis_1/if46_TSI_full_trial_fdr.pkl"

with open(file_path, "rb") as f:
    data = pickle.load(f)

print(f"{'Cluster ID':<12} | {'Shank':<6} | {'Time Bin (ms)':<20}")
print("-" * 45)

for cid, info in data['cluster_data'].items():
    if info.get('bin_tsi_details'):
        for bin_info in info['bin_tsi_details']:
            if bin_info.get('is_selective'):
                # Calculate the time window for this bin index
                # Start = -1000ms + (index * 200ms)
                t_start = -1000 + (bin_info['bin_idx'] * 200)
                t_end = t_start + 200
                time_str = f"{t_start} to {t_end}"
                
                print(f"{cid:<12} | {info.get('shank'):<6} | {time_str:<20}")
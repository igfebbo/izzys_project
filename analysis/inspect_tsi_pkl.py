import pickle
import numpy as np

filepath = '/home/izzy/data/kathis_POm_clusters/kl15_day_1_POm_TSI.pkl'
with open(filepath, 'rb') as f:
    data = pickle.load(f)

cluster_data = data['cluster_data']
for cid, info in cluster_data.items():
    if info.get('status') == 'responsive':
        print(f"Cluster {cid} bin_tsi_details[0]:")
        details = info.get('bin_tsi_details')
        if details:
            print(details[0])
            # Count significant bins
            sig_bins = [d for d in details if d.get('is_significant')]
            print(f"Significant bins: {len(sig_bins)}")
        break

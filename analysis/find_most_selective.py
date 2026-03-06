import pickle
import os
import numpy as np

DIRECTORY = '/home/izzy/data/kathis_POm_clusters'
files = [f for f in os.listdir(DIRECTORY) if f.endswith('.pkl')]

results = []

for filename in files:
    filepath = os.path.join(DIRECTORY, filename)
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    
    mouse = data.get('mouse', filename.split('_')[0])
    cluster_data = data.get('cluster_data', {})
    
    for cid, info in cluster_data.items():
        details = info.get('bin_tsi_details', [])
        # The user asked for "most selectivity (largest number of bins significantly selective)"
        sig_bins = [d for d in details if d.get('is_selective')]
        count = len(sig_bins)
        
        results.append({
            'file': filename,
            'mouse': mouse,
            'cluster': cid,
            'sig_count': count
        })

# Sort by sig_count descending
results.sort(key=lambda x: x['sig_count'], reverse=True)

print(f"{'Mouse':<10} {'Cluster':<10} {'Sig Bins':<10} {'File'}")
print("-" * 50)
for r in results[:10]: # Top 10
    print(f"{r['mouse']:<10} {r['cluster']:<10} {r['sig_count']:<10} {r['file']}")

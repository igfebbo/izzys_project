import pickle
import os

path = '/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial_FDR_0.01.pkl'
if not os.path.exists(path):
    print(f"File not found: {path}")
else:
    with open(path, 'rb') as f:
        data = pickle.load(f)
    
    counts = {}
    selective_cids = []
    
    for cid, info in data['cluster_data'].items():
        status = info.get('status')
        counts[status] = counts.get(status, 0) + 1
        
        # Check for any bin being selective
        details = info.get('bin_tsi_details', [])
        if any(b.get('is_selective') for b in details):
            selective_cids.append(cid)
            
    print(f"Investigation for {os.path.basename(path)}:")
    print(f"Cluster Status Counts: {counts}")
    print(f"Number of Selective Clusters: {len(selective_cids)}")
    if selective_cids:
        print(f"Selective Clusters Details:")
        for cid in selective_cids:
            info = data['cluster_data'][cid]
            print(f"  CID {cid}: Shank {info.get('shank')}, Depth {info.get('depth')}")
    
    # If there are selective clusters, let's look at one
    if selective_cids:
        sample_cid = selective_cids[0]
        sample_info = data['cluster_data'][sample_cid]
        print(f"\nSample Selective Cluster ({sample_cid}) Details:")
        sel_bins = [b['bin_idx'] for b in sample_info['bin_tsi_details'] if b.get('is_selective')]
        print(f"Selective Bin Indices: {sel_bins}")

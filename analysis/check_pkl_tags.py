import pickle
import os

files = [
    "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial_FDR_0.01.pkl",
    "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial_FDR_0.01.pkl"
]

for f_path in files:
    with open(f_path, "rb") as f:
        data = pickle.load(f)
    
    mouse = data['mouse']
    clusters = data['cluster_data']
    
    resp_count = 0
    sel_count = 0
    mua_count = 0
    
    for cid, info in clusters.items():
        is_resp = info.get('is_responsive')
        status = info.get('status')
        if is_resp:
            resp_count += 1
            if any(b.get('is_selective') for b in info.get('bin_tsi_details', [])):
                sel_count += 1
        if status == 'mua_or_noise':
            mua_count += 1
            
    print(f"Mouse: {mouse}")
    print(f"  Total clusters: {len(clusters)}")
    print(f"  Clusters with is_responsive=True: {resp_count}")
    print(f"  Clusters with status='mua_or_noise': {mua_count}")
    print(f"  Selective clusters (among responsive): {sel_count}")

    # Check a selective one specifically
    for cid, info in clusters.items():
        if any(b.get('is_selective') for b in info.get('bin_tsi_details', [])):
            print(f"  Example Selective CID {cid}: is_responsive={info.get('is_responsive')}, status='{info.get('status')}'")
            break

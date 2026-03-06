import pickle
import os

paths = [
    '/home/izzy/data/if46/day_2/analysis_1/if46_TSI_Cortex_FDR_0.05.pkl',
    '/home/izzy/data/if47/day_1/analysis_1/if47_TSI_Cortex_FDR_0.05.pkl',
    '/home/izzy/data/if48/day_1/analysis_1/if48_TSI_Cortex_FDR_0.05.pkl'
]

for p in paths:
    if not os.path.exists(p): continue
    with open(p, 'rb') as f:
        data = pickle.load(f)
    print(f"\n{os.path.basename(p)}")
    for cid, info in data['cluster_data'].items():
        if any(b.get('is_selective') for b in info.get('bin_tsi_details', [])):
            print(f"  CID {cid}: Shank {info.get('shank')}, Depth {info.get('depth')}")

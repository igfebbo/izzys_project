import pickle
import os

files = [
    '/home/izzy/data/if46/day_2/analysis_1/if46_TSI_full_trial_fdr.pkl',
    '/home/izzy/data/if46/day_2/analysis_1/if46_TSI_full_trial_consecbins.pkl'
]

for f_path in files:
    if not os.path.exists(f_path): continue
    with open(f_path, 'rb') as f:
        d = pickle.load(f)
    sel = 0
    resp = 0
    unresp = 0
    for cid, info in d['cluster_data'].items():
        st = info.get('status')
        if st == 'responsive':
            is_sel = any(b.get('is_selective') for b in info.get('bin_tsi_details', []))
            if is_sel: sel += 1
            else: resp += 1
        elif st == 'unresponsive':
            unresp += 1
    print(f"\nFile: {os.path.basename(f_path)}")
    print(f"Selective: {sel}, Responsive: {resp}, Unresponsive: {unresp}")

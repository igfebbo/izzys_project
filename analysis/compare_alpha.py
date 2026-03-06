import os
import pickle
from collections import Counter

folders = [
    ('/home/izzy/data/kathis_VPM_clusters_FDR', 'VPM Alpha 0.05 (FDR)'),
    ('/home/izzy/data/kathis_VPM_clusters_FDR.0.1', 'VPM Alpha 0.01 (FDR + Baseline Mask)')
]

def analyze_folder(path, label):
    if not os.path.exists(path):
        return None
    
    files = [f for f in os.listdir(path) if f.endswith('.pkl')]
    total_neurons = 0
    selective_neurons = 0
    total_selective_bins = 0
    baseline_selective_bins = 0
    
    for f_name in files:
        with open(os.path.join(path, f_name), 'rb') as f:
            data = pickle.load(f)
        
        for cid, info in data['cluster_data'].items():
            if info.get('status') != 'responsive':
                continue
            
            total_neurons += 1
            has_sel = False
            
            if 'bin_tsi_details' in info:
                for b in info['bin_tsi_details']:
                    # We need to know where the baseline is.
                    # Based on analysis_win = (-1.0, 6.0) and bin_ms=100
                    # bins 0-9 are baseline.
                    if b.get('is_selective'):
                        has_sel = True
                        total_selective_bins += 1
                        if b['bin_idx'] < 10:
                            baseline_selective_bins += 1
            
            if has_sel:
                selective_neurons += 1
                
    return {
        'label': label,
        'total_resp': total_neurons,
        'sel_neurons': selective_neurons,
        'total_sel_bins': total_selective_bins,
        'base_sel_bins': baseline_selective_bins
    }

print("--- Selectivity Alpha Comparison ---\n")
for path, label in folders:
    res = analyze_folder(path, label)
    if res:
        print(f"[{res['label']}]")
        print(f"  Responsive Neurons: {res['total_resp']}")
        print(f"  Selective Neurons:  {res['sel_neurons']} ({res['sel_neurons']/res['total_resp']*100:.1f}%)")
        print(f"  Total Selective Bins: {res['total_sel_bins']}")
        print(f"  Baseline Selective Bins: {res['base_sel_bins']}")
        print("-" * 30)

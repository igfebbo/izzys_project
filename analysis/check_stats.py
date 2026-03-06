import pickle
import os
from collections import Counter

def check_folder(path):
    files = sorted([f for f in os.listdir(path) if f.endswith(".pkl")])
    total_stats = Counter()
    total_selective = 0
    
    print(f"\n--- Checking Folder: {path} ---")
    for f_name in files:
        with open(os.path.join(path, f_name), 'rb') as f:
            d = pickle.load(f)
        
        # Calculate stats for this file
        file_stats = Counter()
        file_selective = 0
        
        for cid, info in d['cluster_data'].items():
            status = info.get('status', 'unknown')
            file_stats[status] += 1
            
            # Check for selectivity if responsive
            if status == 'responsive':
                is_sel = False
                if 'bin_tsi_details' in info:
                    for b in info['bin_tsi_details']:
                        if b.get('is_selective'):
                            is_sel = True
                            break
                if is_sel:
                    file_selective += 1
        
        total_stats.update(file_stats)
        total_selective += file_selective
        print(f"{f_name}: {dict(file_stats)} (Selective: {file_selective})")
        
    print(f"\nTOTAL FOR FOLDER:")
    print(f"Stats: {dict(total_stats)}")
    print(f"Total Selective (sub-category of responsive): {total_selective}")
    
    # Pie Categories
    print("\nPie Chart Values:")
    print(f"Selective: {total_selective}")
    print(f"Responsive (but not selective): {total_stats['responsive'] - total_selective}")
    print(f"Unresponsive: {total_stats['unresponsive']}")

check_folder('/home/izzy/data/kathis_POm_clusters_FDR')
check_folder('/home/izzy/data/kathis_VPM_clusters_FDR')

import pickle
import os

vpm_files = [
    "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl",
    "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial.pkl"
]

cortex_files = [
    "/home/izzy/data/if46/day_2/analysis_1/if46_TSI_full_trial.pkl",
    "/home/izzy/data/if47/day_1/analysis_1/if47_TSI_full_trial.pkl",
    "/home/izzy/data/if48/day_1/analysis_1/if48_TSI_full_trial.pkl"
]

def get_selective_ids(files, group_label):
    print(f"\n=== {group_label} Selective Neurons ===")
    for f_path in files:
        if not os.path.exists(f_path):
            continue
        with open(f_path, 'rb') as f:
            data = pickle.load(f)
        
        mouse = data['mouse']
        
        # Dictionary to hold IDs per shank
        selection = {}
        
        for cid, info in data['cluster_data'].items():
            details = info.get('bin_tsi_details', [])
            if any(b.get('is_selective') for b in details):
                s_idx = info.get('shank', 0)
                if s_idx not in selection:
                    selection[s_idx] = []
                selection[s_idx].append(cid)
        
        total = sum(len(v) for v in selection.values())
        print(f"\nMouse {mouse} (Total Selective n={total}):")
        for s_idx in sorted(selection.keys()):
            ids = sorted(selection[s_idx])
            print(f"  Shank {s_idx} (n={len(ids)}): {ids}")

get_selective_ids(vpm_files, "VPM")
get_selective_ids(cortex_files, "Cortex")

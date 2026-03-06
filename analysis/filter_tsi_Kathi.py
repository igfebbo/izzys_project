import os
import h5py
import numpy as np
import pickle
import sys
import csv
import json
import pandas as pd
from pprint import pprint
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm
import time # Optional, for more granular control

# Get the path to the 'izzys_project' directory
# This assumes 'analysis' is inside 'izzys_project'
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, ".."))

if project_root not in sys.path:
    sys.path.append(project_root)

from spike_pipeline.metrics import (
    compute_persistence_robust,
    compute_responsiveness_binned
)

# ---helper function to decode h5 string---
def _decode_h5_string(obj, f):
    try:
        arr = obj[:]
        flat = np.asarray(arr).flatten()
        if flat.size == 0:
            return ""
        # numeric char codes
        if np.issubdtype(flat.dtype, np.integer):
            return "".join([chr(int(x)) for x in flat if int(x) != 0]).strip()
        # bytes-like
        try:
            b = b"".join([bytes(x) if isinstance(x, (bytes, bytearray)) else str(x).encode('utf-8') for x in flat])
            return b.decode('utf-8', errors='ignore').strip()
        except Exception:
            return " ".join([str(x) for x in flat]).strip()
    except Exception:
        try:
            v = obj[()]
            if isinstance(v, (bytes, bytearray)):
                return v.decode('utf-8', errors='ignore').strip()
            return str(v)
        except Exception:
            return ""

#---helper function to dereference hdf5 container---
def get_hdf5_container(dataset, file_handle):
    """Tries to dereference the first element if it's a container, otherwise returns the dataset"""
    try:
        #chekc if it has dimesions and grab the first reference
        ref =dataset[0,0] if getattr(dataset,'ndim',0)>1 else dataset[0]
        return file_handle[ref]
    except Exception:
        #If that fails, return the dataset
        return dataset

#----paths----
excel_path = "/mnt/multiverse/homes/kathi/data/Mouse_Bible.xlsx"
df_meta = pd.read_excel(excel_path)

vpm_save_dir = "/home/izzy/data/kathis_VPM_clusters_FDR.0.1"
pom_save_dir = "/home/izzy/data/kathis_POm_clusters_FDR.0.1"
os.makedirs(vpm_save_dir, exist_ok=True)
os.makedirs(pom_save_dir, exist_ok=True)

# ---variables---
fs = 30000                  # sample rate
t_zeros = 30000             # time zero relative to stimulus onset (in samples)
analysis_win = (-1.0, 6.0)   # EXPANDED: Full 7s window (-1 to 6s)

# ---mice to analyze---
MICE = [
    dict(mouse="kl01", day=1, target_stims=['rough', 'smooth']),
    dict(mouse="kl02", day=1, target_stims=['rough', 'smooth']),
    dict(mouse="kl03", day=1, target_stims=['rough', 'smooth']),
    dict(mouse="kl04", day=1, target_stims=['rough', 'smooth']),
    dict(mouse="kl06", day=1, target_stims=['rough', 'smooth']),
    dict(mouse="kl09", day=1, target_stims=['rough', 'smooth']),
    dict(mouse="kl10", day=1, target_stims=['rough', 'smooth']),
    dict(mouse="kl11", day=1, target_stims=['rough', 'smooth']),
    dict(mouse="kl13", day=1, target_stims=['rough', 'smooth']),
    dict(mouse="kl15", day=1, target_stims=['rough', 'smooth']),
    dict(mouse="kl16", day=1, target_stims=['rough', 'smooth']),
    dict(mouse="kl17", day=1, target_stims=['rough', 'smooth']),
]

# ---loop through mice---
for m in tqdm(MICE, desc="Processing Mice", unit="mouse"):
    mouse = m['mouse']
    day = m['day']

    # 1. Lookup metadata from Mouse Bible
    try:
        # Filter for the specific mouse and day
        row = df_meta[(df_meta['mouse_id'] == mouse) & (df_meta['day'] == day)].iloc[0]
        
        full_file = str(row['full_file'])       # e.g., "2025-10-01_14-30-55"
        exp_num = int(row['experiment'])        # e.g., 1
        rec_num = int(row['recording'])         # e.g., 1
        
    except Exception as e:
        print(f"Metadata lookup failed for {mouse} day {day}: {e}")
        continue

    # 2. Reconstruct Path based on Kathi's structure
    # Using your example path as a template
    ks_path = (
        f"/mnt/multiverse/homes/kathi/data/{mouse}/day_{day}/{full_file}/"
        f"Record Node 101/experiment{exp_num}/recording{rec_num}/"
        f"continuous/Acquisition_Board-100.Rhythm Data/kilosort4"
    )
    
    tsv_group_path = os.path.join(ks_path, "cluster_group.tsv")
    tsv_info_path = os.path.join(ks_path, "cluster_info.tsv")

    # Use the local path
    spike_matrices_path = f"/home/kathi/data/{mouse}/day_{day}/analysis_{rec_num}/{mouse}_SpikeMatrices.mat"
    if not os.path.exists(spike_matrices_path):
        # Fallback to the multiverse path if local path is not found (though research suggests /home/kathi/data works)
        spike_matrices_path = f"/mnt/multiverse/homes/kathi/data/{mouse}/day_{day}/analysis_{rec_num}/{mouse}_SpikeMatrices.mat"
    
    if not os.path.exists(spike_matrices_path):
        print(f"!!! Skipping {mouse}: SpikeMatrices.mat not found at {spike_matrices_path}")
        continue # This tells the script to just move to the next mouse

    # Filter by ROI from the TSV
    df_roi = pd.read_csv(tsv_group_path, sep='\t')
    
    # Identify VPM and POm IDs (ignoring mua and empty ROIs)
    vpm_ids = df_roi[(df_roi['group'] == 'good') & (df_roi['ROI'] == 'VPM')]['cluster_id'].tolist()
    pom_ids = df_roi[(df_roi['group'] == 'good') & (df_roi['ROI'] == 'POm')]['cluster_id'].tolist()

    # Combine into one set of IDs we actually care about
    target_roi_ids = set(vpm_ids + pom_ids)

    if not vpm_ids and not pom_ids:
        print(f"No VPM or POm clusters found for {mouse}. Skipping.")
        continue
    
    with h5py.File(spike_matrices_path, 'r') as f:
        sm = f['SpikeMatrices']
        # 1) map index -> cluster id by dereferencing each ref
        idx_to_cid = {}
        cids_ds = sm['ClusterID']
        n_cids = cids_ds.shape[0] if getattr(cids_ds, 'shape', None) else 0
        for i in range(n_cids):
            try:
                ref = cids_ds[i, 0] if getattr(cids_ds, 'ndim', 0) > 1 else cids_ds[i]
                obj = f[ref]
                val_arr = np.asarray(obj).flatten()
                if val_arr.size > 0:
                    idx_to_cid[i] = int(val_arr[0])
            except Exception as e:
                continue

        print(f"[{mouse} day {day}] Mapped {len(idx_to_cid)} indices -> CIDs")
        
        sl_ds = get_hdf5_container(sm['StimulusLabels'], f)
        n_blocks = max(sl_ds.shape) if hasattr(sl_ds, 'shape') else 0
        block_idx = -1
        found_labels = []

        for b in range(n_blocks):
            try:
                l_ref = sl_ds[b,0] if getattr(sl_ds,'ndim',0)>1 else sl_ds[b]
                l_ds = f[l_ref]
                labels = []
                n_stims = max(l_ds.shape)
                for s in range(n_stims):
                    s_ref = l_ds[s,0] if getattr(l_ds,'ndim',0)>1 else l_ds[s]
                    s_text = _decode_h5_string(f[s_ref], f).lower()
                    labels.append(s_text)   
                joined = " ".join(labels)
                if (any(t.lower() in joined for t in ['rough', 'smooth'])):
                    block_idx = b
                    found_labels = labels
                    break
            except Exception:
                continue

        if block_idx == -1:
            print(f"[{mouse} day {day}] No block found containing target stim")
            continue

        spike_mat_ds = sm['SpikeMatrix']
        cluster_spike_data = {}

        for i, cid in idx_to_cid.items():
            try:
                row_ref = spike_mat_ds[i, 0] if spike_mat_ds.ndim > 1 else spike_mat_ds[i]
                row = f[row_ref]
                block_ref = row[block_idx, 0] if row.ndim > 1 else row[block_idx]
                block = f[block_ref]
                mat_R, mat_S = None, None
                n_stims = max(block.shape)
                for s in range(n_stims):
                    label = found_labels[s].lower() if s < len(found_labels) else ""
                    if 'rough' in label: mat_R = np.array(f[block[s, 0] if block.ndim > 1 else block[s]][:])
                    elif 'smooth' in label: mat_S = np.array(f[block[s, 0] if block.ndim > 1 else block[s]][:])
                if mat_R is not None or mat_S is not None:
                    cluster_spike_data[cid] = {'Rough': mat_R, 'Smooth': mat_S}
            except Exception:
                continue

        df_info = pd.read_csv(tsv_info_path, sep='\t')
        good_clusters = df_info[df_info['group'] == 'good']['cluster_id'].astype(int).values

        cid_shank_map = pd.Series(df_info.sh.values, index=df_info.cluster_id).to_dict()   # map for shank of cluster
        cid_depth_map = pd.Series(df_info.depth.values, index=df_info.cluster_id).to_dict()   # map for physical depth of cluster

        persistent_cids = []
        for cid, entry in cluster_spike_data.items():

            # Only proceed if the cluster belongs to VPM or POm
            if cid not in target_roi_ids:
                continue

            if cid in good_clusters:
                is_p, _ = compute_persistence_robust([entry['Rough'], entry['Smooth']], t_zeros=t_zeros, fs=fs, analysis_win=analysis_win)
                if is_p: persistent_cids.append(cid)
        
        print(f"[{mouse}] {len(persistent_cids)} passed persistence.")

        bin_ms = 100
        bin_s = bin_ms/1000
        bin_samples = int((bin_s)*fs)
        responsive_cids = []
        for cid in tqdm(persistent_cids, desc=f"Analyzing {mouse}", leave=False):
            entry = cluster_spike_data[cid]
            pooled_sigs = set()
            for label in ['Rough', 'Smooth']:
                mat = entry[label]
                base_rate = mat[t_zeros - fs : t_zeros, :].sum(axis=0) / 1.0
                entry[f'{label}_baseline_rate_hz'] = base_rate
                is_resp, diag = compute_responsiveness_binned(mat, baseline_rate=base_rate, t_zeros=t_zeros, fs=fs, resp_win=analysis_win, alpha=0.05)
                pooled_sigs.update(diag['sig_bin_indices'])
            
            entry['pooled_responsive_bins'] = pooled_sigs
            if pooled_sigs: responsive_cids.append(cid)

        print(f"[{mouse}] {len(responsive_cids)} responsive clusters.")

        # TSI Calculation for responsive bins
        # TSI Calculation for responsive bins (with FDR correction)
        n_bins = int((analysis_win[1] - analysis_win[0]) * 1000 / bin_ms)
        for cid in responsive_cids:
            entry = cluster_spike_data[cid]
            entry['bin_tsi_details'] = []
            
            # Lists to store results from tests for FDR correction
            pvals_to_correct = []
            tested_bin_indices = []
            temp_results = {} 

            # Setting responsive indices to only bins that passed responsive check
            responsive_indices = entry['pooled_responsive_bins'] 

            for b_idx in range(n_bins):
                is_responsive_bin = b_idx in responsive_indices
                
                if not is_responsive_bin:
                    # Skip unresponsive bins
                    entry['bin_tsi_details'].append({
                        'bin_idx': b_idx, 
                        'tsi': np.nan, 
                        'is_selective': False, 
                        'p_val': np.nan
                    })
                    continue

                # If responsive, calculate TSI and p-value
                s_samp = int(t_zeros + analysis_win[0]*fs + (b_idx * bin_samples))
                e_samp = s_samp + bin_samples

                ev_R = (entry['Rough'][s_samp:e_samp, :].sum(axis=0) / bin_s) - entry['Rough_baseline_rate_hz']
                ev_S = (entry['Smooth'][s_samp:e_samp, :].sum(axis=0) / bin_s) - entry['Smooth_baseline_rate_hz']
                
                # Permutation Test (Vectorized for Speed)
                obs_diff = np.mean(ev_R) - np.mean(ev_S)
                pooled = np.concatenate([ev_R, ev_S])
                nR = len(ev_R)
                n_total = len(pooled)
                n_shuffles = 2000
                rng = np.random.default_rng(seed=42+b_idx)
                
                rand_mat = rng.random((n_shuffles, n_total))
                idx_mat = np.argsort(rand_mat, axis=1)
                shuffled_pooled = pooled[idx_mat]
                
                # Split and Compute Means
                mean_fake_R = np.mean(shuffled_pooled[:, :nR], axis=1)
                mean_fake_S = np.mean(shuffled_pooled[:, nR:], axis=1)
                null_diffs = mean_fake_R - mean_fake_S
                
                # 3. Calculate p-value (Two-tailed)
                p_val = np.mean(np.abs(null_diffs) >= np.abs(obs_diff))
                
                # Calculate TSI value
                mR, mS = np.mean(ev_R), np.mean(ev_S)
                tsi_val = (mR - mS) / (abs(mR) + abs(mS)) if (abs(mR) + abs(mS)) != 0 else 0
                
                # Store for FDR correction
                pvals_to_correct.append(p_val)
                tested_bin_indices.append(b_idx)
                temp_results[b_idx] = {'tsi': tsi_val, 'p_val': p_val}

            # --- FDR CORRECTION STEP (Per Cell) ---
            if pvals_to_correct:
                # Reverting to FDR as requested, but using a stricter alpha=0.01 
                # to help suppress the baseline noise you're seeing.
                reject_mask, p_adj, _, _ = multipletests(pvals_to_correct, method='fdr_bh', alpha=0.01)
                
                for i, b_idx in enumerate(tested_bin_indices):
                    t_center = analysis_win[0] + (b_idx * (bin_ms/1000.0)) + (bin_ms/2000.0)
                    
                    # Store corrected significance
                    # Note: We can also explicitly suppress baseline selectivity tags here if preferred
                    is_selective = bool(reject_mask[i])
                    if t_center < 0:
                        is_selective = False # Force false for baseline noise
                    
                    entry['bin_tsi_details'].append({
                        'bin_idx': b_idx, 
                        'tsi': temp_results[b_idx]['tsi'], 
                        'is_selective': is_selective, 
                        'p_val': temp_results[b_idx]['p_val'],
                        'p_adj': float(p_adj[i])
                    })
            
            # Re-sort to maintain bin order
            entry['bin_tsi_details'].sort(key=lambda x: x['bin_idx'])

            # Calculate mean TSI only across responsive windows
            valid_tsi = [d['tsi'] for d in entry['bin_tsi_details'] if not np.isnan(d['tsi'])]
            entry['overall_mean_tsi'] = np.mean(valid_tsi) if valid_tsi else np.nan

        # --- CONSOLIDATION STEP ---
        cluster_data = {}
        cid_depth_map = dict(zip(df_info['cluster_id'], df_info['depth']))
        
        for cid in idx_to_cid.values():
            status = 'mua_or_noise' if cid not in good_clusters else ('non_persistent' if cid not in persistent_cids else ('responsive' if cid in responsive_cids else 'unresponsive'))
            cluster_data[cid] = {
                'depth': cid_depth_map.get(cid), 
                'shank': cid_shank_map.get(cid, 0), 
                'status': status, 
                'is_responsive': cid in responsive_cids
            }
            if cid in responsive_cids:
                d = cluster_spike_data[cid]
                cluster_data[cid].update({
                    'bin_tsi_details': d['bin_tsi_details'], 
                    'overall_mean_tsi': d['overall_mean_tsi']
                })

        # --- SAVE SPLIT ROI RESULTS ---
        # Note: We use 'cluster_data' here because that's where the results live
        for roi_label, target_ids, save_folder in [('VPM', vpm_ids, vpm_save_dir), ('POm', pom_ids, pom_save_dir)]:
            if not target_ids:
                continue
                
            # Filter the master cluster_data for only IDs belonging to this ROI
            roi_specific_dict = {cid: cluster_data[cid] for cid in target_ids if cid in cluster_data}
            
            if roi_specific_dict:
                save_name = f"{mouse}_day_{day}_{roi_label}_TSI.pkl"
                full_save_path = os.path.join(save_folder, save_name)
                with open(full_save_path, "wb") as f_out:
                    pickle.dump({
                        'mouse': mouse,
                        'roi': roi_label,
                        'cluster_data': roi_specific_dict,
                        'metadata': {
                            'full_file': full_file, 
                            'bin_ms': bin_ms,
                            'analysis_win': analysis_win
                        }
                    }, f_out)
                print(f"[{mouse}] Successfully saved {len(roi_specific_dict)} clusters to {roi_label} folder.") 
import os
import h5py
import numpy as np
import pickle
import sys
import csv
import json
import pandas as pd
from pprint import pprint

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

# ---variables---
fs = 30000                  # sample rate
t_zeros = 30000             # time zero relative to stimulus onset (in samples)
analysis_win = (0.0, 4.5)   # window for analysis, relative to t_zero (in seconds)

# ---mice to analyze---
MICE = [
    dict(mouse="if31", day=1, target_stims=['rough', 'smooth']),
    dict(mouse="if33", day=1, target_stims=['rough', 'smooth']),
]

# ---master storage for all results---
all_session_results = {}

# ---loop through mice---
for m in MICE:
    mouse = m['mouse']
    day = m['day']
    spike_matrices_path = f"/mnt/multiverse/homes/izzy/data/{mouse}/day_{day}/analysis_1/{mouse}_day_{day}_SpikeMatrices_v7.3.mat"
    assert os.path.exists(spike_matrices_path), f"SpikeMatrices.mat not found for {mouse} day {day} analysis 1"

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
                # skip problematic entries
                continue

        print(f"[{mouse} day {day}] Mapped {len(idx_to_cid)} indices -> CIDs (sample): {dict(list(idx_to_cid.items())[:10])}")
        
        #find the correct block that contains target_stims
        target_stims = m.get('target_stims', [])
        block_idx = -1
        found_labels = []
        # sl_ds is StimulusLabels_dataset 
        #dereference container
        sl_ds = get_hdf5_container(sm['StimulusLabels'], f)
        n_blocks = max(sl_ds.shape) if hasattr(sl_ds, 'shape') else 0

        for b in range(n_blocks):
            try:
                l_ref = sl_ds[b,0] if getattr(sl_ds,'ndim',0)>1 else sl_ds[b]
                l_ds = f[l_ref]
                # build labels for this block's stimuli
                labels = []
                n_stims = max(l_ds.shape) if hasattr(l_ds, 'shape') else 0
                
                for s in range(n_stims):
                    try:
                        s_ref = l_ds[s,0] if getattr(l_ds,'ndim',0)>1 else l_ds[s]
                        s_obj = f[s_ref]
                        s_text = _decode_h5_string(s_obj, f).lower()
                        labels.append(s_text)   
                    except Exception:
                        s_text = ""
                        labels.append(s_text)
                
                joined = " ".join(labels)
                # check for keywords, does the this block cantain any of our targets?
                if (any(t.lower() in joined for t in target_stims)):
                    block_idx = b
                    found_labels = labels #Save the labels for this block
                    break
            except Exception:
                continue

        print(f"[{mouse} day {day}] Chosen block_idx = {block_idx}")
        if block_idx != -1:
            print(f"[{mouse} day {day}] Block labels sample:", found_labels[:20])
        else:
            print(f"[{mouse} day {day}] No block found containing target stim")

        # 3) extract SpikeMatrix entries for that block for each cluster index
        spike_mat_ds = sm['SpikeMatrix']  # The singular version
        cluster_spike_data = {}

        # We use the dictionary we made earlier to map 
        # the HDF5 row index (i) to the actual Cluster ID (cid)
        for i, cid in idx_to_cid.items():
            try:
                # Row_ref is the pointer to all data for Cluster i
                row_ref = spike_mat_ds[i, 0] if spike_mat_ds.ndim > 1 else spike_mat_ds[i]
                row = f[row_ref]
                
                # Block_ref is the pointer to the specific block (e.g., Block 0)
                block_ref = row[block_idx, 0] if row.ndim > 1 else row[block_idx]
                block = f[block_ref]
                
                # Now we pull the matrices for 'Rough' and 'Smooth'
                # based strictly on the labels we found in Step 2
                mat_R = None
                mat_S = None
                
                n_stims = max(block.shape)
                for s in range(n_stims):
                    s_ref = block[s, 0] if block.ndim > 1 else block[s]
                    s_obj = f[s_ref]
            
                    # Match label to the current stimulus index s
                    label = found_labels[s].lower() if s < len(found_labels) else ""
            
                    if 'rough' in label:
                        mat_R = np.array(s_obj[:]) # Load into memory as numpy
                    elif 'smooth' in label:
                        mat_S = np.array(s_obj[:])
                
                if mat_R is not None or mat_S is not None:
                    cluster_spike_data[cid] = {'Rough': mat_R, 'Smooth': mat_S}
            
            except Exception as e:
                # If a cluster is empty or broken, we want to know, but not crash
                print(f"  [Notice] Cluster {cid} extraction failed: {e}")
                continue

        print(f"[{mouse} day {day}] Extracted spike data for {len(cluster_spike_data)} clusters")

        # --- begin persistence filtering ---
        print(f"\n--- Persistence Analysis for {mouse} ---")
    
        # 1. Load the Phy info for the current mouse
        tsv_path = f"/mnt/multiverse/homes/izzy/data/{mouse}/day_{day}/results_awake_VPM/phy_output/cluster_info.tsv"
        if not os.path.exists(tsv_path):
            print(f"  [!] Skipping {mouse}: No cluster_info.tsv found.")
            continue
        # get 'good' cluster info
        df_info = pd.read_csv(tsv_path, sep='\t')
        good_clusters = df_info[df_info['group'] == 'good']['cluster_id'].astype(int).values

        # --- Mapping Shank Info ---
        # The user mentioned H7-ASSY_77.json is the probe map
        probe_path = "/home/izzy/ProbeChannelMaps/H7-ASSY-77.json"
        cid_shank_map = {}
        if os.path.exists(probe_path):
            with open(probe_path, 'r') as pf:
                probe_data = json.load(pf)
                # Map channel value -> shank index (kcoords)
                # Note: chanMap contains the channel values, kcoords contains the shank IDs
                chan_map = list(probe_data['chanMap'])
                shank_ids = list(probe_data['kcoords'])
                ch_to_shank = {ch: shank_ids[i] for i, ch in enumerate(chan_map)}
                
                # Map cluster_id -> shank via the 'ch' column in tsv
                id_col = 'cluster_id' if 'cluster_id' in df_info.columns else 'id'
                for _, row in df_info.iterrows():
                    cid = int(row[id_col])
                    ch_val = int(row['ch'])
                    cid_shank_map[cid] = ch_to_shank.get(ch_val, 0)
        else:
            print(f"  [!] Warning: Probe map {probe_path} not found. All units assigned to Shank 0.")

        # Loop through good clusters and compute persistence
        passed_count = 0
        persistent_cids = []
        for cid, entry in cluster_spike_data.items():
            if cid not in good_clusters:
                continue

            # compute the persistence for the current cluster
            is_persistent, diags = compute_persistence_robust(
                [entry['Rough'], entry['Smooth']],
                t_zeros=t_zeros,
                fs=fs,
                analysis_win=analysis_win
            )

            if is_persistent:
                persistent_cids.append(cid)
                passed_count += 1
        
        print(f"Results for {mouse}: {passed_count}/{len(good_clusters)} 'good' clusters passed persistence.")

        # --- Determining whether persistent clusters are responsive or not ---
        bin_ms = 200
        bin_samples = int((bin_ms/1000)*fs)  # bin size in samples
        n_baseline_bins = int(fs/bin_ms)
        n_stim_bins = int(4*fs/bin_ms)

        responsive_cids = []
        unresponsive_cids = []
    
        for cid in persistent_cids:
            # Get the specific data for THIS cluster
            entry = cluster_spike_data[cid] 
    
            all_sig_indices = set()

            for label in ['Rough', 'Smooth']:
                # Get the (Time, Trial) matrix for this cluster/stimulus pair
                mat = entry[label] 
        
                # 1. Calculate the 1D Baseline for THIS cluster and THIS stimulus
                base_raw = mat[t_zeros - fs : t_zeros, :]
                base_rate_hz = base_raw.sum(axis=0) / 1.0
        
                # 2. SAVE IT inside this cluster's entry
                entry[f'{label}_baseline_rate_hz'] = base_rate_hz
        
                # 3. Run the responsiveness test
                is_resp, diag = compute_responsiveness_binned(
                    mat, 
                    baseline_rate=base_rate_hz, 
                    t_zeros=t_zeros
                )
        
                # 4. Store the results in the cluster entry
                entry[f'sig_bins_{label}'] = diag['sig_bin_indices']
                all_sig_indices.update(diag['sig_bin_indices'])

            # 5. Create the Master Pooled Index for this cluster
            entry['pooled_sig_bins'] = np.sort(list(all_sig_indices))

            # 6. Decide if the cluster is "Responsive" based on the pooled index
            if len(entry['pooled_sig_bins']) > 0:
                responsive_cids.append(cid)
            else:
                unresponsive_cids.append(cid)

        # 2. Print the Responsiveness results
        print(f"[{mouse} day {day}] Responsiveness Summary:")
        print(f"   - Total responsive clusters: {len(responsive_cids)}")
        print(f"   - Total unresponsive clusters: {len(unresponsive_cids)}")

        # 3. Spot-check a single responsive cluster (if any exist)
        if len(responsive_cids) > 0:
            sample_cid = responsive_cids[0]
            sample_entry = cluster_spike_data[sample_cid]
            
            print(f"\n--- Diagnostic Spot-Check: Cluster {sample_cid} ---")
            print(f"  * Pooled Sig Bins: {sample_entry['pooled_sig_bins']}")
            print(f"  * Rough Sig Bins:  {sample_entry.get('sig_bins_rough', sample_entry.get('sig_bins_Rough'))}")
            print(f"  * Smooth Sig Bins: {sample_entry.get('sig_bins_smooth', sample_entry.get('sig_bins_Smooth'))}")
            
            # Check the first bin's bootstrap results if they exist
            # Note: We can check 'Rough' as an example
            # This assumes we want to see the detail of why it passed
            print(f"  * Baseline Hz (Rough, first 5 trials): {sample_entry['Rough_baseline_rate_hz'][:5]}")

        # compute the TSI for the responsive bins of each responsive cluster
        # --- Texture Selectivity Index (TSI) Calculation ---
        print(f"[{mouse}] Computing Selective Bins for {len(responsive_cids)} clusters...")
        
        for cid in responsive_cids:
            entry = cluster_spike_data[cid]
            pooled_bins = entry['pooled_sig_bins']
            entry['bin_tsi_details'] = []
            
            for b_idx in pooled_bins:
                s_samp = t_zeros + (b_idx * bin_samples)
                e_samp = s_samp + bin_samples
                
                # 1. Trial-level Evoked Hz: (r-b) and (s-b)
                evoked_R = (entry['Rough'][s_samp:e_samp, :].sum(axis=0) / 0.2) - entry['Rough_baseline_rate_hz']
                evoked_S = (entry['Smooth'][s_samp:e_samp, :].sum(axis=0) / 0.2) - entry['Smooth_baseline_rate_hz']
                
                # Get the specific N for each
                nR = len(evoked_R)
                nS = len(evoked_S)

                boot_diffs = np.empty(2000)
                rng = np.random.default_rng(seed=42)

                for i in range(2000):
                    # Resample each texture using its OWN specific trial count
                    idx_R = rng.choice(nR, size=nR, replace=True)
                    idx_S = rng.choice(nS, size=nS, replace=True)
                    
                    # Calculate the mean difference for this bootstrap iteration
                    boot_diffs[i] = np.mean(evoked_R[idx_R]) - np.mean(evoked_S[idx_S])

                ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
                is_selective = not (ci_low <= 0 <= ci_high)

                # 3. Calculate TSI Value
                mR, mS = np.mean(evoked_R), np.mean(evoked_S)
                tsi_val = (mR - mS) / (abs(mR) + abs(mS)) if (abs(mR) + abs(mS)) != 0 else 0
                
                entry['bin_tsi_details'].append({
                    'bin_idx': b_idx,
                    'tsi': tsi_val,
                    'is_selective': is_selective,
                    'ci': (ci_low, ci_high)
                })

            # Overall mean TSI across all significant bins
            all_tsis = [d['tsi'] for d in entry['bin_tsi_details']]
            entry['overall_mean_tsi'] = np.mean(all_tsis) if all_tsis else 0
        
        # Create cluster_data with depths, cluster statuses (presisten, responsive, unresponsive), and tsi bins
        cid_depth_map = dict(zip(df_info['cluster_id'], df_info['depth']))
        cluster_data = {}

        # Loop through ALL clusters we found in SpikeMatrices to categorize them
        for cid in idx_to_cid.values():
            # Get depth (default to None if not in Phy)
            c_depth = cid_depth_map.get(cid, None)
            
            # Determine Status
            status = 'unclassified'
            if cid not in good_clusters:
                status = 'mua_or_noise'
            elif cid not in persistent_cids:
                status = 'non_persistent'
            elif cid in responsive_cids:
                status = 'responsive'
            else:
                status = 'unresponsive'

            # Build the entry
            cluster_data[cid] = {
                'depth': c_depth,
                'shank': cid_shank_map.get(cid, 0),
                'status': status,
                'is_persistent': cid in persistent_cids,
                'is_responsive': cid in responsive_cids,
            }

            # If it's responsive, add the TSI details that were calculated
            if cid in responsive_cids:
                data = cluster_spike_data[cid]
                cluster_data[cid].update({
                    'bin_tsi_details': data.get('bin_tsi_details'),
                    'overall_mean_tsi': data.get('overall_mean_tsi'),
                    'Rough_baseline_hz': data.get('Rough_baseline_rate_hz'),
                    'Smooth_baseline_hz': data.get('Smooth_baseline_rate_hz'),
                })

        # 3. Pack and Save
        mouse_results = {
            'mouse': mouse,
            'day': day,
            'source_mat': spike_matrices_path,
            'cluster_data': cluster_data,
            'metadata': {
                'bin_ms': bin_ms,
                'fs': fs,
                'responsive_count': len(responsive_cids),
                'persistent_count': len(persistent_cids)
            }
        }

        # Final Save
        save_path = os.path.join(os.path.dirname(spike_matrices_path), f"{mouse}_TSI_analysis.pkl")
        with open(save_path, "wb") as f:
            pickle.dump(mouse_results, f)
        print(f"Success! Saved results to {save_path}")
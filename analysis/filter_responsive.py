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

# --- High-Res Latency Helper ---
# --- High-Res Latency Helper ---
def get_precise_latency(mat, t_zeros, fs, avg_base_hz, std_base_hz, search_win_ms=150):
    """
    Finds the first millisecond where activity deviates significantly from baseline.
    Uses Mean +/- 2SD of the trial-to-trial firing rates.
    """
    search_samps = int((search_win_ms / 1000.0) * fs)
    snippet = mat[t_zeros : t_zeros + search_samps, :] 
    
    # Average across trials -> PSTH in samples
    psth_samps = np.mean(snippet, axis=1) 
    
    # Bin into 1ms chunks
    samps_per_ms = int(fs / 1000)
    psth_ms = [np.sum(psth_samps[i : i + samps_per_ms]) for i in range(0, len(psth_samps), samps_per_ms)]
    
    # Statistical Thresholds in Hz
    upper_hz = avg_base_hz + 2 * std_base_hz
    lower_hz = avg_base_hz - 2 * std_base_hz
    
    for ms, val_spikes in enumerate(psth_ms):
        val_hz = val_spikes * 1000.0 # Convert 1ms bin spikes per trial to Hz scale
        
        # Excitatory onset: exceeds mean + 2SD AND at least one spike exists
        if val_hz > upper_hz and val_spikes > 0:
            return ms
        # Inhibitory onset: drops below mean - 2SD
        if val_hz < lower_hz:
            return ms
            
    return None

# ---variables---
fs = 30000                  # sample rate
t_zeros = 30000             # time zero relative to stimulus onset (in samples)
analysis_win = (-1.0, 0.5)   # (- seconds relative to onset, seconds relative to onset)
base_win_duration = abs(analysis_win[0]) # duration of baseline window in seconds
resp_win_duration = abs(analysis_win[1]) # duration of response window in seconds

# ---mice to analyze---
MICE = [
    #dict(mouse="if53", day=1, target_stims=['orange']),
    dict(mouse="if54", day=1, target_stims=['orange'], analysis=2),
    #dict(mouse="if48", day=1, target_stims=['orange']),
]

# ---master storage for all results---
all_session_results = {}

# ---loop through mice---
for m in MICE:
    mouse = m['mouse']
    day = m['day']
    target_list = m['target_stims']
    analysis = m.get('analysis', 1)
    laser_block_indices = []

    # Use the local path discovered earlier
    spike_matrices_path = f"/home/izzy/data/{mouse}/day_{day}/analysis_{analysis}/{mouse}_day_{day}_SpikeMatrices.mat"
    if not os.path.exists(spike_matrices_path):
        # Fallback to the multiverse path if local path is not found (though research suggests /home/izzy/data works)
        spike_matrices_path = f"/mnt/multiverse/homes/izzy/data/{mouse}/day_{day}/analysis_{analysis}/{mouse}_day_{day}_SpikeMatrices_v7.3.mat"

    assert os.path.exists(spike_matrices_path), f"SpikeMatrices.mat not found for {mouse} day {day} analysis {analysis}"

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
        
        # determine which blocks contain laser
        sl_container = sm['StimulusLabels'][0, 0]  # check the stimulus labels of the first cluster
        sl_ds = f[sl_container]                   # get the stimulus labels dataset
        
        bl_container = sm['BlockLabels'][0, 0]  # check the block labels of the first cluster
        bl_ds = f[bl_container]                   # get the block labels dataset
        n_blocks = bl_ds.shape[0] if bl_ds.shape[0] > 1 else bl_ds.shape[1] # set n_blocks based bl_ds shape
        block_names = []

        # loop through blocks
        for b in range(n_blocks):

            try:
                # Get block name
                if bl_ds.ndim > 1:
                    bn_ref = bl_ds[b, 0] if bl_ds.shape[0] >= bl_ds.shape[1] else bl_ds[0, b]
                else:
                    bn_ref = bl_ds[b]
                bn_ds = f[bn_ref]
                #debug
                # This is why you were seeing <hdf5 object reference>
                if (bn_ds.shape == (1, 1) or bn_ds.shape == (1,)) and bn_ds.dtype == 'O':
                    actual_text_obj = f[bn_ds[0, 0]] if bn_ds.ndim > 1 else f[bn_ds[0]]
                else:
                    actual_text_obj = bn_ds

                # 4. Decode the actual object
                block_name = _decode_h5_string(actual_text_obj, f).lower()
                block_names.append(block_name)

                # --- 2. Get Stimulus Labels for ONLY this block ---
                # Match row 'b' in StimulusLabels to block 'b'
                if sl_ds.ndim > 1:
                    s_block_ref = sl_ds[b, 0] if sl_ds.shape[0] >= sl_ds.shape[1] else sl_ds[0, b]
                else:
                    s_block_ref = sl_ds[b]
                
                s_block_ds = f[s_block_ref] # This is the specific 1x2 or 1x1 cell for this row
                
                labels = []
                # Check how many labels are in THIS specific row (e.g., 2 for '1x2 cell')
                n_labels_in_row = max(s_block_ds.shape)
                
                for s in range(n_labels_in_row):
                    # Handle the references inside this row
                    if s_block_ds.ndim > 1:
                        s_ref = s_block_ds[s, 0] if s_block_ds.shape[0] >= s_block_ds.shape[1] else s_block_ds[0, s]
                    else:
                        s_ref = s_block_ds[s]
                    
                    s_ds = f[s_ref]
                    
                    # Double-dereference trick for the string content
                    if (s_ds.shape == (1, 1) or s_ds.shape == (1,)) and s_ds.dtype == 'O':
                        actual_stim_obj = f[s_ds[0, 0]] if s_ds.ndim > 1 else f[s_ds[0]]
                    else:
                        actual_stim_obj = s_ds

                    labels.append(_decode_h5_string(actual_stim_obj, f).lower())

                # Now check if 'orange' is in the stim list for this block
                if any(any(t.lower() in lbl for lbl in labels) for t in target_list):
                    # We store the block name and the labels
                    laser_block_indices.append((b, labels, block_name))
                    print(f"  --> Found Target in Block {b} ({block_name}): {labels}")
            except Exception:
                continue

        # Check the list length
        if not laser_block_indices:
            print(f"[{mouse} day {day}] No blocks found containing {target_list}")
            continue
        
        print(f"[{mouse} day {day}] Found {len(laser_block_indices)} laser blocks.")

        # --- Extract Spike Matrices for Laser Blocks ---
        spike_mat_ds = sm['SpikeMatrix']
        cluster_spike_data = {}

        # only extract matrices for 'good' clusters
        tsv_path = f"/home/izzy/data/{mouse}/day_{day}/results_awake_cortex/phy_output/cluster_info.tsv"
        if not os.path.exists(tsv_path):
            tsv_path = f"/mnt/multiverse/homes/izzy/data/{mouse}/day_{day}/results_awake_cortex/phy_output/cluster_info.tsv"
        
        if not os.path.exists(tsv_path):
            print(f"Skipping {mouse}: No cluster_info.tsv found.")
            continue

        df_info = pd.read_csv(tsv_path, sep='\t')
        good_clusters = df_info[df_info['group'] == 'good']['cluster_id'].astype(int).values

        cid_shank_map = pd.Series(df_info.sh.values, index=df_info.cluster_id).to_dict()   # map for shank of cluster
        cid_depth_map = pd.Series(df_info.depth.values, index=df_info.cluster_id).to_dict()   # map for physical depth of cluster

        for i, cid in idx_to_cid.items():
            if cid not in good_clusters:
                continue
            
            try:
                # get shank ID and depth
                shank = cid_shank_map.get(cid, 0)
                depth = cid_depth_map.get(cid, 0)
                # 1. Get the reference for this specific neuron's block list
                row_ref = spike_mat_ds[i, 0] if spike_mat_ds.ndim > 1 else spike_mat_ds[i]
                
                # 2. Convert the n_blocks x 1 cell dataset into a numpy array of references
                neuron_blocks_refs = f[row_ref][:] 
                
                block_data_summary = {}
                is_any_block_responsive = False
                
                # 3. Loop through ALL identified laser blocks
                for b_idx, labels, block_name in laser_block_indices:
                    # extract raw matrix temporarily and flatten it
                    block_ref = neuron_blocks_refs.flatten()[b_idx]
                    # 4. Access the block content (the 1x1 cell container)
                    block_content_ds = f[block_ref][()]
                    
                    # 5. Read the content into a numpy array to get the internal mat_ref
                    # line from when matrix referencing was working block_data = block_content_ds[()]
                    
                    # get the actual matrix
                    if isinstance(block_content_ds, np.ndarray) and block_content_ds.size > 0:
                        mat_ref = block_content_ds.flatten()[0]
                    else:
                        mat_ref = block_content_ds
                    
                    # Load the matrix [Samples x Trials]
                    mat = np.array(f[mat_ref][:])
                    
                    # 6. Load the actual [Trials x Samples] matrix
                    # line from when matrix referencing was working laser_matrices[labels[0]] = np.array(f[mat_ref][:])

                    # 4. Calculate per-trial baseline rate (Hz) from the 1s before t_zeros
                    # mat is (60001, n_trials), t_zeros is 30000
                    base_rate_per_trial = mat[t_zeros - fs : t_zeros, :].sum(axis=0) / base_win_duration
                    avg_base_hz = np.mean(base_rate_per_trial) # for use in latency calc
                    std_dev_base_hz = np.std(base_rate_per_trial) # for use in latency calc

                    # 5. Run the bootstrap analysis
                    is_resp, diag = compute_responsiveness_binned(
                        mat, 
                        baseline_rate=base_rate_per_trial, 
                        t_zeros=t_zeros, 
                        fs=fs,
                        resp_win=analysis_win, 
                        alpha=0.01
                    )
                    
                    latency_ms = None
                    if is_resp:
                        # Find latency for both excitation and inhibition using trial-to-trial stats
                        latency_ms = get_precise_latency(mat, t_zeros, fs, avg_base_hz, std_dev_base_hz, search_win_ms=150)
                    
                    # 6. Parse Intensity for the Dose-Response curve
                    if 'baseline' in block_name:
                        intensity = 0.0
                    else:
                        try:
                            # Extracts number from "orange 5mw" -> 5.0
                            intensity = float(''.join(c for c in block_name if c.isdigit() or c == '.'))
                        except ValueError:
                            intensity = -1.0 

                    # 7. Store results for this block (Significant or not)
                    # We save the mean change across all bins for the curve
                    all_mean_diffs = [b['mean_diff'] for b in diag['all_bins']]
                    avg_evoked_diff = np.mean(all_mean_diffs) if all_mean_diffs else 0.0
                    
                    block_data_summary[block_name] = {
                        'mw': intensity,
                        'is_significant': is_resp,
                        'latency_ms': latency_ms,
                        'evoked_delta_hz': avg_evoked_diff,
                        'peak_delta_hz': max(all_mean_diffs) if all_mean_diffs else 0.0,
                        'sig_bin_count': len(diag['sig_bin_indices'])
                    }
                    
                    if is_resp:
                        is_any_block_responsive = True

                # 8. Save the cluster if it responded to ANY laser intensity
                if is_any_block_responsive:
                    cluster_spike_data[cid] = {
                        'shank': shank,
                        'depth': depth,
                        'dose_response': block_data_summary
                    }
                    print(f"  [CID {cid}] Added: Depth {depth}um, Shank {shank}")

            except Exception as e:
                print(f"  [CID {cid}] Error during analysis: {e}")
                continue

        # Final step: Store session results in master dictionary
        all_session_results[f"{mouse}_day_{day}"] = cluster_spike_data

        # --- SAVE INDIVIDUAL MOUSE DATA ---
        # This happens at the end of each mouse, but still inside the 'for m in MICE' loop
        session_id = f"{mouse}_day_{day}"
        
        # Store the results for this mouse in the master dict just in case
        all_session_results[session_id] = cluster_spike_data
    
        # Save a specific file for this mouse
        mouse_output_path = f"/home/izzy/data/results_plots/cortex/{session_id}_laser_results.pkl"
        with open(mouse_output_path, 'wb') as handle:
            # We save only the current mouse's results dictionary
            pickle.dump(cluster_spike_data, handle)
    
        print(f"--- Finished and saved results for {session_id} to {mouse_output_path} ---")
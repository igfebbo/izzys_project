
        # --- TSI CALCULATION (Robust) ---
        # Access RateTable -> Block 1
        block1_stims = cluster_struct.RateTable[0]
        block1_labels = cluster_struct.StimulusLabels[0]
        
        stim_data = {}
        for s_idx, label in enumerate(block1_labels):
            stim_struct = block1_stims[s_idx]
            
            time_vec = stim_struct.Time_sec
            fr_hz_vec = stim_struct.FR_mean_Hz
            baseline_hz = np.mean(stim_struct.Baseline_mean)
            
            # Define window based on ANALYSIS_WINDOW
            mask = (time_vec >= ANALYSIS_WINDOW[0]) & (time_vec <= ANALYSIS_WINDOW[1])
            # Use PEAK firing rate instead of average
            peak_fr_hz = np.max(fr_hz_vec[mask])
            
            if 'rough' in label.lower():
                stim_data['Rough_Hz'] = peak_fr_hz
                stim_data['Rough_Baseline'] = baseline_hz
            elif 'smooth' in label.lower():
                stim_data['Smooth_Hz'] = peak_fr_hz
                stim_data['Smooth_Baseline'] = baseline_hz
        
        if 'Rough_Hz' in stim_data and 'Smooth_Hz' in stim_data:
            # TSI Calculation (Robust)
            # Formula: (R - S) / (|R| + |S|)
            r_evoked = stim_data['Rough_Hz'] - stim_data['Rough_Baseline']
            s_evoked = stim_data['Smooth_Hz'] - stim_data['Smooth_Baseline']
            
            numerator = r_evoked - s_evoked
            denominator = abs(r_evoked) + abs(s_evoked)
            
            # No modulation floor - compute TSI directly
            # If denominator is tiny, TSI will be large (which is mathematically correct)
            # Non-responsive cells are already excluded above
            eps = 1e-12
            if denominator > eps:
                tsi = numerator / denominator
            else:
                tsi = np.nan  # Division by zero case
            
            results.append({
                'mouse': session['mouse'],
                'cluster_id': cid,
                'depth': depth,
                'cell_type': cell_type,
                'tsi': tsi
            })
            
    return pd.DataFrame(results), excluded_ids, total_persistent, total_responsive_persistent, unresponsive_ids

    ## i'm so concerned
    try:
        with h5py.File(session['spike_mat_path'], 'r') as f:
            sm = f['SpikeMatrices']
            
            # 1. Map Indices to ClusterIDs
            # ClusterID dataset is (N, 1) refs
            cids_ds = sm['ClusterID']
            n_clusters = cids_ds.shape[0] if cids_ds.shape[0] > cids_ds.shape[1] else cids_ds.shape[1]
            
            idx_to_cid = {}
            for i in range(n_clusters):
                ref = cids_ds[i, 0] if cids_ds.shape[0] > 1 else cids_ds[0, i]
                # Dereference to get the actual ID value
                try:
                    obj = f[ref]
                    # It's usually a 1x1 array [[id]]
                    cid_val = int(obj[0,0])
                    idx_to_cid[i] = cid_val
                except:
                    # Fallback if structure is different
                    pass

            # 2. Find the Rough/Smooth Block Index
            # Inspect Cluster 0's labels
            sl_ds = sm['StimulusLabels']
            c0_sl_ref = sl_ds[0,0]
            c0_sl = f[c0_sl_ref] # (1, 9)
            
            block_idx = -1
            n_blocks = max(c0_sl.shape)
            
            for b in range(n_blocks):
                try:
                    l_ref = c0_sl[0, b] if c0_sl.shape[0]==1 else c0_sl[b, 0]
                    l_ds = f[l_ref] # Cell array of strings
                    
                    # Read first string
                    if max(l_ds.shape) > 0:
                        s_ref = l_ds[0,0] if l_ds.shape[0]==1 else l_ds[0,0]
                        s_obj = f[s_ref]
                        s_str = "".join([chr(x) for x in s_obj[:].flatten()])
                        
                        if 'rough' in s_str.lower() or 'smooth' in s_str.lower():
                            block_idx = b
                            break
                except: continue
            
            if block_idx == -1:
                print("  Warning: Could not find Rough/Smooth block in SpikeMatrices.")
                return pd.DataFrame(), [], 0, 0
            
            print(f"  Found Rough/Smooth data in Block {block_idx}")
            
            # 3. Extract Matrices for Relevant Clusters
            spike_mat_ds = sm['SpikeMatrix']
            
            for i in range(n_clusters):
                cid = idx_to_cid.get(i)
                if cid not in df_info['cluster_id'].values:
                    continue # Skip loading if not a 'good' cluster
                
                # Access Cluster i -> Block idx
                c_ref = spike_mat_ds[i, 0] if spike_mat_ds.shape[0]>1 else spike_mat_ds[0, i]
                c_blocks = f[c_ref]
                
                block_data_ref = c_blocks[0, block_idx]
                block_data = f[block_data_ref] # (2, 1) usually (2 stimuli)
                
                # --- build stim_matrices AND map them to labels reliably ---
                stim_matrices = []
                stim_labels = []

                # Get the StimulusLabels cell-array for the block (we built c0_sl earlier when scanning blocks)
                # If you haven't stored c0_sl, re-read StimulusLabels for safety:
                sl_ds = sm['StimulusLabels']             # dataset of label cell arrays (same as used above)
                # sl_ds is an array of references; select the cluster-0 entry then the block index (same approach used earlier)
                c0_sl_ref = sl_ds[0, 0]                  # usually valid; reuse if already available
                c0_sl = f[c0_sl_ref]                     # cell array of label arrays

                # l_ds is the cell array holding the per-stimulus strings for the block
                # (we located block_idx earlier)
                try:
                    # read the labels container for this block
                    l_ref = c0_sl[0, block_idx] if c0_sl.shape[0] == 1 else c0_sl[block_idx, 0]
                    l_ds = f[l_ref]
                except Exception:
                    # fallback: try alternate indexing orientation
                    l_ref = c0_sl[block_idx, 0] if c0_sl.shape[1] == 1 else c0_sl[0, block_idx]
                    l_ds = f[l_ref]

                # Now iterate stimuli in the block_data and collect matrices + labels
                for s in range(max(block_data.shape)):
                    # matrix reference
                    s_ref = block_data[s, 0] if block_data.shape[0] > 1 else block_data[0, s]
                    s_mat = f[s_ref]
                    stim_matrices.append(s_mat[:])   # read into memory (Time x Trials)

                # corresponding label ref in l_ds
                try:
                    # try common layout
                    s_label_ref = l_ds[0, s] if l_ds.shape[0] == 1 else l_ds[s, 0]
                except Exception:
                    # other layout
                    s_label_ref = l_ds[s, 0] if l_ds.shape[1] == 1 else l_ds[0, s]

                s_obj = f[s_label_ref]
                # convert char codes to string
                try:
                    s_str = "".join([chr(x) for x in s_obj[:].flatten()]).strip()
                except Exception:
                    # if stored as bytes, decode
                    s_str = "".join([chr(int(x)) for x in s_obj[:].flatten()]).strip()

                stim_labels.append(s_str.lower())

                # Map labels to matrices explicitly
                mat_R = None
                mat_S = None

                for mat, lab in zip(stim_matrices, stim_labels):
                    if 'rough' in lab:
                        mat_R = mat
                    elif 'smooth' in lab:
                        mat_S = mat
                    # optionally catch TTL names that include 'smoothTTL' or 'roughTTL'
                    elif 'smoothttl' in lab or 'smooth_ttl' in lab:
                        mat_S = mat
                    elif 'roughttl' in lab or 'rough_ttl' in lab:
                        mat_R = mat

                # final fallback: if either missing, try naive order (but warn)
                if mat_R is None or mat_S is None:
                    print(f"Warning: couldn't robustly map labels for cluster {cid}; labels={stim_labels}. Falling back to index order.")
                    if len(stim_matrices) >= 2:
                        mat_R = stim_matrices[0]
                        mat_S = stim_matrices[1]
                    elif len(stim_matrices) == 1:
                        mat_R = stim_matrices[0]
                        mat_S = stim_matrices[0]

                # store canonical mapping in cluster_spike_data
                cluster_spike_data[cid] = {'Rough': mat_R, 'Smooth': mat_S, 'labels': stim_labels}


            except Exception as e:
                print(f"  Error reading SpikeMatrices: {e}")
                return pd.DataFrame(), [], 0, 0
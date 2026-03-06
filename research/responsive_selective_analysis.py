import scipy.io
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
import h5py

# --- HELPER FUNCTIONS FOR SPIKE DATA LOADING ---
def _decode_h5_string(obj, f):
    """Return a sane python string from various MATLAB/HDF5 encodings."""
    try:
        # If it's an object/reference, dereference
        if hasattr(obj, 'dtype') and obj.dtype == h5py.ref_dtype:
            obj = f[obj]
    except Exception:
        pass

    try:
        arr = obj[:]
    except Exception:
        try:
            val = obj[()]
            if isinstance(val, (bytes, bytearray)):
                return val.decode('utf-8', errors='ignore').strip('\x00').strip()
            return str(val)
        except Exception:
            return ""

    # common cases: numeric char codes or bytes
    try:
        flat = arr.flatten()
        if flat.size == 0:
            return ""
        # numeric char codes
        if np.issubdtype(flat.dtype, np.integer):
            chars = [chr(int(x)) for x in flat if int(x) != 0]
            return "".join(chars).strip()
        # bytes-like
        if flat.dtype.kind in ('S', 'U', 'O'):
            # join bytes elements safely
            try:
                b = b"".join([bytes(x) if isinstance(x, (bytes,bytearray)) else str(x).encode('utf-8') for x in flat])
                return b.decode('utf-8', errors='ignore').strip('\x00').strip()
            except Exception:
                return " ".join([str(x) for x in flat]).strip()
    except Exception:
        pass

    # final fallback
    try:
        b = arr.tobytes()
        return b.decode('utf-8', errors='ignore').strip('\x00').strip()
    except Exception:
        return str(arr)

# --- HELPER FUNCTIONS FOR PERSISTENCE ANALYSIS ---
def compute_persistence(mat_R, mat_S, t_zeros=30000, fs=30000, analysis_win=(1.0,5.0),
                        span_thresh=0.75, min_trials_for_stability=11, stability_ratio_thresh=5.0,
                        min_first_mean_for_exclusion=0.5):
    """
    Return (is_persistent, diagnostics_dict)
    diagnostics contains: robust_span, active_frac, total_spikes, max_trials,
                         mean_first, mean_last, stability_ratio
    Logic:
      - Compute active trial indices across mat_R and mat_S
      - robust_span = (p95 - p5) / max_trials
      - require robust_span >= span_thresh to pass persistence
      - If passed, compute per-trial counts in response window and test stability:
          if (mean_first / (mean_last + eps)) > stability_ratio_thresh and mean_first > min_first_mean_for_exclusion:
              treat as NON-persistent (unit lost) -> return False
    """
    # safe defaults and diagnostics
    diagnostics = dict(robust_span=np.nan, active_frac=0.0, total_spikes=0, max_trials=0,
                       mean_first=np.nan, mean_last=np.nan, stability_ratio=np.nan, n_active_trials=0)

    # ensure mats are numpy arrays or None
    mats = []
    for m in (mat_R, mat_S):
        if m is None:
            mats.append(None)
        else:
            mats.append(np.asarray(m))
    mat_R, mat_S = mats

    # gather trial-wise active indices
    all_active_indices = []
    max_trials = 0
    for mat in (mat_R, mat_S):
        if mat is None:
            continue
        if getattr(mat, "ndim", 0) < 2 or mat.shape[1] == 0:
            continue
        ntr = mat.shape[1]
        if ntr > max_trials:
            max_trials = ntr
        counts = np.sum(mat, axis=0)
        act_idx = np.where(counts > 0)[0]
        all_active_indices.extend(act_idx.tolist())

    diagnostics['max_trials'] = int(max_trials)
    all_active_indices = np.array(all_active_indices) if len(all_active_indices) > 0 else np.array([])

    # robust span
    if max_trials > 0 and all_active_indices.size > 0:
        p5 = np.percentile(all_active_indices, 5)
        p95 = np.percentile(all_active_indices, 95)
        robust_span = (p95 - p5) / float(max_trials)
    else:
        robust_span = 0.0
    diagnostics['robust_span'] = float(robust_span)

    # active fraction
    if max_trials > 0:
        active_counts_per_trial = np.zeros(max_trials, dtype=int)
        for mat in (mat_R, mat_S):
            if mat is None:
                continue
            ntr = mat.shape[1]
            counts = np.sum(mat, axis=0)
            active_counts_per_trial[:ntr] += (counts > 0).astype(int)
        n_active_trials = int(np.sum(active_counts_per_trial > 0))
        active_frac = float(n_active_trials) / float(max_trials)
    else:
        active_frac = 0.0
        n_active_trials = 0
    diagnostics['active_frac'] = float(active_frac)
    diagnostics['n_active_trials'] = int(n_active_trials)

    # total spikes
    total_spikes = 0
    for mat in (mat_R, mat_S):
        if mat is None:
            continue
        try:
            total_spikes += int(np.sum(mat))
        except Exception:
            pass
    diagnostics['total_spikes'] = int(total_spikes)

    # Decide persistence: require robust_span >= span_thresh
    is_persistent = False
    if robust_span >= span_thresh:
        is_persistent = True

        # stability check using response window counts (fall back to whole matrix)
        all_trial_counts = []
        for mat in (mat_R, mat_S):
            if mat is None:
                continue
            try:
                start_idx = int(t_zeros + analysis_win[0] * fs)
                end_idx = int(t_zeros + analysis_win[1] * fs)
                start_idx = max(0, start_idx)
                end_idx = min(mat.shape[0], end_idx)
                if end_idx > start_idx:
                    c = np.sum(mat[start_idx:end_idx, :], axis=0)
                else:
                    c = np.sum(mat, axis=0)
            except Exception:
                c = np.sum(mat, axis=0)
            all_trial_counts.extend(np.asarray(c).flatten().tolist())

        all_trial_counts = np.array(all_trial_counts)
        n_total = len(all_trial_counts)

        if n_total >= min_trials_for_stability:
            n_third = int(n_total / 3)
            if n_third >= 1:
                mean_first = float(np.mean(all_trial_counts[:n_third]))
                mean_last = float(np.mean(all_trial_counts[-n_third:]))
                ratio = mean_first / (mean_last + 1e-9)
                diagnostics['mean_first'] = mean_first
                diagnostics['mean_last'] = mean_last
                diagnostics['stability_ratio'] = ratio
                # if large early -> non-persistent
                if (ratio > stability_ratio_thresh) and (mean_first > min_first_mean_for_exclusion):
                    is_persistent = False
    else:
        # not enough span -> non-persistent
        is_persistent = False

    return bool(is_persistent), diagnostics


# --- HELPER FUNCTIONS FOR BOOTSTRAP ANALYSIS ---
def sem(x):
    """Calculate standard error of the mean"""
    x = np.asarray(x, dtype=float)
    return np.std(x, ddof=1) / np.sqrt(len(x))

def bootstrap_evoked_ci_fast(baseline, response, nboot=2000, alpha=0.05, seed=None):
    """Fast vectorized bootstrap for mean difference with CI"""
    baseline = np.asarray(baseline, dtype=float)
    response = np.asarray(response, dtype=float)
    rng = np.random.default_rng(seed)
    # sample indices
    b_idx = rng.integers(0, len(baseline), size=(nboot, len(baseline)))
    r_idx = rng.integers(0, len(response), size=(nboot, len(response)))
    b_means = baseline[b_idx].mean(axis=1)
    r_means = response[r_idx].mean(axis=1)
    diffs = r_means - b_means
    ci_low, ci_high = np.percentile(diffs, [100*alpha/2, 100*(1-alpha/2)])
    return diffs.mean(), (ci_low, ci_high)

# --- CONFIGURE ANALYSIS PARAMETERS ---
ANALYSIS_WINDOW = [1.0, 5.0]  # Stimulus window in seconds (onset at 1.0s)

SESSIONS = [
    {
        'mouse': 'if44', 'day': '1',
        'mat_path': '/mnt/multiverse/homes/izzy/data/if44/day_1/analysis_1/if44_day_1_rateTablesPython_v7.mat',
        'tsv_path': '/mnt/multiverse/homes/izzy/data/if44/day_1/results_awake_cortex/phy_output/cluster_info.tsv',
        'spike_mat_path': '/mnt/multiverse/homes/izzy/data/if44/day_1/analysis_1/if44_day_1_SpikeMatrices.mat'
    },
    {
        'mouse': 'if46', 'day': '2',
        'mat_path': '/mnt/multiverse/homes/izzy/data/if46/day_2/analysis_1/if46_day_2_rateTablesPython_v7.mat',
        'tsv_path': '/mnt/multiverse/homes/izzy/data/if46/day_2/results_awake_cortex/phy_output/cluster_info.tsv',
        'spike_mat_path': '/mnt/multiverse/homes/izzy/data/if46/day_2/analysis_1/if46_day_2_SpikeMatrices.mat'
    },
    {
        'mouse': 'if47', 'day': '1',
        'mat_path': '/mnt/multiverse/homes/izzy/data/if47/day_1/analysis_1/if47_day_1_rateTablesPython_v7.mat',
        'tsv_path': '/mnt/multiverse/homes/izzy/data/if47/day_1/results_awake_cortex/phy_output/cluster_info.tsv',
        'spike_mat_path': '/mnt/multiverse/homes/izzy/data/if47/day_1/analysis_1/if47_day_1_SpikeMatrices.mat'
    },
    {
        'mouse': 'if48', 'day': '1',
        'mat_path': '/mnt/multiverse/homes/izzy/data/if48/day_1/analysis_1/if48_day_1_rateTablesPython_v7.mat',
        'tsv_path': '/mnt/multiverse/homes/izzy/data/if48/day_1/results_awake_cortex/phy_output/cluster_info.tsv',
        'spike_mat_path': '/mnt/multiverse/homes/izzy/data/if48/day_1/analysis_1/if48_day_1_SpikeMatrices.mat'
    }
]

def load_session_data(session):
    print(f"Processing {session['mouse']} day {session['day']}...")
    
    if not os.path.exists(session['mat_path']):
        print(f"Error: Mat file not found for {session['mouse']}")
        # return consistent 5-tuple
        return pd.DataFrame(), [], 0, 0, []
    
    # 1. Load Cluster Info (Depth and Cell Type)
    df_info = pd.read_csv(session['tsv_path'], sep='\t')
    df_info = df_info[df_info['group'] == 'good'] # Only curated 'good' clusters
    
    # 2. Load Rate Tables using Scipy (much better for -v7)
    data = scipy.io.loadmat(session['mat_path'], struct_as_record=False, squeeze_me=True)
    # The variable name we created in MATLAB was rateTables_for_python
    rt = data['rateTables_for_python']

    
    # The pipeline uses these throughout for indexing sample offsets
    # Define them at function scope so downstream blocks can use them reliably
    t_zeros = 30000
    fs = 30000

    # --- Helper to Extract Spike Data from HDF5 ---
    cluster_spike_data = {}

    with h5py.File(session['spike_mat_path'], 'r') as f:
        sm = f['SpikeMatrices']

        # Build idx -> cid map (defensive and supports different storage types)
        idx_to_cid = {}
        try:
            cids_ds = sm['ClusterID']
            # number of cluster entries (robust)
            n_clusters = cids_ds.shape[0] if cids_ds.shape[0] > cids_ds.shape[1] else cids_ds.shape[1]

            for i in range(n_clusters):
                try:
                    # obtain the stored cell: it might be a reference, or numeric scalar, or tiny dataset
                    raw = cids_ds[i, 0] if cids_ds.shape[0] > 1 else cids_ds[0, i]

                    # Case A: it's an HDF5 object reference (common)
                    if isinstance(raw, (h5py.Reference,)) or (hasattr(raw, 'dtype') and raw.dtype == h5py.ref_dtype):
                        try:
                            obj = f[raw]
                            cid_val = int(np.asarray(obj).flatten()[0])
                            idx_to_cid[i] = cid_val
                            continue
                        except Exception:
                            # fall through if deref failed
                            pass

                    # Case B: it's a numeric scalar/array (already the cluster id)
                    try:
                        rval = np.asarray(raw).flatten()
                        if rval.size > 0:
                            cid_val = int(rval[0])
                            idx_to_cid[i] = cid_val
                            continue
                    except Exception:
                        pass

                    # Case C: last-resort try to treat as dataset pointer
                    try:
                        obj = f[raw]
                        cid_val = int(np.asarray(obj).flatten()[0])
                        idx_to_cid[i] = cid_val
                    except Exception:
                        # give up on this entry
                        continue

                except Exception:
                    continue

        except Exception as e:
            print(f"  Error reading ClusterID mapping: {e}")
            # return consistent 5-tuple on failure
            return pd.DataFrame(), [], 0, 0, []

        # DEBUG: show sample mapping (safe even if map empty)
        sample_map = dict(list(idx_to_cid.items())[:10])
        print(f"  DEBUG idx->cid sample (first 10): {sample_map}")

        # Find rough/smooth block index (use cluster-0/root labels container)
        try:
            sl_ds = sm['StimulusLabels']
            # dereference cluster-0 labels container (common layout)
            c0_sl_ref = sl_ds[0, 0] if sl_ds.shape[0] > 1 else sl_ds[0, 0]
            c0_sl = f[c0_sl_ref]
        except Exception as e:
            print(f"  Error reading StimulusLabels container: {e}")
            return pd.DataFrame(), [], 0, 0, []

        block_idx = -1
        n_blocks = max(c0_sl.shape)
        for b in range(n_blocks):
            try:
                l_ref = c0_sl[0, b] if c0_sl.shape[0] == 1 else c0_sl[b, 0]
                l_ds = f[l_ref]
                # try nested pattern first
                try:
                    nested = l_ds[0, 0]
                    s_obj = f[nested]
                except Exception:
                    s_obj = l_ds
                s_str = _decode_h5_string(s_obj, f).lower()
                if ('rough' in s_str) or ('smooth' in s_str):
                    block_idx = b
                    break
            except Exception:
                continue

        if block_idx == -1:
            print("  Warning: Could not find Rough/Smooth block in SpikeMatrices.")
            return pd.DataFrame(), [], 0, 0, []

        # Build canonical block_labels (one-time)
        try:
            l_ref = c0_sl[0, block_idx] if c0_sl.shape[0] == 1 else c0_sl[block_idx, 0]
            l_ds = f[l_ref]
            block_labels = []
            for s in range(max(l_ds.shape)):
                try:
                    s_ref = l_ds[s, 0] if l_ds.shape[0] > 1 else l_ds[0, s]
                    s_obj = f[s_ref]
                except Exception:
                    s_obj = l_ds
                # sometimes nested refs inside each entry
                try:
                    nested = s_obj[0,0] if getattr(s_obj, "shape", None) else None
                    if nested is not None and (hasattr(nested, 'dtype') and nested.dtype == h5py.ref_dtype):
                        s_text = _decode_h5_string(f[nested], f)
                    else:
                        s_text = _decode_h5_string(s_obj, f)
                except Exception:
                    s_text = _decode_h5_string(s_obj, f)
                block_labels.append(s_text.lower())
        except Exception as e:
            print(f"  Error building block_labels: {e}")
            return pd.DataFrame(), [], 0, 0, []

        print("  Block-level stimulus labels (in order):", block_labels)

        # Now iterate clusters and use block_labels by index to map matrices
        spike_mat_ds = sm['SpikeMatrix']
        max_idx = max(idx_to_cid.keys()) if len(idx_to_cid) > 0 else -1

        for i in range(max_idx + 1):
            cid = idx_to_cid.get(i)
            if cid is None:
                continue
            if cid not in df_info['cluster_id'].values:
                continue

            # dereference this row's block container
            try:
                c_ref = spike_mat_ds[i, 0] if spike_mat_ds.shape[0] > 1 else spike_mat_ds[0, i]
                c_blocks = f[c_ref]
                block_data_ref = c_blocks[0, block_idx] if c_blocks.shape[0] > 1 else c_blocks[block_idx, 0]
                block_data = f[block_data_ref]
            except Exception:
                print(f"  Warning: cluster {cid} has no block_data for block {block_idx}")
                continue

            # collect matrices in index order
            stim_matrices = []
            n_stims = max(block_data.shape)
            for s in range(n_stims):
                try:
                    s_ref = block_data[s, 0] if block_data.shape[0] > 1 else block_data[0, s]
                    s_mat = f[s_ref]
                    stim_matrices.append(np.array(s_mat[:]))  # Time x Trials
                except Exception:
                    stim_matrices.append(None)

            # map based on canonical block_labels (index-based) using substring match
            mat_R = None
            mat_S = None
            stim_labels = []
            for s_idx, mat in enumerate(stim_matrices):
                lab = block_labels[s_idx] if s_idx < len(block_labels) else ""
                stim_labels.append(lab)
                if 'rough' in lab:
                    mat_R = mat
                elif 'smooth' in lab:
                    mat_S = mat

            # fallback if not found
            if mat_R is None or mat_S is None:
                if len(stim_matrices) >= 2:
                    mat_R = stim_matrices[0]
                    mat_S = stim_matrices[1]
                elif len(stim_matrices) == 1:
                    mat_R = stim_matrices[0]
                    mat_S = stim_matrices[0]

            cluster_spike_data[cid] = {'Rough': mat_R, 'Smooth': mat_S, 'labels': stim_labels}
    # end of with block

    # Continue with results initialization (must be at function indentation level)
    results = []
    excluded_ids = []
    unresponsive_ids = []
    total_persistent = 0
    total_responsive_persistent = 0

    # Iterate through clusters in the mat file
    for cluster_struct in rt:
        cid = int(cluster_struct.ClusterID)

        # Check if this cluster is in our 'good' curated list
        if cid not in df_info['cluster_id'].values:
            continue

        # Get metadata from TSV
        info_row = df_info[df_info['cluster_id'] == cid].iloc[0]
        depth = info_row['depth']
        cell_type = 'Unknown'
        if 'cell_type' in info_row and pd.notnull(info_row['cell_type']):
            cell_type = info_row['cell_type']
        if str(cell_type).strip() == '':
            cell_type = 'Unknown'
        
        # --- FILTERING FLAGS: initialize defaults for every cluster ---
        is_persistent = False
        is_responsive = False

        # Use the helper to compute persistence and get diagnostics
        is_persistent, persist_diag = compute_persistence(mat_R, mat_S, t_zeros=t_zeros, fs=fs, analysis_win=ANALYSIS_WINDOW)

        if not is_persistent:
            excluded_ids.append(cid)

    # Check Responsiveness (Bootstrap CI with SEM-based threshold) if persistent
            if is_persistent:

                # Parameters
                nboot = 2000
                alpha = 0.05
                k_sem = 2.0  # SEM multiplier
                abs_floor = 0.25  # Absolute minimum modulation (Hz)
                eps = 1e-12

                # Extract baseline and response rates for ANALYSIS_WINDOW
                t_zeros = 30000
                fs = 30000
                idx_base_start = 0
                idx_base_end = 30000

                # Response window from ANALYSIS_WINDOW
                idx_resp_start = t_zeros + int(ANALYSIS_WINDOW[0] * fs)
                idx_resp_end = t_zeros + int(ANALYSIS_WINDOW[1] * fs)

                # For each stimulus, extract trial-wise rates
                baseline_rates_list = []
                response_rates_list = []

                for mat in [mat_R, mat_S]:
                    if mat is None:
                        # fallback empty arrays
                        baseline_rates_list.append(np.array([]))
                        response_rates_list.append(np.array([]))
                        continue
                    # Baseline rates (per trial)
                    b_counts = np.sum(mat[idx_base_start:idx_base_end, :], axis=0)
                    b_rates = b_counts / 1.0  # Hz

                    # Response rates (per trial)
                    r_counts = np.sum(mat[idx_resp_start:idx_resp_end, :], axis=0)
                    r_dur = (ANALYSIS_WINDOW[1] - ANALYSIS_WINDOW[0])
                    r_rates = r_counts / r_dur  # Hz

                    baseline_rates_list.append(b_rates)
                    response_rates_list.append(r_rates)

                baseline_R = baseline_rates_list[0]
                response_R = response_rates_list[0]
                baseline_S = baseline_rates_list[1] if len(baseline_rates_list) > 1 else baseline_rates_list[0]
                response_S = response_rates_list[1] if len(response_rates_list) > 1 else response_rates_list[0]

                # If either baseline or response arrays are empty, mark as unresponsive/exclude
                if baseline_R.size == 0 or response_R.size == 0:
                    unresponsive_ids.append(cid)
                    continue

                # Compute evoked responses
                evoked_R = np.mean(response_R) - np.mean(baseline_R)
                evoked_S = np.mean(response_S) - np.mean(baseline_S)

                # Compute SEM for baseline (trial variability)
                sem_R = sem(baseline_R)
                sem_S = sem(baseline_S)

                # Bootstrap CI for each stimulus
                seed_base = 42
                mean_r, (ci_low_r, ci_high_r) = bootstrap_evoked_ci_fast(
                    baseline_R, response_R, nboot=nboot, alpha=alpha, seed=seed_base
                )
                mean_s, (ci_low_s, ci_high_s) = bootstrap_evoked_ci_fast(
                    baseline_S, response_S, nboot=nboot, alpha=alpha, seed=seed_base + 1000
                )

                # Statistical significance: CI excludes zero
                sig_R = (ci_low_r > 0) or (ci_high_r < 0)
                sig_S = (ci_low_s > 0) or (ci_high_s < 0)

                # Magnitude threshold: SEM-based
                mag_R = np.abs(evoked_R) > max(k_sem * sem_R, abs_floor)
                mag_S = np.abs(evoked_S) > max(k_sem * sem_S, abs_floor)

                # Responsive if BOTH significant AND magnitude threshold met
                responsive_R = sig_R and mag_R
                responsive_S = sig_S and mag_S
                responsive_either = responsive_R or responsive_S

                if responsive_either:
                    is_responsive = True
                    total_responsive_persistent += 1
            else:
                # Fallback if no spike data found (shouldn't happen with correct HDF5 logic)
                print(f"  Warning: No spike data found for Cluster {cid}")
                excluded_ids.append(cid)

            # Skip if not responsive
            if not is_responsive:
                unresponsive_ids.append(cid)
                continue

        # --- TSI CALCULATION (SpikeMatrices-based, robust) ---
        # Build a default result row; we'll fill fields as we compute them.
        result_row = {
            'mouse': session['mouse'],
            'cluster_id': cid,
            'depth': depth,
            'cell_type': cell_type,
            'tsi': np.nan,
            'tsi_pos': np.nan,
            'tsi_abs': np.nan,
            'method': None,
            'chosen_run': None,
            'time_run_start_s': np.nan,
            'time_run_end_s': np.nan,
            'evoked_r_run': np.nan,
            'evoked_s_run': np.nan
        }

        try:
            # Use the spike matrices we preloaded
            entry = cluster_spike_data.get(cid, None)
            if entry is None or len(entry) == 0:
                # no spike matrices available for this cluster -> append NaN row
                results.append(result_row)
            else:
                mat_R = entry['Rough']
                mat_S = entry['Smooth']

                # Windowing parameters (match RateTable default binning)
                WIN_MS = 50
                STEP_MS = 50
                win_samples = int((WIN_MS / 1000.0) * fs)
                step_samps = int((STEP_MS / 1000.0) * fs)
                resp_start_idx = int(t_zeros + ANALYSIS_WINDOW[0] * fs)
                resp_end_idx   = int(t_zeros + ANALYSIS_WINDOW[1] * fs)

                # safety: require at least one full window in analysis window
                if resp_end_idx - resp_start_idx < win_samples:
                    results.append(result_row)
                else:
                    starts = np.arange(resp_start_idx, resp_end_idx - win_samples + 1, step_samps)
                    windows = [(int(s), int(s + win_samples)) for s in starts]
                    win_dur_s = WIN_MS / 1000.0
                    n_windows = len(windows)

                    # compute trial-wise rates per window -> shape (n_windows, n_trials)
                    def compute_rates(mat):
                        rates = []
                        for (s, e) in windows:
                            counts = np.sum(mat[s:e, :], axis=0)
                            rates.append(counts / win_dur_s)
                        return np.vstack(rates)

                    trial_rates_R = compute_rates(mat_R)
                    trial_rates_S = compute_rates(mat_S)

                    # baseline per-trial from -1.0 to 0.0 (assumes t_zeros marks sample at 0s)
                    base_start = 0
                    base_end = t_zeros
                    baseline_R_trials = np.sum(mat_R[base_start:base_end, :], axis=0) / ((base_end - base_start) / fs)
                    baseline_S_trials = np.sum(mat_S[base_start:base_end, :], axis=0) / ((base_end - base_start) / fs)

                    # evoked per window (mean across trials minus baseline mean)
                    evoked_R_w = trial_rates_R.mean(axis=1) - baseline_R_trials.mean()
                    evoked_S_w = trial_rates_S.mean(axis=1) - baseline_S_trials.mean()

                    # per-window responsiveness decisions
                    responsive_R = np.zeros(n_windows, dtype=bool)
                    responsive_S = np.zeros(n_windows, dtype=bool)

                    # use the same params you used earlier
                    try:
                        nboot  # noqa: F821
                    except NameError:
                        nboot = 2000
                    try:
                        alpha
                    except NameError:
                        alpha = 0.05
                    try:
                        k_sem
                    except NameError:
                        k_sem = 2.0
                    try:
                        abs_floor
                    except NameError:
                        abs_floor = 0.25

                    # consecutive bins requirement (tweakable)
                    MIN_CONSECUTIVE_BINS = 2

                    # per-window testing
                    for wi in range(n_windows):
                        rR = trial_rates_R[wi, :]
                        rS = trial_rates_S[wi, :]

                        # bootstrap CI (function returns (mean, (low, high)))
                        mean_r, (ci_low_r, ci_high_r) = bootstrap_evoked_ci_fast(
                            baseline_R_trials, rR, nboot=nboot, alpha=alpha, seed=42 + wi
                        )
                        mean_s, (ci_low_s, ci_high_s) = bootstrap_evoked_ci_fast(
                            baseline_S_trials, rS, nboot=nboot, alpha=alpha, seed=1000 + wi
                        )

                        sigR = (ci_low_r > 0) or (ci_high_r < 0)
                        sigS = (ci_low_s > 0) or (ci_high_s < 0)

                        semR = sem(baseline_R_trials)
                        semS = sem(baseline_S_trials)
                        magR = np.abs(evoked_R_w[wi]) > max(k_sem * semR, abs_floor)
                        magS = np.abs(evoked_S_w[wi]) > max(k_sem * semS, abs_floor)

                        responsive_R[wi] = (sigR and magR)
                        responsive_S[wi] = (sigS and magS)

                    either_resp = responsive_R | responsive_S

                    # find contiguous runs of responsive windows (>= MIN_CONSECUTIVE_BINS)
                    def find_runs(bool_arr, min_len):
                        runs = []
                        i = 0
                        n = len(bool_arr)
                        while i < n:
                            if bool_arr[i]:
                                j = i
                                while j + 1 < n and bool_arr[j + 1]:
                                    j += 1
                                if (j - i + 1) >= min_len:
                                    runs.append((i, j))
                                i = j + 1
                            else:
                                i += 1
                        return runs

                    runs = find_runs(either_resp, MIN_CONSECUTIVE_BINS)

                    if len(runs) == 0:
                        # no valid responsive run -> keep tsi as NaN
                        results.append(result_row)
                    else:
                        # pick best run by largest mean |R - S|
                        best_run = None
                        best_score = -np.inf
                        for (a, b) in runs:
                            mean_r = evoked_R_w[a:b+1].mean()
                            mean_s = evoked_S_w[a:b+1].mean()
                            score = np.abs(mean_r - mean_s)
                            if score > best_score:
                                best_score = score
                                best_run = (a, b)

                        a, b = best_run
                        r_evoked = float(evoked_R_w[a:b+1].mean())
                        s_evoked = float(evoked_S_w[a:b+1].mean())

                        # compute both TSI variants
                        tsi_pos = np.nan
                        if (r_evoked > 0) and (s_evoked > 0):
                            denom_pos = r_evoked + s_evoked
                            tsi_pos = (r_evoked - s_evoked) / denom_pos if denom_pos != 0 else np.nan

                        denom_abs = np.abs(r_evoked) + np.abs(s_evoked)
                        tsi_abs = (r_evoked - s_evoked) / denom_abs if denom_abs != 0 else np.nan

                        # decide which to record (prefer pos when available; change if you prefer abs)
                        tsi_final = tsi_pos if (not np.isnan(tsi_pos)) else tsi_abs

                        # fill result_row fields and append
                        result_row.update({
                            'tsi': tsi_final,
                            'tsi_pos': tsi_pos,
                            'tsi_abs': tsi_abs,
                            'method': f'run_{a}_{b}',
                            'chosen_run': (int(a), int(b)),
                            'time_run_start_s': (((windows[a][0] + windows[a][1]) / 2.0) - t_zeros) / fs,
                            'time_run_end_s':   (((windows[b][0] + windows[b][1]) / 2.0) - t_zeros) / fs,
                            'evoked_r_run': r_evoked,
                            'evoked_s_run': s_evoked
                        })
                        results.append(result_row)

        except Exception as e:
            print(f"Warning: error computing TSI for cluster {cid}: {e}")
            results.append(result_row)

    return pd.DataFrame(results), excluded_ids, total_persistent, total_responsive_persistent, unresponsive_ids


# --- EXECUTE AGGREGATION ---
all_results = []
all_excluded = []
all_unresponsive = []
count_persistent = 0
count_responsive = 0

# for s in SESSIONS:
#    df, excluded, n_persist, n_resp, unresp = load_session_data(s)
s = SESSIONS[1]  # if46
df, excluded, n_persist, n_resp, unresp = load_session_data(s)
print(df.head())
all_results.append(df)

# Store excluded with mouse name for reporting
for cid in excluded:
    all_excluded.append(f"{s['mouse']} Day {s['day']}: Cluster {cid}")

for cid in unresp:
    all_unresponsive.append(f"{s['mouse']} Day {s['day']}: Cluster {cid}")

count_persistent += n_persist
count_responsive += n_resp

full_df = pd.concat(all_results, ignore_index=True)

# --- REPORTING ---
print("\n" + "="*40)
print("       FILTERING REPORT")
print("="*40)
print(f"Total Persistent Clusters: {count_persistent}")
print(f"Non-Persistent (Excluded): {len(all_excluded)}")
if len(all_excluded) > 0:
    print("Excluded Cluster IDs:")
    for ex in all_excluded:
        print(f"  - {ex}")

if count_persistent > 0:
    pct_resp = (count_responsive / count_persistent) * 100
    print(f"\nResponsiveness:")
    print(f"  Responsive Clusters: {count_responsive}")
    print(f"  Unresponsive Clusters: {len(all_unresponsive)}")
    print(f"  Percentage Responsive: {pct_resp:.2f}%")

    if len(all_unresponsive) > 0:
        print("\nUnresponsive Cluster IDs:")
        for un in all_unresponsive:
            print(f"  - {un}")
else:
    print("\nNo persistent clusters found!")

print(f"\nFinal Clusters for Plotting: {len(full_df)}")
print("="*40 + "\n")

if full_df.empty:
    print("\nError: No clusters remained after filtering.")
else:
    # --- PLOTTING ---
    plt.figure(figsize=(10, 8))
    sns.set_style("whitegrid")

    # Define a custom color palette for cell types
    palette = {'RS': '#E74C3C', 'FS': '#3498DB', 'Intermediate': '#F1C40F', 'Unknown': '#BDC3C7'}

    scatter = sns.scatterplot(
        data=full_df,
        x='tsi',
        y='depth',
        hue='cell_type',
        style='mouse',
        s=120,
        alpha=0.75,
        palette=palette,
        edgecolor='w',
        linewidth=0.5
    )

    plt.axvline(0, color='black', linestyle='-', alpha=0.3, linewidth=1)
    # Add selectivity thresholds
    plt.axvline(0.33, color='gray', linestyle='--', alpha=0.4, linewidth=0.8)
    plt.axvline(-0.33, color='gray', linestyle='--', alpha=0.4, linewidth=0.8)
    plt.axvline(0.5, color='gray', linestyle=':', alpha=0.4, linewidth=0.8)
    plt.axvline(-0.5, color='gray', linestyle=':', alpha=0.4, linewidth=0.8)

    plt.xlim(-1, 1)

    # Add textual labels for preference
    plt.text(-0.95, plt.gca().get_ylim()[0], '← Smooth Preference',
             ha='left', va='bottom', fontsize=10, fontweight='bold', alpha=0.6)
    plt.text(0.95, plt.gca().get_ylim()[0], 'Rough Preference →',
             ha='right', va='bottom', fontsize=10, fontweight='bold', alpha=0.6)

    # Final touches
    plt.title(f"Texture Selectivity Index (Evoked, Non-Responsive Excluded) vs. Depth\n(n={len(full_df)} clusters from {full_df['mouse'].nunique()} mice)", fontsize=14)
    plt.xlabel("Evoked Selectivity Index: ((R-B) - (S-B)) / ((R-B) + (S-B))", fontsize=12)
    plt.ylabel("Depth (µm)", fontsize=12)
    plt.gca().invert_yaxis()  # Surface at top

    # Put legend outside for clarity
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)

    output_png = "texture_selectivity_agg.png"
    plt.tight_layout()
    plt.savefig(output_png, dpi=300)

    full_df.to_csv("texture_selectivity_results.csv", index=False)

    print(f"\nSUCCESS!")
    print(f"Final plot saved to: {output_png}")
    print(f"Data summary saved to: texture_selectivity_results.csv")

# trimmed_aggregate_tsi_with_persistence.py
import os
import numpy as np
import pandas as pd
import scipy.io
import h5py
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------
# CONFIG
# -----------------------
SESSIONS = [
    {
        'mouse': 'if44', 'day': '1',
        'mat_path': '/mnt/multiverse/homes/izzy/data/if44/day_1/analysis_1/if44_day_1_rateTablesPython_v7.mat',
        'tsv_path': '/mnt/multiverse/homes/izzy/data/if44/day_1/results_awake_cortex/phy_output/cluster_info.tsv',
        'spike_mat_path': '/mnt/multiverse/homes/izzy/data/if44/day_1/analysis_1/if44_day_1_SpikeMatrices.mat'
    },
    # Add other sessions as needed...
]

# Analysis params (easy to change)
FS = 30000                     # samples per second in SpikeMatrices
T0_OFFSET = 30000              # index offset aligning 0s baseline
RESP_START = 1.0               # stimulus on at 1.0s
RESP_END = 5.0                 # stimulus off at 5.0s
WIN_MS = 50                    # window size in ms (50 ms)
STEP_MS = 50                   # non-overlapping windows
NBOOT = 1000                   # bootstrap samples (vectorized)
ALPHA = 0.05                   # bootstrap CI alpha
K_SEM = 2.0                    # SEM multiplier
ABS_FLOOR = 0.25               # absolute modulation floor (Hz)
MIN_CONSECUTIVE_BINS = 2       # require >=2 consecutive responsive bins
RNG_SEED = 42                  # reproducibility

OUTPUT_CSV = "texture_selectivity_results_trimmed_with_persistence.csv"
PLOT_PNG = "texture_selectivity_trimmed_with_persistence.png"

# -----------------------
# HELPERS
# -----------------------
def sem(x):
    x = np.asarray(x, dtype=float)
    if len(x) <= 1:
        return np.nan
    return np.std(x, ddof=1) / np.sqrt(len(x))

def bootstrap_evoked_ci_fast(baseline_vec, response_vec, nboot=1000, alpha=0.05, rng=None):
    """
    Vectorized bootstrap: returns (boot_mean, ci_low, ci_high)
    baseline_vec: (n_trials_b,)
    response_vec: (n_trials_r,)
    rng: numpy Generator
    """
    baseline_vec = np.asarray(baseline_vec, dtype=float)
    response_vec = np.asarray(response_vec, dtype=float)
    n_b = baseline_vec.shape[0]
    n_r = response_vec.shape[0]
    if rng is None:
        rng = np.random.default_rng()

    # draw indices: shape (nboot, n_samples)
    b_idx = rng.integers(0, n_b, size=(nboot, n_b))
    r_idx = rng.integers(0, n_r, size=(nboot, n_r))

    b_means = baseline_vec[b_idx].mean(axis=1)
    r_means = response_vec[r_idx].mean(axis=1)
    diffs = r_means - b_means

    ci_low, ci_high = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return diffs.mean(), ci_low, ci_high

def sliding_windows_indices(fs, win_ms, step_ms, resp_start, resp_end, t0_offset):
    win_samples = int((win_ms / 1000.0) * fs)
    step_samps = int((step_ms / 1000.0) * fs)
    start = int(t0_offset + resp_start * fs)
    end = int(t0_offset + resp_end * fs)
    starts = np.arange(start, end - win_samples + 1, step_samps)
    return [(int(s), int(s + win_samples)) for s in starts]

def compute_trial_rates_for_windows(mat, windows, win_dur_s):
    """
    mat: Time x Trials (binary counts)
    windows: list of (start_idx, end_idx)
    returns: array shape (n_windows, n_trials) of rates (Hz)
    """
    rates = []
    for (s, e) in windows:
        counts = np.sum(mat[s:e, :], axis=0)
        rates.append(counts / win_dur_s)
    return np.vstack(rates)  # (n_windows, n_trials)

def find_contiguous_runs(bool_array, min_length=2):
    runs = []
    n = len(bool_array)
    i = 0
    while i < n:
        if bool_array[i]:
            j = i
            while j+1 < n and bool_array[j+1]:
                j += 1
            if (j - i + 1) >= min_length:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs

# -----------------------
# Persistence / stability filter (user requested)
# -----------------------
def is_persistent_cluster(mats, span_thresh=0.75, drop_ratio_thresh=5.0, min_first_mean=0.5, fs=FS, t0_offset=T0_OFFSET):
    """
    mats: list of stimulus matrices [mat_R, mat_S, ...] each Time x Trials
    Returns True if cluster passes persistence/stability filters, False to exclude.
    """
    all_active_indices = []
    max_trials = 0
    total_counts_concat = []

    for mat in mats:
        # mat is Time x Trials
        n_trials = mat.shape[1]
        max_trials = max(max_trials, n_trials)
        counts = np.sum(mat, axis=0)  # total counts per trial
        active_idx = np.where(counts > 0)[0]
        all_active_indices.extend(active_idx.tolist())
        total_counts_concat.extend(counts.tolist())

    if len(all_active_indices) == 0:
        return False  # silent

    all_active_indices = np.array(all_active_indices)
    p5 = np.percentile(all_active_indices, 5)
    p95 = np.percentile(all_active_indices, 95)
    if max_trials <= 0:
        return False
    robust_span = (p95 - p5) / float(max_trials)

    if robust_span < span_thresh:
        return False

    # stability: compute mean first third vs last third on concatenated per-trial counts
    total_counts_concat = np.array(total_counts_concat)
    if total_counts_concat.size < 10:
        # too few trials to judge stability robustly; accept
        return True

    n_total = len(total_counts_concat)
    n_third = max(1, int(n_total // 3))
    mean_first = total_counts_concat[:n_third].mean()
    mean_last = total_counts_concat[-n_third:].mean()
    eps = 1e-9
    ratio = mean_first / (mean_last + eps)
    if (ratio > drop_ratio_thresh) and (mean_first > min_first_mean):
        return False

    return True

# -----------------------
# SpikeMatrices loader (robust)
# -----------------------
def load_spike_matrices(session):
    """
    Returns:
      cluster_spike_data: dict cid -> list of stim mats [mat_R, mat_S, ...] (Time x Trials)
      df_info: cluster info dataframe (filtered to 'good' if present)
    """
    if not os.path.exists(session['tsv_path']):
        raise FileNotFoundError(f"TSV not found: {session['tsv_path']}")
    df_info = pd.read_csv(session['tsv_path'], sep='\t')
    if 'group' in df_info.columns:
        try:
            df_info = df_info[df_info['group'] == 'good']
        except Exception:
            pass

    if not os.path.exists(session['spike_mat_path']):
        raise FileNotFoundError(f"SpikeMatrices not found: {session['spike_mat_path']}")

    cluster_spike_data = {}
    with h5py.File(session['spike_mat_path'], 'r') as f:
        sm = f['SpikeMatrices']

        # Cluster IDs
        cids_ds = sm['ClusterID']
        n_clusters = cids_ds.shape[0] if cids_ds.shape[0] > cids_ds.shape[1] else cids_ds.shape[1]
        idx_to_cid = {}
        for i in range(n_clusters):
            try:
                ref = cids_ds[i, 0] if cids_ds.shape[0] > 1 else cids_ds[0, i]
                obj = f[ref]
                cid_val = int(obj[0, 0])
                idx_to_cid[i] = cid_val
            except Exception:
                try:
                    idx_to_cid[i] = int(cids_ds[i])
                except Exception:
                    pass

        # find rough/smooth block index
        block_idx = -1
        sl_ds = sm.get('StimulusLabels', None)
        if sl_ds is not None:
            try:
                c0_sl_ref = sl_ds[0, 0] if sl_ds.shape[0] > 1 else sl_ds[0]
                c0_sl = f[c0_sl_ref]
                for b in range(max(c0_sl.shape)):
                    try:
                        l_ref = c0_sl[0, b] if c0_sl.shape[0]==1 else c0_sl[b, 0]
                        l_ds = f[l_ref]
                        if l_ds.shape[0] > 0:
                            s_ref = l_ds[0, 0] if l_ds.shape[0] > 1 else l_ds[0]
                            s_obj = f[s_ref]
                            s_str = "".join([chr(x) for x in s_obj[:].flatten()])
                            if ('rough' in s_str.lower()) or ('smooth' in s_str.lower()):
                                block_idx = b
                                break
                    except Exception:
                        continue
            except Exception:
                block_idx = -1

        if block_idx == -1:
            block_idx = 0  # fallback

        # Extract SpikeMatrix per cluster for that block
        spike_mat_ds = sm['SpikeMatrix']
        for i in range(n_clusters):
            cid = idx_to_cid.get(i, None)
            if cid is None:
                continue
            try:
                c_ref = spike_mat_ds[i, 0] if spike_mat_ds.shape[0] > 1 else spike_mat_ds[0, i]
                c_blocks = f[c_ref]
                block_data_ref = c_blocks[0, block_idx]
                block_data = f[block_data_ref]
                stim_matrices = []
                for s in range(max(block_data.shape)):
                    try:
                        s_ref = block_data[s, 0] if block_data.shape[0] > 1 else block_data[0, s]
                        s_mat = f[s_ref]
                        stim_matrices.append(s_mat[:])  # Time x Trials
                    except Exception:
                        pass
                if len(stim_matrices) > 0:
                    cluster_spike_data[cid] = stim_matrices
            except Exception:
                continue

    return cluster_spike_data, df_info

# -----------------------
# Per-cluster evaluation (uses spike matrices)
# -----------------------
def evaluate_cluster_tsI_from_spikematrices(cid, mats, depth, cell_type,
                                            fs=FS, t0_offset=T0_OFFSET,
                                            resp_start=RESP_START, resp_end=RESP_END,
                                            win_ms=WIN_MS, step_ms=STEP_MS,
                                            nboot=NBOOT, alpha=ALPHA,
                                            k_sem=K_SEM, abs_floor=ABS_FLOOR,
                                            min_consecutive=MIN_CONSECUTIVE_BINS,
                                            rng=None):
    out = {
        'cid': cid, 'depth': depth, 'cell_type': cell_type,
        'tsi': np.nan, 'method': None, 'chosen_run': None,
        'n_windows': 0, 'n_trials_R': 0, 'n_trials_S': 0,
        'responsive_runs': []
    }

    if not mats or len(mats) < 1:
        return out

    windows = sliding_windows_indices(fs, win_ms, step_ms, resp_start, resp_end, t0_offset)
    win_dur_s = win_ms / 1000.0
    centers = np.array([((s+e)/2 - t0_offset)/fs for s, e in windows])
    out['n_windows'] = len(windows)

    # trial rates arrays
    trial_rates_R = compute_trial_rates_for_windows(mats[0], windows, win_dur_s)
    n_w, n_trials_R = trial_rates_R.shape
    out['n_trials_R'] = n_trials_R
    if len(mats) > 1:
        trial_rates_S = compute_trial_rates_for_windows(mats[1], windows, win_dur_s)
        out['n_trials_S'] = trial_rates_S.shape[1]
    else:
        trial_rates_S = np.zeros_like(trial_rates_R)

    # baseline per-trial
    b_start = 0
    b_end = t0_offset
    baseline_R_trials = np.sum(mats[0][b_start:b_end, :], axis=0) / (b_end / fs)
    baseline_S_trials = np.sum(mats[1][b_start:b_end, :], axis=0) / (b_end / fs) if len(mats) > 1 else baseline_R_trials

    # evoked per window
    evoked_R_w = trial_rates_R.mean(axis=1) - baseline_R_trials.mean()
    evoked_S_w = trial_rates_S.mean(axis=1) - baseline_S_trials.mean()

    # per-window responsivity
    responsive_R = np.zeros(n_w, dtype=bool)
    responsive_S = np.zeros(n_w, dtype=bool)
    if rng is None:
        rng = np.random.default_rng()

    for wi in range(n_w):
        rR = trial_rates_R[wi, :]
        rS = trial_rates_S[wi, :]

        _, ci_low_r, ci_high_r = bootstrap_evoked_ci_fast(baseline_R_trials, rR, nboot=nboot, alpha=alpha, rng=rng)
        _, ci_low_s, ci_high_s = bootstrap_evoked_ci_fast(baseline_S_trials, rS, nboot=nboot, alpha=alpha, rng=rng)

        sigR = (ci_low_r > 0) or (ci_high_r < 0)
        sigS = (ci_low_s > 0) or (ci_high_s < 0)

        semR = sem(baseline_R_trials)
        semS = sem(baseline_S_trials)
        magR = np.abs(evoked_R_w[wi]) > max(k_sem * semR, abs_floor)
        magS = np.abs(evoked_S_w[wi]) > max(k_sem * semS, abs_floor)

        responsive_R[wi] = (sigR and magR)
        responsive_S[wi] = (sigS and magS)

    either_resp = responsive_R | responsive_S
    runs = find_contiguous_runs(either_resp, min_length=min_consecutive)
    out['responsive_runs'] = runs

    if len(runs) == 0:
        out['method'] = 'no_valid_run'
        return out

    # pick best run by largest mean |R - S|
    best_score = -np.inf
    best_run = None
    for (a, b) in runs:
        mean_r = evoked_R_w[a:b+1].mean()
        mean_s = evoked_S_w[a:b+1].mean()
        score = np.abs(mean_r - mean_s)
        if score > best_score:
            best_score = score
            best_run = (a, b)

    if best_run is None:
        out['method'] = 'no_best_run_found'
        return out

    a, b = best_run
    r_evoked = evoked_R_w[a:b+1].mean()
    s_evoked = evoked_S_w[a:b+1].mean()
    denom = np.abs(r_evoked) + np.abs(s_evoked)
    if denom == 0:
        out['method'] = 'denom_zero'
        return out

    tsi = (r_evoked - s_evoked) / denom
    out.update({
        'tsi': float(tsi),
        'method': f'run_{a}_{b}',
        'chosen_run': (int(a), int(b)),
        'time_run_start_s': float(centers[a]),
        'time_run_end_s': float(centers[b]),
        'evoked_r_run': float(r_evoked),
        'evoked_s_run': float(s_evoked)
    })
    return out

# -----------------------
# AGGREGATION
# -----------------------
def run_aggregate_analysis(sessions, out_csv=OUTPUT_CSV, plot_png=PLOT_PNG):
    all_results = []
    excluded_clusters = []
    rng = np.random.default_rng(RNG_SEED)

    for session in sessions:
        print(f"\nProcessing session: {session['mouse']} day {session['day']} ...")
        try:
            cluster_spike_data, df_info = load_spike_matrices(session)
        except Exception as e:
            print(f"  Error loading spike matrices: {e}")
            continue

        # get cluster list (rateTables ordering if available)
        if os.path.exists(session.get('mat_path', '')): 
            try:
                mat = scipy.io.loadmat(session['mat_path'], struct_as_record=False, squeeze_me=True)
                rt = mat.get('rateTables_for_python', [])
            except Exception:
                rt = []
        else:
            rt = []

        cluster_ids_to_iterate = []
        if len(rt) > 0:
            try:
                for cs in rt:
                    cid = int(cs.ClusterID)
                    cluster_ids_to_iterate.append(cid)
            except Exception:
                cluster_ids_to_iterate = list(cluster_spike_data.keys())
        else:
            cluster_ids_to_iterate = list(cluster_spike_data.keys())

        good_cids = set(df_info['cluster_id'].values) if (isinstance(df_info, pd.DataFrame) and 'cluster_id' in df_info.columns) else None

        for cid in cluster_ids_to_iterate:
            if good_cids is not None and cid not in good_cids:
                continue
            mats = cluster_spike_data.get(cid, None)
            if mats is None:
                continue

            # persistence + stability filter
            keep = is_persistent_cluster(mats, span_thresh=0.75, drop_ratio_thresh=5.0, min_first_mean=0.5, fs=FS, t0_offset=T0_OFFSET)
            if not keep:
                excluded_clusters.append({'mouse': session['mouse'], 'day': session['day'], 'cid': cid, 'reason': 'persistence_fail'})
                continue

            # metadata
            depth = np.nan
            cell_type = 'Unknown'
            try:
                row = df_info[df_info['cluster_id'] == cid].iloc[0]
                depth = row.get('depth', np.nan)
                if 'cell_type' in row and pd.notnull(row['cell_type']):
                    cell_type = row['cell_type'] if str(row['cell_type']).strip() != '' else 'Unknown'
            except Exception:
                pass

            # evaluate TSI
            res = evaluate_cluster_tsI_from_spikematrices(
                cid, mats, depth, cell_type, fs=FS, t0_offset=T0_OFFSET,
                resp_start=RESP_START, resp_end=RESP_END,
                win_ms=WIN_MS, step_ms=STEP_MS,
                nboot=NBOOT, alpha=ALPHA,
                k_sem=K_SEM, abs_floor=ABS_FLOOR,
                min_consecutive=MIN_CONSECUTIVE_BINS,
                rng=rng
            )
            res['mouse'] = session['mouse']
            res['day'] = session['day']
            all_results.append(res)

    df_out = pd.DataFrame(all_results)
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved results to {out_csv}")

    # save excluded list
    df_excl = pd.DataFrame(excluded_clusters)
    excl_csv = out_csv.replace('.csv', '_excluded.csv')
    df_excl.to_csv(excl_csv, index=False)
    print(f"Saved excluded clusters to {excl_csv} (count={len(df_excl)})")

    # plotting
    df_plot = df_out.dropna(subset=['tsi']).copy()
    if not df_plot.empty:
        plt.figure(figsize=(10, 8))
        sns.set_style("whitegrid")
        palette = {'RS': '#E74C3C', 'FS': '#3498DB', 'Intermediate': '#F1C40F', 'Unknown': '#7f7f7f'}
        sns.scatterplot(data=df_plot, x='tsi', y='depth', hue='cell_type', style='mouse',
                        s=90, alpha=0.85, palette=palette, edgecolor='w', linewidth=0.4)
        plt.gca().invert_yaxis()
        plt.axvline(0, color='k', alpha=0.3)
        plt.xlim(-1, 1)
        plt.xlabel("TSI ((R-B)-(S-B))/((R-B)+(S-B))")
        plt.ylabel("Depth (µm)")
        plt.title(f"Texture Selectivity (n={len(df_plot)})")
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(plot_png, dpi=300)
        print(f"Saved plot to {plot_png}")
    else:
        print("No responsive clusters found to plot.")

    return df_out, df_excl

# -----------------------
# Run (if script executed)
# -----------------------
if __name__ == "__main__":
    df_results, df_excluded = run_aggregate_analysis(SESSIONS)
    print("\nDone.")

import os, h5py, numpy as np
import pickle
from spike_pipeline.metrics import compute_persistence_robust
from spike_pipeline.metrics import compute_responsiveness_binned
from spike_pipeline.metrics import compute_tsi_between_diags
import pandas as pd
from pprint import pprint
import csv
import json

mice = [
    dict(mouse="if46", day=2),
    dict(mouse="if47", day=1),
    dict(mouse="if48", day=1),
]


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that converts numpy scalars/arrays to native Python types."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

# Helper function to decode h5 string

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


for m in mice:
    mouse = m['mouse']
    day = m['day']
    analysis = 1
    spike_path = f"/mnt/multiverse/homes/izzy/data/{mouse}/day_{day}/analysis_{analysis}/{mouse}_day_{day}_SpikeMatrices.mat"
    assert os.path.exists(spike_path), "SpikeMatrices.mat not found for {mouse} day {day} analysis {analysis}"

    # ---incrementally build the results list---
    OUT_ALL_CSV = f"all_clusters_running_{mouse}_day{day}.csv"   # one-row-per-cluster CSV written incrementally
    OUT_ALL_PKL = f"all_clusters_running_{mouse}_day{day}.pkl"   # periodic pickle of full rows
    PICKLE_FLUSH_EVERY = 10                              # how often to pickle (in clusters)

    # prepare CSV header and create file (overwrite if exists)
    all_fieldnames = [
        'mouse','cluster_id','depth','cell_type',
        'has_R','has_S','n_trials_R','n_trials_S',
        'resp_R','resp_S','is_responsive',
        'evoked_r','evoked_s','tsi_by_bin', 'bin_centers', 'tsi_gated',
        'sem_r','sem_s','pval_r','pval_s',
        'ci_low_r','ci_high_r','ci_low_s','ci_high_s',
        'mag_ok_r','mag_ok_s','baseline_mean_r','baseline_mean_s',
        'status','reason',
        'diag_R_repr','diag_S_repr', 'tsi_by_bin_repr', 'bin_centers_repr'
    ]

    # initialize incremental storage file (overwrite earlier run)
    with open(OUT_ALL_CSV, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=all_fieldnames)
        writer.writeheader()

    results_all = []   # will hold dicts for each cluster (pickled periodically)

    with h5py.File(spike_path, 'r') as f:
        sm = f['SpikeMatrices']
        # 1) map index -> cluster id by dereferencing each ref
        idx_to_cid = {}
        cids_ds = sm['ClusterID']
        n_cids = cids_ds.shape[0] if getattr(cids_ds, 'shape', None) else 0
        for i in range(n_cids):
            try:
                ref = cids_ds[i, 0] if getattr(cids_ds, 'ndim', 0) > 1 else cids_ds[i]
                obj = f[ref]            # dereference
                val_arr = np.asarray(obj).flatten()
                if val_arr.size > 0:
                    idx_to_cid[i] = int(val_arr[0])
            except Exception as e:
                # skip problematic entries
                continue

        print(f"[{mouse} day {day}] Mapped {len(idx_to_cid)} indices -> CIDs (sample): {dict(list(idx_to_cid.items())[:10])}")

        # 2) find block index containing 'rough' or 'smooth'
        block_idx = -1
        sl_ds = sm['StimulusLabels']
        # dereference container
        try:
            c0_ref = sl_ds[0,0] if getattr(sl_ds,'ndim',0)>1 else sl_ds[0]
            c0_sl = f[c0_ref]
        except Exception:
            c0_sl = sl_ds
     
        n_blocks = max(getattr(c0_sl,'shape',(0,))[0], getattr(c0_sl,'shape',(0,))[1])
        block_labels = []
        for b in range(n_blocks):
            try:
                l_ref = c0_sl[b,0] if getattr(c0_sl,'ndim',0)>1 else c0_sl[b]
                l_ds = f[l_ref]
                # build labels for this block's stimuli
                labels = []
                n_stims = max(getattr(l_ds,'shape',(0,))[0], getattr(l_ds,'shape',(0,))[1])
                for s in range(n_stims):
                    try:
                        s_ref = l_ds[s,0] if getattr(l_ds,'ndim',0)>1 else l_ds[s]
                        s_obj = f[s_ref]
                        s_text = _decode_h5_string(s_obj, f).lower()
                    except Exception:
                        s_text = ""
                    labels.append(s_text)
                block_labels = labels
                # check for keywords
                joined = " ".join(labels)
                if ('rough' in joined) or ('smooth' in joined):
                    block_idx = b
                    break
            except Exception:
                continue

        print(f"[{mouse} day {day}] Chosen block_idx = {block_idx}")
        print(f"[{mouse} day {day}] Block labels sample:", block_labels[:20])

        # 3) extract SpikeMatrix entries for that block for each cluster index
        spike_mat_ds = sm['SpikeMatrix']
        cluster_spike_data = {}
        max_idx = max(idx_to_cid.keys()) if idx_to_cid else -1
        for i in range(max_idx + 1):
            cid = idx_to_cid.get(i)
            if cid is None:
                continue
            try:
                row_ref = spike_mat_ds[i,0] if getattr(spike_mat_ds,'ndim',0)>1 else spike_mat_ds[i]
                row = f[row_ref]                # container for blocks for this cluster
                # dereference the chosen block for this row
                block_ref = row[block_idx,0] if getattr(row,'ndim',0)>1 else row[block_idx]
                block = f[block_ref]
                # iterate stimulus entries inside block -> each is a dataset (Time x Trials)
                mats = []
                n_stims = max(getattr(block,'shape',(0,))[0], getattr(block,'shape',(0,))[1])
                for s in range(n_stims):
                    try:
                        s_ref = block[s,0] if getattr(block,'ndim',0)>1 else block[s]
                        s_ds = f[s_ref]
                        mats.append(np.array(s_ds[:]))   # Time x Trials
                    except Exception:
                        mats.append(None)
                # heuristically map by label substrings (fall back to first two)
                mat_R = None; mat_S = None
                for j,m in enumerate(mats):
                    lab = block_labels[j] if j < len(block_labels) else ""
                    if 'rough' in lab:
                        mat_R = m
                    elif 'smooth' in lab:
                        mat_S = m
                if (mat_R is None and mat_S is None):
                    if len(mats) >= 2:
                        mat_R, mat_S = mats[0], mats[1]
                    elif len(mats) == 1:
                        mat_R = mat_S = mats[0]
                cluster_spike_data[cid] = {'Rough': mat_R, 'Smooth': mat_S, 'labels': block_labels}
            except Exception:
                # skip clusters that fail dereferencing
                continue

    #save per-mouse cluster_spike_data
    out_pkl = f"cluster_spike_data_{mouse}_day_{day}.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump(cluster_spike_data, f)

    print(f"Saved {out_pkl}")

    # final summary prints
    print(f"Extracted spike data for {len(cluster_spike_data)} clusters.")
    sample_items = list(cluster_spike_data.items())[:8]
    for cid, entry in sample_items:
        rshape = None if entry['Rough'] is None else tuple(np.array(entry['Rough']).shape)
        sshape = None if entry['Smooth'] is None else tuple(np.array(entry['Smooth']).shape)
        print(f"  CID {cid}: Rough shape={rshape}, Smooth shape={sshape}")

    # ---------- Minimal analysis using cluster_spike_data ----------
    import pandas as pd
    import numpy as np

    tsv_path = f"/mnt/multiverse/homes/izzy/data/{mouse}/day_{day}/results_awake_cortex/phy_output/cluster_info.tsv"
    if not os.path.exists(tsv_path):
        raise FileNotFoundError(f"cluster_info.tsv not found for mouse {mouse} day {day}: {tsv_path}")
    df_info = pd.read_csv(tsv_path, sep='\t')
    df_info = df_info[df_info['group'] == 'good']
    df_info['cluster_id'] = df_info['cluster_id'].astype(int)

    # params (tweak if needed)
    t_zeros = 30000
    fs = 30000
    resp_win = (1.0, 5.0)        # seconds
    resp_start = t_zeros + int(resp_win[0]*fs)
    resp_end   = t_zeros + int(resp_win[1]*fs)

    results = []
    excluded = []
    unresponsive = []
    failed_persistence = []

    # iterate clusters from this mouse-day
    for cid, entry in cluster_spike_data.items():
        # skip clusters not in phy 'good' list
        if cid not in df_info['cluster_id'].values:
            continue
        info_row = df_info[df_info['cluster_id'] == cid].iloc[0]

        matR = entry.get('Rough')
        matS = entry.get('Smooth')

        # basic existence checks
        if matR is None or getattr(matR, "size", 0) == 0:
            excluded.append(cid); continue

        # check persistence
        is_persistent, diags = compute_persistence_robust(
            [matR, matS],
            t_zeros=t_zeros,
            fs=fs,
            analysis_win=resp_win,
            span_thresh=0.75,
            stability_ratio_thresh=5.0,
            min_trials_for_stability=11,
            min_first_mean_for_exclusion=0.5,
        )

        if not is_persistent:
            failed_persistence.append({
                'cluster_id': cid,
                'robust_span': diags.get('robust_span', np.nan),
                'frac_active': diags.get('frac_active', np.nan),
                'mean_first': diags.get('mean_first', np.nan),
                'mean_last': diags.get('mean_last', np.nan),
                'stability_ratio': diags.get('stability_ratio', np.nan),
            })
            excluded.append(cid)
            continue    

        # use responsive metrics to check responsiveness
        resp_R, diag_R = compute_responsiveness_binned(
            matR,
            t_zeros=t_zeros,
            fs=fs,
            resp_win=resp_win,   # (1.0, 5.0)
            bin_ms=200,
            nboot=2000,
            alpha=0.05,
            min_trials=3,
            seed=42
        )
        resp_S, diag_S = compute_responsiveness_binned(
            matS,
            t_zeros=t_zeros,
            fs=fs,
            resp_win=resp_win,
            bin_ms=200,
            nboot=2000,
            alpha=0.05,
            min_trials=3,
            seed=142
        )

        # determine responsiveness (bootstrap-level)
        bootstrap_responsive_R = bool(resp_R)
        bootstrap_responsive_S = bool(resp_S)
        bootstrap_responsive_either = bool(bootstrap_responsive_R or bootstrap_responsive_S)

        is_responsive = bootstrap_responsive_either

        # default tsi outputs
        tsi = np.nan
        tsi_chosen_bin = None
        tsi_info = {'reason': 'not_computed'}

        # Only compute TSI when bootstrap says responsive (either condition)
        if bootstrap_responsive_either:
            tsi, tsi_chosen_bin, tsi_info = compute_tsi_between_diags(
                diag_R, diag_S,
                denom_min=1e-6,
                n_bootstrap=2000,
                ci_alpha=0.05,
                random_state=42,
                require_bootstrap_sig=True  # enforce that candidate bins have bootstrap sig in at least one cond
            )
        else:
            tsi_info = {'reason': 'not_bootstrap_responsive'}

        # default empty values
        tsi_by_bin_list = []
        bin_centers = []

        try:
            # if compute_tsi_between_diags was called, `tsi` may be None or an array-like
            if tsi is not None:
                arr = np.asarray(tsi)
                # only 1-D arrays anticipated; guard against scalars / empty
                if arr.ndim == 1 and arr.size > 0:
                    # convert NaN-like / None to null in JSON (we use None)
                    tsi_by_bin_list = [float(x) if (x is not None and np.isfinite(x)) else None for x in arr.tolist()]
                elif arr.ndim == 0:
                    # scalar -> single-element list
                    try:
                        tsi_by_bin_list = [float(arr.tolist())]
                    except Exception:
                        tsi_by_bin_list = []
        except Exception:
            tsi_by_bin_list = []

        # derive bin centers (seconds) from diag_R or diag_S if available
        try:
            ref_diag = None
            if isinstance(diag_R, dict) and 'all_bins' in diag_R and len(diag_R.get('all_bins', []))>0:
                ref_diag = diag_R
            elif isinstance(diag_S, dict) and 'all_bins' in diag_S and len(diag_S.get('all_bins', []))>0:
                ref_diag = diag_S

            if ref_diag is not None:
                for b in ref_diag.get('all_bins', []):
                    if isinstance(b, dict) and ('bin_center_s' in b and b.get('bin_center_s') is not None):
                        bin_centers.append(float(b.get('bin_center_s')))
                    elif isinstance(b, dict) and ('bin_start_s' in b and 'bin_end_s' in b):
                        bin_centers.append(0.5*(float(b.get('bin_start_s')) + float(b.get('bin_end_s'))))
                    else:
                        bin_centers.append(None)
            else:
                # fallback: integer-index centers matching tsi_by_bin_list length
                if len(tsi_by_bin_list) > 0:
                    bin_centers = [float(i) for i in range(len(tsi_by_bin_list))]
                else:
                    bin_centers = []
        except Exception:
            bin_centers = []

        # JSON encode (safe for CSV)
        tsi_by_bin_json = json.dumps(tsi_by_bin_list)
        bin_centers_json = json.dumps(bin_centers)

        # --- Safe extraction of scalar values from tsi (which may be an array) ---
        def safe_scalar_from_tsi(tsi_val, chosen_bin):
            """
            Return a float scalar extracted from tsi_val.
            - If tsi_val is scalar -> float(tsi_val)
            - If tsi_val is array-like and chosen_bin is not None -> float(tsi_val[chosen_bin])
            - Else if array-like -> mean of finite elements
            - Otherwise -> np.nan
            """
            try:
                if tsi_val is None:
                    return np.nan
                # numpy scalar or python scalar
                if np.isscalar(tsi_val):
                    return float(tsi_val)
                arr = np.asarray(tsi_val)
                if arr.size == 0:
                    return np.nan
                # use chosen bin when available
                if chosen_bin is not None:
                    try:
                        return float(arr[int(chosen_bin)])
                    except Exception:
                        pass
                # fallback: mean of finite elements
                finite = arr[np.isfinite(arr)]
                if finite.size > 0:
                    return float(finite.mean())
                return np.nan
            except Exception:
                return np.nan

        tsi_gated= safe_scalar_from_tsi(tsi, tsi_chosen_bin)  # same for now; adjust if gating differs

        # Prepare evoked_r / evoked_s for saving (use chosen bin if present)
        evoked_r = np.nan
        evoked_s = np.nan
        if tsi_chosen_bin is not None and isinstance(diag_R, dict) and isinstance(diag_S, dict):
            try:
                evoked_r = float(diag_R['all_bins'][int(tsi_chosen_bin)].get('mean_diff', np.nan))
            except Exception:
                evoked_r = np.nan
            try:
                evoked_s = float(diag_S['all_bins'][int(tsi_chosen_bin)].get('mean_diff', np.nan))
            except Exception:
                evoked_s = np.nan

        # Build the per-cluster output record (flattened for CSV)
        row_out = {
            'mouse': mouse,
            'cluster_id': int(cid),
            'depth': info_row.get('depth', np.nan),
            'cell_type': info_row.get('cell_type', 'Unknown'),
            'has_R': bool(matR is not None and getattr(matR, "size", 0) > 0),
            'has_S': bool(matS is not None and getattr(matS, "size", 0) > 0),
            'n_trials_R': int(diag_R.get('n_trials', 0)) if isinstance(diag_R, dict) else 0,
            'n_trials_S': int(diag_S.get('n_trials', 0)) if isinstance(diag_S, dict) else 0,
            'resp_R': bool(resp_R),
            'resp_S': bool(resp_S),
            'is_responsive': bool(is_responsive),
            'evoked_r': float(evoked_r) if not (isinstance(evoked_r, float) and np.isnan(evoked_r)) else np.nan,
            'evoked_s': float(evoked_s) if not (isinstance(evoked_s, float) and np.isnan(evoked_s)) else np.nan,
            'tsi_by_bin': tsi_by_bin_list,
            'bin_centers': bin_centers,
            'tsi_gated': float(tsi_gated) if not (isinstance(tsi_gated, float) and np.isnan(tsi_gated)) else np.nan,
            'sem_r': float(diag_R.get('sem_baseline', np.nan)) if isinstance(diag_R, dict) else np.nan,
            'sem_s': float(diag_S.get('sem_baseline', np.nan)) if isinstance(diag_S, dict) else np.nan,
            'pval_r': float(diag_R.get('p_val', np.nan)) if isinstance(diag_R, dict) else np.nan,
            'pval_s': float(diag_S.get('p_val', np.nan)) if isinstance(diag_S, dict) else np.nan,
            'ci_low_r': float(diag_R.get('ci_low', np.nan)) if isinstance(diag_R, dict) else np.nan,
            'ci_high_r': float(diag_R.get('ci_high', np.nan)) if isinstance(diag_R, dict) else np.nan,
            'ci_low_s': float(diag_S.get('ci_low', np.nan)) if isinstance(diag_S, dict) else np.nan,
            'ci_high_s': float(diag_S.get('ci_high', np.nan)) if isinstance(diag_S, dict) else np.nan,
            'mag_ok_r': bool(diag_R.get('mag_ok', False)) if isinstance(diag_R, dict) else False,
            'mag_ok_s': bool(diag_S.get('mag_ok', False)) if isinstance(diag_S, dict) else False,
            'baseline_mean_r': float(diag_R.get('baseline_mean_rate', np.nan)) if isinstance(diag_R, dict) else np.nan,
            'baseline_mean_s': float(diag_S.get('baseline_mean_rate', np.nan)) if isinstance(diag_S, dict) else np.nan,
            'status': 'ok',
            'reason': None,
            'diag_R_repr': json.dumps(diag_R, cls=NumpyEncoder) if isinstance(diag_R, dict) else '',    
            'diag_S_repr': json.dumps(diag_S, cls=NumpyEncoder) if isinstance(diag_S, dict) else '',
            'tsi_by_bin_repr': tsi_by_bin_json,
            'bin_centers_repr': bin_centers_json,
        }

        # compute a compact reason label (same logic as your classify_diag helper)
        if row_out['is_responsive']:
            row_out['reason'] = 'kept_responsive'
        else:
            # if either stat sig but mag failed
            if (row_out['pval_r'] is not None and not np.isnan(row_out['pval_r']) and row_out['pval_r'] < 0.05 and not row_out['mag_ok_r']):
                row_out['reason'] = 'stat_sig_r_but_mag_small'
            elif (row_out['pval_s'] is not None and not np.isnan(row_out['pval_s']) and row_out['pval_s'] < 0.05 and not row_out['mag_ok_s']):
                row_out['reason'] = 'stat_sig_s_but_mag_small'
            elif (not row_out['mag_ok_r'] and not row_out['mag_ok_s'] and ( (row_out['pval_r'] is None or np.isnan(row_out['pval_r']) or row_out['pval_r']>=0.05) and (row_out['pval_s'] is None or np.isnan(row_out['pval_s']) or row_out['pval_s']>=0.05) )):
                row_out['reason'] = 'not_stat_sig'
            else:
                row_out['reason'] = 'other'

        # Append to in-memory list and append-row to CSV immediately
        results_all.append(row_out)
        with open(OUT_ALL_CSV, 'a', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=all_fieldnames)
            writer.writerow({k: row_out.get(k, '') for k in all_fieldnames})

        # periodic pickle flush (so partial results are saved in case of crash)
        if len(results_all) % PICKLE_FLUSH_EVERY == 0:
            with open(OUT_ALL_PKL, 'wb') as pf:
                pickle.dump({'rows': results_all}, pf)

# final flush of incremental pickle (complete results_all)
with open(OUT_ALL_PKL, 'wb') as pf:
    pickle.dump({'rows': results_all}, pf)
print(f"WROTE incremental per-cluster CSV: {OUT_ALL_CSV}")
print(f"WROTE incremental per-cluster PICKLE: {OUT_ALL_PKL}")

import numpy as np
from typing import Dict, Any, Optional, Tuple

def compute_tsi_between_diags(
    diag_R: Dict[str, Any],
    diag_S: Dict[str, Any],
    *,
    denom_min: float = 1e-8,
    n_bootstrap: int = 2000,
    ci_alpha: float = 0.05,
    random_state: Optional[int] = None,
    require_bootstrap_sig: bool = False,
) -> Tuple[np.ndarray, Optional[int], Dict[str, Any]]:
    """
    Compute TSI across bins between two diagnostics (Rough vs Smooth).

    Key behaviour changes / assumptions:
    - Looks for per-bin trial arrays under keys:
         'resp_rate_trial', 'resp_count_trial', 'trials', 'means_per_trial'
      and will also search diag['responsive_bins'] if all_bins lacks them.
    - Uses baseline-corrected responses by default:
         r_corr = resp_rate - baseline_R
         s_corr = resp_rate - baseline_S
      and TSI = (r_corr - s_corr) / (r_corr + s_corr + denom_min)
    - If trial-level arrays are available and consistent across bins, does trial-bootstrap.
    - Otherwise falls back to parametric sampling using per-bin means and sems.
    """
    rng = np.random.default_rng(random_state)

    bins_R = list(diag_R.get('all_bins', []))
    bins_S = list(diag_S.get('all_bins', []))
    if len(bins_R) == 0 or len(bins_S) == 0:
        raise ValueError("diag_R['all_bins'] and diag_S['all_bins'] must be non-empty and same length.")
    if len(bins_R) != len(bins_S):
        n_bins = min(len(bins_R), len(bins_S))
        bins_R = bins_R[:n_bins]
        bins_S = bins_S[:n_bins]
    else:
        n_bins = len(bins_R)
    
    # ----helper: build mapp from bin_center_s -> responsive bin dict (if present)---
    def build_resp_map(diag):
        resp_map = {}
        for b in diag.get('responsive_bins', []):
            if b is None:
                continue
            c = b.get('bin_center_s')
            if c is None:
                continue
            # prefer resp_rate_trial if present
            resp_map[float(c)] = b
        return resp_map

    resp_map_R = build_resp_map(diag_R)
    resp_map_S = build_resp_map(diag_S)
   
    #----helper: find per-bin trial array list for each bin----
    def get_trial_array_from_bins(bin_dict, resp_map):
        # Try known keys on the bin itself first
        if bin_dict is None:
            return None
        for k in ('resp_rate_trial', 'resp_count_trial', 'trials', 'means_per_trial'):
            if k in bin_dict and bin_dict.get(k) is not None:
                try:
                    arr = np.asarray(bin_dict[k], dtype=float)
                    if arr.ndim == 1 and arr.size > 0:
                        return arr
                except Exception:
                    pass
        # If not found on the bin, try locating a responsive bin with the same center
        c = bin_dict.get('bin_center_s')
        if c is not None and float(c) in resp_map:
            rb = resp_map[float(c)]
            for k in ('resp_rate_trial', 'resp_count_trial', 'trials', 'means_per_trial'):
                if k in rb and rb.get(k) is not None:   
                    try:
                        arr = np.asarray(rb[k], dtype=float)
                        if arr.ndim == 1 and arr.size > 0:
                            return arr
                    except Exception:
                        pass
        return None

    # build list of trial-arrays aligned to all_bins order (same order as bins_R, bins_S)
    trials_R_list = [get_trial_array_from_bins(b, resp_map_R) for b in bins_R]
    trials_S_list = [get_trial_array_from_bins(b, resp_map_S) for b in bins_S]

    # check whether trial-bootstrap is possible: all bins have arrays and trials counts match
    can_do_trial_bootstrap = False
    n_trials = None
    if all([isinstance(x, np.ndarray) for x in trials_r_list] and all([isinstance(x, np.ndarray) for x in trials_S_list])):
        #ensure all lengths consistent across bins and between R/S
        lens_R = [t.size for t in trials_R_list]
        lens_S = [t.size for t in trials_S_list]
        if len(set(lens_R)) == 1 and len(set(lens_S)) == 1 and (lens_R[0] == lens_S[0]):
            can_do_trial_bootstrap = True
            n_trials = lens_R[0]

    # Baselines (absolute mean rates)
    baseline_R = float(diag_R.get('baseline_mean_rate', 0.0))
    baseline_S = float(diag_S.get('baseline_mean_rate', 0.0))

    # Helper to extract an absolute means (if available), sems, and bootstrap_means from per-bin dicts
    def extract_means_abs(bins, baseline):
        means = []
        for b in bins:
            # prefer an explicit 'mean' key if available
            if b.get('mean') is not None:
                means.append(float(b.get('mean')))
                continue
            # fallback: 'mean_diff' which is resp - baseline
            if b.get('mean_diff') is not None:
                means.append(float(b.get('mean_diff')) + float(baseline))
                continue
            # fallback: 'bootstrap_mean' try to interpret
            if b.get('bootstrap_mean') is not None:
                bm = float(b.get('bootstrap_mean'))
                # heuristic: if bm is small relative to baseline, treat as mean_diff
                if abs(bm) < max(1e-12, abs(baseline) * 0.1):
                    means.append(bm + float(baseline))
                else:
                    means.append(bm)
                continue
            means.append(np.nan)
        return np.array(means, dtype=float)

    # extract sems (use sem_baseline or sem, but allow other sem-like keys if needed)
    def extract_sems(bins):
        sems = []
        for b in bins:
            # prefer sem_response or sem_diff or sem_baseline
            s = None
            for k in ('sem_response', 'sem_diff', 'sem_baseline'):
                if b.get(k) is not None:
                    s = b.get(k)
                    break
            try:
                sems.append(float(s) if s is not None else np.nan)
            except Exception:
                sems.append(np.nan)
        return np.array(sems, dtype=float)

    means_R = extract_means_abs(bins_R, baseline_R)
    means_S = extract_means_abs(bins_S, baseline_S)
    sem_R = extract_sems(bins_R)
    sem_S = extract_sems(bins_S)

    # replace NaN sems with tiny positive value to avoid rng.normal scale=NaN
    sem_R = np.nan_to_num(sem_R, nan=1e-12)
    sem_S = np.nan_to_num(sem_S, nan=1e-12)

    tsi_boot = np.empty((n_bootstrap, n_bins), dtype=float)

    if can_do_trial_bootstrap:
        trials_R = np.vstack([t for t in trials_R_list])  # n_bins x n_trials
        trials_S = np.vstack([t for t in trials_S_list])  # n_bins x n_trials
        obs_mean_R = trials_R.mean(axis=1)
        obs_mean_S = trials_S.mean(axis=1)
        for i in range(n_bootstrap):
            idx = rng.integers(0, n_trials, size=n_trials)
            samp_R = trials_R[:, idx].mean(axis=1)
            samp_S = trials_S[:, idx].mean(axis=1)
            numer = (samp_R - baseline_R) - (samp_S - baseline_S)
            denom = (samp_R + baseline_R) + (samp_S + baseline_S) + denom_min
            tsi_boot[i, :] = numer / denom
        tsi_mean = ((obs_mean_R - baseline_R) - (obs_mean_S - baseline_S)) / ((obs_mean_R + baseline_R) + (obs_mean_S + baseline_S) + denom_min)
        method = 'trial-bootstrap'
    else:
        # parametric fallback: require at least some finite means to proceed
        if np.all(np.isnan(means_R)) or np.all(np.isnan(means_S)):
            # clear diagnostic error identifying which bins lack means
            missing_R = [i for i, m in enumerate(means_R) if np.isnan(m)]
            missing_S = [i for i, m in enumerate(means_S) if np.isnan(m)]
            raise ValueError(
                "Parametric fallback cannot proceed: many bins lack reconstructed 'mean'. "
                f"Missing diag_R mean indices: {missing_R}; diag_S mean indices: {missing_S}. "
                "Provide per-bin 'trials', 'means_per_trial', 'mean', or 'mean_diff' in diag_*['all_bins']."
            )
        # safe sampling; sem arrays are finite (tiny eps used)
        for i in range(n_bootstrap):
            samp_R = rng.normal(loc=np.nan_to_num(means_R, nan=0.0), scale=np.maximum(sem_R, 1e-12))
            samp_S = rng.normal(loc=np.nan_to_num(means_S, nan=0.0), scale=np.maximum(sem_S, 1e-12))
            numer = (samp_R - baseline_R) - (samp_S - baseline_S)
            denom = (samp_R + baseline_R) + (samp_S + baseline_S) + denom_min
            tsi_boot[i, :] = numer / denom
        tsi_mean = ((np.nan_to_num(means_R, nan=0.0) - baseline_R) - (np.nan_to_num(means_S, nan=0.0) - baseline_S)) / ((np.nan_to_num(means_R, nan=0.0) + baseline_R) + (np.nan_to_num(means_S, nan=0.0) + baseline_S) + denom_min)
        method = 'parametric-sem-fallback'

    # summary stats with NaN-safe handling
    lower_q = 100.0 * (ci_alpha / 2.0)
    upper_q = 100.0 * (1.0 - ci_alpha / 2.0)
    # handle possible NaNs in tsi_boot by using nanpercentile if available
    try:
        tsi_ci_low = np.nanpercentile(tsi_boot, lower_q, axis=0)
        tsi_ci_high = np.nanpercentile(tsi_boot, upper_q, axis=0)
    except AttributeError:
        # fallback if numpy version lacks nanpercentile
        tsi_ci_low = np.percentile(np.where(np.isfinite(tsi_boot), tsi_boot, np.nan), lower_q, axis=0)
        tsi_ci_high = np.percentile(np.where(np.isfinite(tsi_boot), tsi_boot, np.nan), upper_q, axis=0)

    with np.errstate(invalid='ignore'):
        pvals = np.mean(np.abs(tsi_boot) >= np.abs(tsi_mean[np.newaxis, :]), axis=0)
    tsi_sig = (tsi_ci_low > 0) | (tsi_ci_high < 0)
    if require_bootstrap_sig:
        tsi_sig = tsi_sig & (pvals < ci_alpha)

    # safe chosen_bin selection
    if not np.any(np.isfinite(tsi_mean)):
        chosen_bin = None
        reason = 'all_nan_tsi_mean'
    else:
        chosen_bin = int(np.nanargmax(np.abs(tsi_mean)))
        reason = 'ok'

    tsi_info = {
        'tsi_bootstrap': tsi_boot,
        'tsi_ci_low': tsi_ci_low,
        'tsi_ci_high': tsi_ci_high,
        'pvals': pvals,
        'tsi_sig': tsi_sig,
        'n_bootstrap': n_bootstrap,
        'denom_min': denom_min,
        'method': method,
        'baseline_R': baseline_R,
        'baseline_S': baseline_S,
        'ci_alpha': ci_alpha,
        'reason': reason
    }
    return tsi_mean, chosen_bin, tsi_info

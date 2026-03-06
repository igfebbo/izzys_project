import numpy as np
from math import ceil

def compute_responsiveness_binned(
    mat,                    # Input: 2D array of spike counts (n_time, n_trials)
    baseline_rate,          # Input: 1D array of baseline firing rates (Hz) for each trial (n_trials,)
    t_zeros,                # Time zero in samples
    fs,                     # Sampling rate in Hz
    resp_win,               # Response window in seconds
    bin_ms=100,             # Bin size in milliseconds (default: 100 ms)
    nboot=2000,             # Number of bootstrap iterations (default: 2000)
    alpha=0.05,             # Significance level for bootstrap CI (default: 0.05)
    min_trials=5,           # Minimum number of trials to consider
    min_active_trials=5,    # Minimum number of trials with spikes in the response bin
    abs_floor=1,            # Minimum Hz difference between response and baseline to be considered responsive
    seed=42,                # Random seed for reproducibility
    sign_floor=1,           # Per-trial Hz change required for "sign support"
    min_positive_abs=10,    # Absolute minimum supporting trials
    min_positive_frac=0.1,  # 10% of n_trials
):

    """
    Determines if a unit is responsive by comparing 200ms response bins
    to a pre-calculated 1-second baseline rate using a paired bootstrap.
    """

    rng = np.random.default_rng(seed)
    diag = {
        'sig_bin_indices': [],
        'all_bins': [],
    }
    # basic checks
    if mat is None:
        return False, diag
    mat = np.asarray(mat)
    if mat.ndim != 2:
        return False, diag
    n_time, n_trials = mat.shape

    # call baseline and ensure length= n_trials
    baseline_rate = np.asarray(baseline_rate)
    if baseline_rate.size != n_trials:
        # Safety check: ensure baseline matches the trial count of the matrix
        return False, diag

    # response bins
    resp_start = int(t_zeros + resp_win[0] * fs)
    resp_end = int(t_zeros + resp_win[1] * fs)
    bin_samps = int(round(bin_ms / 1000.0 * fs))
    bin_dur_s = bin_samps / float(fs)

    if resp_end <= resp_start or (resp_end - resp_start) < bin_samps:
        return False, diag

    # iterate through the response windows
    bin_idx = 0
    for s in range(resp_start, resp_end - bin_samps + 1, bin_samps):
        e = s + bin_samps
        s2 = max(0, min(n_time, int(s)))
        e2 = max(0, min(n_time, int(e)))
        if e2 <= s2:
            bin_idx += 1 # increment bin index so bin numbering stays correct
            continue

        # compute spike counts and response rate for this bin
        resp_counts = mat[s2:e2, :].sum(axis=0)
        bin_dur_s = (e2 - s2) / float(fs) if (e2-s2) > 0 else (bin_samps / float(fs))
        resp_rate = resp_counts / (bin_dur_s if bin_dur_s > 0 else 1.0)

        # compute difference between response and baseline rate
        diffs = resp_rate - baseline_rate
        mean_diff = float(np.mean(diffs))

        # paired bootstrap of mean(diffs)
        boot = np.empty(nboot, dtype=float)
        for i in range(nboot):
            idx = rng.choice(n_trials, size=n_trials, replace=True)
            boot[i] = diffs[idx].mean()
       
        ci_low, ci_high = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        bootstrap_mean = float(np.mean(boot))

        # compute participation metrics
        trials_with_spikes = int((resp_counts > 0).sum())
        frac_active = trials_with_spikes / float(n_trials) if n_trials > 0 else 0.0
        n_pos = int((diffs > 0).sum())
        n_neg = int((diffs < 0).sum())

        # --- use signature values (sign_floor, min_positive_abs, min_positive_frac) ---
        # compute per-trial indicators for meaningful, same-signed diffs
        if mean_diff >= 0:
            meaningful_pos = (diffs > sign_floor)
            meaningful_count_raw = int(meaningful_pos.sum())
            # require supporting trials to have at least one spike in the response bin
            supporting_and_spike = int(((resp_counts > 0) & meaningful_pos).sum())
        else:
            meaningful_neg = (diffs < -sign_floor)
            meaningful_count_raw = int(meaningful_neg.sum())
            supporting_and_spike = int(((resp_counts > 0) & meaningful_neg).sum())

        # adaptive threshold: at least X trials AND at least Y% of trials
        min_positive_req = max(int(min_positive_abs), int(ceil(min_positive_frac * n_trials)))

        # sign support ok only if both the absolute and fraction conditions are met
        sign_support_ok = (supporting_and_spike >= min_positive_req)

        # existing guards
        bootstrap_sig = not (ci_low <= 0.0 <= ci_high)
        participation_ok = (trials_with_spikes >= min_active_trials)
        mag_ok = True if (abs_floor is None) else (abs(mean_diff) >= abs_floor)

        # final decision: require bootstrap + magnitude + participation + sign support
        sig = bool(bootstrap_sig and participation_ok and mag_ok and sign_support_ok)

        if sig:
            diag['sig_bin_indices'].append(bin_idx)
        
        diag['all_bins'].append({
            'bin_idx': bin_idx,
            'sig': sig,
            'mean_diff': mean_diff,
            'ci': (float(ci_low), float(ci_high))
        })
        
        bin_idx += 1

    # --- CONSECUTIVE BIN FILTER ---
    raw_indices = diag['sig_bin_indices']
    final_sig_indices = []
    
    # Check if any two indices in the list are consecutive (e.g., 4 and 5)
    for i in range(len(raw_indices)):
        current = raw_indices[i]
        has_prev = (current - 1) in raw_indices
        has_next = (current + 1) in raw_indices
        
        if has_prev or has_next:
            final_sig_indices.append(current)

    # Update diagnostic with the filtered list
    diag['sig_bin_indices'] = final_sig_indices
    
    # consec bin logic ends here if need to delete

    # Final decision: ONLY True if at least two bins were significant AND consecutive
    is_responsive = len(final_sig_indices) > 0
    
    return is_responsive, diag
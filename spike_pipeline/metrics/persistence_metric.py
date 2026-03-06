import numpy as np

def compute_persistence_robust(
    mats,
    t_zeros=30000,
    fs=30000,
    analysis_win=(1.0, 5.0),
    span_thresh=0.75,
    stability_ratio_thresh=5.0,
    min_trials_for_stability=11,
    min_first_mean_for_exclusion=0.5,
):
    """
    Robust persistence metric tuned for spike-matrix data.

    mats: list of spike matrices (Time x Trials), e.g. [mat_R, mat_S]

    Returns:
        is_persistent (bool),
        diagnostics (dict)
    """
    diagnostics = dict(
        robust_span=np.nan,
        frac_active=0.0,
        total_spikes=0,
        max_trials=0,
        mean_first=np.nan,
        mean_last=np.nan,
        stability_ratio=np.nan,
        n_active_trials=0,
    )

    mats = [np.asarray(m) if m is not None else None for m in mats]

    all_active_indices = []
    max_trials = 0
    total_spikes = 0

    for mat in mats:
        if mat is None or mat.ndim < 2:
            continue
        ntr = mat.shape[1]
        max_trials = max(max_trials, ntr)
        counts = np.sum(mat, axis=0)
        active_idx = np.where(counts > 0)[0]
        all_active_indices.extend(active_idx.tolist())
        total_spikes += int(np.sum(mat))

    diagnostics["total_spikes"] = total_spikes
    diagnostics["max_trials"] = max_trials

    if max_trials == 0 or len(all_active_indices) == 0:
        diagnostics["robust_span"] = 0.0
        diagnostics["frac_active"] = 0.0
        return False, diagnostics

    all_active_indices = np.array(all_active_indices)

    p5 = np.percentile(all_active_indices, 5)
    p95 = np.percentile(all_active_indices, 95)
    robust_span = (p95 - p5) / float(max_trials)
    diagnostics["robust_span"] = float(robust_span)

    active_counts_per_trial = np.zeros(max_trials, dtype=int)
    for mat in mats:
        if mat is None:
            continue
        counts = np.sum(mat, axis=0)
        active_counts_per_trial[: len(counts)] += (counts > 0).astype(int)

    n_active_trials = int(np.sum(active_counts_per_trial > 0))
    diagnostics["n_active_trials"] = n_active_trials
    diagnostics["frac_active"] = n_active_trials / float(max_trials)

    # compute late_frac early for soft-rescue logic (last third of trials)
    last_third_start = int(2 * max_trials / 3)
    late_active = 0
    late_total = 0
    for mat in mats:
        if mat is None or mat.shape[1] <= last_third_start:
            continue
        counts_late = np.sum(mat[:, last_third_start:], axis=0)
        late_active += int(np.sum(counts_late > 0))
        late_total += int(counts_late.size)
    late_frac = late_active / late_total if late_total > 0 else 0.0
    diagnostics['late_frac'] = float(late_frac)
    
    # soft span rule: allow slightly sub-threshold span (do NOT gate on frac_active)
    SPAN_MARGIN = 0.05  # keep small by default
    span_ok = robust_span >= span_thresh
    # only soft-rescue if unit has some late-session presence
    span_soft_ok = (robust_span >= (span_thresh - SPAN_MARGIN)) and (diagnostics.get('late_frac', 0.0) >= 0.20)
    is_persistent = span_ok or span_soft_ok

    if is_persistent:
        start_idx = int(t_zeros + analysis_win[0] * fs)
        end_idx = int(t_zeros + analysis_win[1] * fs)

        all_trial_counts = []
        for mat in mats:
            if mat is None:
                continue
            s = max(0, start_idx)
            e = min(mat.shape[0], end_idx)
            c = np.sum(mat[s:e, :], axis=0) if e > s else np.sum(mat, axis=0)
            all_trial_counts.extend(c.tolist())

        all_trial_counts = np.array(all_trial_counts)

        # --- Robust stability check (replace previous simple ratio test) ---
        if len(all_trial_counts) >= min_trials_for_stability:
            n_third = len(all_trial_counts) // 3
            first_counts = np.asarray(all_trial_counts[:n_third], dtype=float)
            last_counts  = np.asarray(all_trial_counts[-n_third:], dtype=float)

            # convert to rates (Hz) by dividing by response window duration (seconds)
            resp_dur_s = float(analysis_win[1] - analysis_win[0])  # e.g. 4.0 s
            first_rates = first_counts / (resp_dur_s if resp_dur_s>0 else 1.0)
            last_rates  = last_counts  / (resp_dur_s if resp_dur_s>0 else 1.0)

            # robust central tendency: median + mean (store both)
            mean_first = float(np.mean(first_rates))
            mean_last  = float(np.mean(last_rates))
            med_first  = float(np.median(first_rates))
            med_last   = float(np.median(last_rates))

            # ratio (mean-based) and absolute drop (Hz)
            eps = 1e-9
            ratio = mean_first / (mean_last + eps)
            abs_drop_hz = mean_first - mean_last

            diagnostics["mean_first"] = mean_first
            diagnostics["mean_last"] = mean_last
            diagnostics["median_first"] = med_first
            diagnostics["median_last"] = med_last
            diagnostics["stability_ratio"] = ratio
            diagnostics["abs_drop_hz"] = abs_drop_hz

            # Combined decision rule: require both a large ratio AND a meaningful absolute drop
            # Also require that the early mean is reasonably large so small numbers don't trigger exclusion.
            # Defaults recommended below (tweak to taste)
            MIN_FIRST_MEAN_FOR_EXCL = max(min_first_mean_for_exclusion, 1.0)  # require at least ~1Hz baseline by default
            MIN_ABS_DROP_HZ = 1.0  # require at least 1 Hz drop (avoid tiny artifactual ratios)
            MIN_RATIO = stability_ratio_thresh  # use same param, but can be raised

            if (mean_first >= MIN_FIRST_MEAN_FOR_EXCL) and (ratio > MIN_RATIO) and (abs_drop_hz >= MIN_ABS_DROP_HZ):
                is_persistent = False

        # --- late-session presence check (NEW) ---
        # Only apply if it hasn't already failed
        if is_persistent:
            last_third_start = int(2 * max_trials / 3)

            late_active = 0
            late_total = 0

            for mat in mats:
                if mat is None or mat.shape[1] <= last_third_start:
                    continue
                counts_late = np.sum(mat[:, last_third_start:], axis=0)
                late_active += np.sum(counts_late > 0)
                late_total += counts_late.size

            late_frac = late_active / late_total if late_total > 0 else 0.0
            diagnostics["late_frac"] = float(late_frac)

            if late_frac < 0.25:
                is_persistent = False

    return bool(is_persistent), diagnostics

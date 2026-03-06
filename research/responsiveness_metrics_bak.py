# responsiveness_metrics.py
import numpy as np

def compute_responsiveness_binned(
    mat,
    t_zeros=30000,
    fs=30000,
    resp_win=(1.0, 5.0),
    bin_ms=100,
    nboot=2000,
    alpha=0.05,
    min_trials=3,
    seed=42
):
    """
    Bin-wise responsiveness test (non-overlapping bins).
    - Baseline: full 1.0 s before t_zeros (samples [t_zeros - fs, t_zeros))
    - Response: non-overlapping bins of bin_ms inside resp_win (seconds after t_zeros)
    - Paired bootstrap over per-trial diffs: (resp_rate - baseline_rate)
    Returns: (is_responsive: bool, diag: dict)
    diag contains:
      - n_trials, baseline_mean_rate
      - all_bins: list of dicts (bin_start_s, bin_end_s, bin_center_s, mean_diff, ci_low, ci_high, sig, n_trials)
      - responsive_bin: first significant bin dict or None
    """
    rng = np.random.default_rng(seed)

    diag = {
        'n_trials': 0,
        'baseline_mean_rate': np.nan,
        'all_bins': [],
        'responsive_bin': None
    }

    if mat is None:
        return False, diag
    mat = np.asarray(mat)
    if mat.ndim != 2:
        return False, diag

    n_trials = mat.shape[1]
    diag['n_trials'] = int(n_trials)
    if n_trials < min_trials:
        return False, diag

    # baseline: full 1s before t_zeros
    base_start = max(0, int(t_zeros - fs))
    base_end = min(int(t_zeros), mat.shape[0])
    if base_end <= base_start:
        return False, diag

    base_counts = mat[base_start:base_end, :].sum(axis=0)  # per-trial counts over baseline window
    base_dur_s = (base_end - base_start) / float(fs)
    baseline_rate = base_counts / (base_dur_s if base_dur_s > 0 else 1.0)
    diag['baseline_mean_rate'] = float(np.mean(baseline_rate))

    # response bins (non-overlapping)
    resp_start = int(t_zeros + resp_win[0] * fs)
    resp_end   = int(t_zeros + resp_win[1] * fs)
    bin_samps = max(1, int(round(bin_ms / 1000.0 * fs)))
    if resp_end <= resp_start or (resp_end - resp_start) < bin_samps:
        return False, diag

    # iterate bins
    for s in range(resp_start, resp_end - bin_samps + 1, bin_samps):
        e = s + bin_samps
        s2 = max(0, min(mat.shape[0], int(s)))
        e2 = max(0, min(mat.shape[0], int(e)))
        if e2 <= s2:
            continue

        resp_counts = mat[s2:e2, :].sum(axis=0)
        resp_rate = resp_counts / (bin_samps / float(fs))

        diffs = resp_rate - baseline_rate  # per-trial paired diffs (Hz)

        # paired bootstrap on mean(diffs)
        boot = np.empty(nboot, dtype=float)
        for i in range(nboot):
            idx = rng.integers(0, n_trials, n_trials)
            boot[i] = diffs[idx].mean()

        ci_low, ci_high = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        mean_diff = float(np.mean(diffs))
        sig = (ci_low > 0) or (ci_high < 0)

        bin_diag = {
            'bin_start_s': (s2 - t_zeros) / float(fs),
            'bin_end_s': (e2 - t_zeros) / float(fs),
            'bin_center_s': ((s2 + e2) / 2.0 - t_zeros) / float(fs),
            'mean_diff': mean_diff,
            'ci_low': float(ci_low),
            'ci_high': float(ci_high),
            'sig': bool(sig),
            'n_trials': int(n_trials)
        }
        diag['all_bins'].append(bin_diag)

        if sig and diag['responsive_bin'] is None:
            diag['responsive_bin'] = bin_diag
            # NO consecutive-bins requirement: stop and report first significant bin
            return True, diag

    # none found
    return False, diag

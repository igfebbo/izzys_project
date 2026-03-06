import numpy as np
import sys
import os

# Add project root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from spike_pipeline.metrics import compute_responsiveness_binned

def run_simulation(n_neurons=100, n_trials=50, rate_hz=10, alpha=0.05):
    """
    Simulates neurons with CONSTANT firing rate (no signal).
    Tests how many bins show up as 'Responsive' (False Positives).
    """
    fs = 30000
    t_zeros = 30000 # 1 sec in
    # Window: -1.0 to 1.0s (10 bins of 200ms)
    analysis_win = (-1.0, 1.0) 
    bin_ms = 200
    
    false_positives = 0
    total_bins = 0
    
    print(f"Simulating {n_neurons} Null Neurons (Poisson, {rate_hz}Hz)...")
    
    for i in range(n_neurons):
        # Generate Poisson Spikes
        # Duration: 3s (enough for -1 to +1 plus buffers)
        duration_s = 3.0
        n_samples = int(duration_s * fs)
        
        # 1. Generate matrix (Samples x Trials)
        # Probability of spike per sample = rate / fs
        p_spike = rate_hz / fs
        mat = (np.random.rand(n_samples, n_trials) < p_spike).astype(int)
        
        # 2. Compute Baseline Rate (from -1.0 to 0.0 relative to t_zeros)
        # t_zeros is at 1.0s (30000 samples)
        # Baseline is 0.0 to 1.0s found in matrix
        base_start = int(t_zeros - fs)
        base_end = int(t_zeros)
        
        base_rate = mat[base_start:base_end, :].sum(axis=0) / 1.0 # (n_trials,)
        
        # 3. Run Test
        is_resp, diag = compute_responsiveness_binned(
            mat, 
            baseline_rate=base_rate, 
            t_zeros=t_zeros, 
            resp_win=analysis_win,
            alpha=alpha,
            nboot=1000 # Faster for sim
        )
        
        # Count significant bins
        n_sig = len(diag['sig_bin_indices'])
        n_total_bins_tested = len(diag['all_bins'])
        
        false_positives += n_sig
        total_bins += n_total_bins_tested
        
    fpr = false_positives / total_bins
    print(f"Results for alpha={alpha}:")
    print(f"  Total Bins Tested: {total_bins}")
    print(f"  False Positive Bins: {false_positives}")
    print(f"  Measured FPR: {fpr:.4f} (Expected: ~{alpha})")

if __name__ == "__main__":
    run_simulation()

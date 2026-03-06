# paste into python REPL or save as inspect114.py and run `python inspect114.py`
import pickle, numpy as np, pandas as pd
from pprint import pprint
from spike_pipeline.metrics import compute_responsiveness_binned

CID = 182
T0 = 30000
FS = 30000
RESP_WIN = (1.0, 5.0)   # use same params as pipeline

# 1) load the saved per-cluster CSV and pickle
print("Loading CSV row (if present)...")
df = pd.read_csv("all_clusters_running_if46_day2.csv")
row = df[df['cluster_id']==CID]
if row.empty:
    print(f"CSV: no row for CID {CID}")
else:
    print("CSV row (compact):")
    print(row[['cluster_id','is_responsive','resp_R','resp_S','evoked_r','evoked_s','reason']].to_string(index=False))

print("\nLoading cluster_spike_data_if46.pkl to inspect raw matrices...")
with open("cluster_spike_data_if46.pkl","rb") as fh:
    cluster_spike_data = pickle.load(fh)

if CID not in cluster_spike_data:
    print(f"cluster_spike_data: CID {CID} not present in pickle.")
else:
    entry = cluster_spike_data[CID]
    mats = {'Rough': entry.get('Rough'), 'Smooth': entry.get('Smooth')}
    for name, mat in mats.items():
        print(f"\n{name}:")
        if mat is None:
            print("  -> matrix is None")
            continue
        mat = np.asarray(mat)
        print("  shape:", mat.shape, "dtype:", mat.dtype)
        # trials; if 2D expected Time x Trials
        if mat.ndim < 2:
            print("  -> NOT 2D (expected Time x Trials).")
            continue
        n_trials = mat.shape[1]
        n_time = mat.shape[0]
        print("  n_time:", n_time, "n_trials:", n_trials)
        print("  total spikes:", int(mat.sum()))
        # per-trial spike counts summary
        per_trial = mat.sum(axis=0)
        print("  per-trial counts: min, median, mean, max =", 
              int(per_trial.min()), int(np.median(per_trial)), float(per_trial.mean()), int(per_trial.max()))
        # baseline and response indices (pipeline uses T0 and RESP_WIN)
        idx_base_start = 0
        idx_base_end = int(T0)
        idx_resp_start = int(T0 + RESP_WIN[0] * FS)
        idx_resp_end = int(T0 + RESP_WIN[1] * FS)
        # clamp
        idx_base_end = min(idx_base_end, n_time)
        idx_resp_start = min(max(0, idx_resp_start), n_time)
        idx_resp_end = min(n_time, idx_resp_end)
        print(f"  baseline idxs: {idx_base_start} .. {idx_base_end} (dur_s={(idx_base_end-idx_base_start)/FS:.3f}s)")
        print(f"  resp idxs: {idx_resp_start} .. {idx_resp_end} (dur_s={(idx_resp_end-idx_resp_start)/FS:.3f}s)")
        # compute baseline/resp counts if possible
        if idx_base_end > idx_base_start:
            base_counts = mat[idx_base_start:idx_base_end, :].sum(axis=0)
            base_rate_mean = float(base_counts.mean() / ((idx_base_end-idx_base_start)/FS))
        else:
            base_counts = np.zeros(n_trials)
            base_rate_mean = float(np.nan)
        if idx_resp_end > idx_resp_start:
            resp_counts = mat[idx_resp_start:idx_resp_end, :].sum(axis=0)
            resp_rate_mean = float(resp_counts.mean() / ((idx_resp_end-idx_resp_start)/FS))
        else:
            resp_counts = np.zeros(n_trials)
            resp_rate_mean = float(np.nan)
        print("  baseline mean rate (Hz):", base_rate_mean)
        print("  response mean rate (Hz):", resp_rate_mean)

    # 3) attempt to re-run compute_responsiveness on these matrices (prints diag)
    print("\nRe-running compute_responsiveness on available matrices to see diagnostics (this is only for inspection):")
    for name in ('Rough','Smooth'):
        mat = cluster_spike_data[CID].get(name)
        print("\n---", name, "---")
        try:
            resp, diag = compute_responsiveness(mat, t_zeros=T0, fs=FS, analysis_win=RESP_WIN,
                                               nboot=2000, alpha=0.05, k_sem=2.0, abs_floor=0.25, min_trials=3, seed=123)
            print("resp flag:", resp)
            print("diag keys:", list(diag.keys()) if isinstance(diag, dict) else type(diag))
            pprint(diag)
        except Exception as e:
            print("compute_responsiveness raised:", repr(e))

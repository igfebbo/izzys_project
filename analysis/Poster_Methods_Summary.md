# Methods & Quality Control Summary

## 1. Data Acquisition & Preprocessing
* **Probe Configuration**: NeuroNexus/Cambridge NeuroTech 64-channel dual-shank probes (e.g., H7 Assy).
* **Sampling Rate**: 30,000 Hz.
* **Spike Sorting**: Kilosort 4.0 via SpikeInterface pipeline.
* **Manual Curation**: All units vetted in `phy` for waveform consistency and stationarity.

## 2. Quality Control (QC) Pipeline
We implement a two-stage quality control process to isolate high-quality single units (SUs):

### **Stage 1: Temporal Metrics (Waveform & Stability)**
* **ISI Contamination (RP Violation)**: < 0.2 (Refractory period contamination).
* **Signal-to-Noise Ratio (SNR)**: > 5.0 (Ensuring robust signal detection).
* **Presence Ratio**: > 0.6 (Threshold for session-wide stability).
* **Amplitude Cutoff**: < 0.1 (Estimating % of missed spikes due to noise floor).
* **Persistence**: Unit active through the final third of the session (Persistence Span ≥ 0.66).

### **Stage 2: Spatial Metrics (Local Isolation)**
Calculated using Principal Component Analysis (PCA) on the center channel and adjacent channels:
* **Isolation Distance**: > 10.0 (Measuring distance of the cluster from its nearest neighbor in Mahalanobis space).
* **d-prime**: > 2.0 (Statistical separation between clusters).
* **L-Ratio**: < 0.1 (Quantifying cluster overlap and contamination).

## 3. Statistical Analysis
### **Responsivity**
A robust, multi-stage criteria ensures that units are genuinely modulated by the stimulus:
* **Bootstrapped Significance**: 100ms response bins are compared to the 1.0s baseline distribution using a **Paired Bootstrap** method (2,000 iterations). A bin is significant if the 95% Confidence Interval ($\alpha < 0.05$) of the mean rate difference does not cross zero.
* **Magnitude Floor**: The absolute change in firing rate must exceed $1.0\text{ Hz}$ compared to baseline.
* **Participation Guard**: To avoid noise-driven significance, the unit must fire in at least 5 trials within the significant bin.
* **Sign Support**: At least 10 trials (or 10% of the session) must show a consistent rate change of $\geq 1\text{ Hz}$ in the same direction as the mean modulation.
* **Temporal Consistency (Consecutive Bin Filter)**: Units are only classified as responsive if they show significance in **at least two consecutive 100ms bins**, ensuring the modulation is sustained rather than a solitary transient outlier.
* **Modulation Index (MI)**: Quantifies the depth of modulation:
  $$MI = \left| \frac{\text{Response} - \text{Baseline}}{\text{Response} + \text{Baseline}} \right|$$

### **Selectivity**
* **Metric**: **Texture Selectivity Index (TSI)**
  $$TSI = \frac{\bar{f}_{\text{Rough}} - \bar{f}_{\text{Smooth}}}{|\bar{f}_{\text{Rough}}| + |\bar{f}_{\text{Smooth}}|}$$
* **Significance**: Permutation test (2,000 shuffles) per responsive bin.
* **Correction**: False Discovery Rate (FDR) using Benjamini-Hochberg method across all time bins ($\alpha < 0.01$).

## 4. Cell Type Classification
Units classified by waveform morphology (Peak-to-Valley duration):
* **Fast-Spiking (FS)**: $P2V < 0.4$ ms (Putative interneurons).
* **Regular-Spiking (RS)**: $P2V > 0.5$ ms (Putative excitatory cells).

## 5. Thalamic Localization
* **VPM**: Clusters restricted to Shank 1 (distinguished by channel map coordinates $x < 100\mu m$) and confirmed by anatomical targeting.
* **POm**: Clusters from dedicated POm targeting sessions (e.g., KL mice), verified by response latency and depth profile.

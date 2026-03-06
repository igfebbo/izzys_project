import matplotlib.pyplot as plt
import numpy as np

# Create figure
fig, ax = plt.subplots(figsize=(10, 6))

# Time axis
time = np.linspace(0, 2, 1000)

# Fast-Spiking waveform (narrow)
fs_peak_time = 0.4
fs_valley_time = 0.7
fs_waveform = -150 * np.exp(-((time - fs_peak_time)**2) / 0.005) + \
               60 * np.exp(-((time - fs_valley_time)**2) / 0.02)

# Regular-Spiking waveform (wider)
rs_peak_time = 0.6
rs_valley_time = 1.2
rs_waveform = -120 * np.exp(-((time - rs_peak_time)**2) / 0.015) + \
               40 * np.exp(-((time - rs_valley_time)**2) / 0.05)

# Plot waveforms
ax.plot(time, fs_waveform, 'b-', linewidth=2.5, label='Fast-Spiking (FS) ~0.3 ms')
ax.plot(time, rs_waveform, 'r-', linewidth=2.5, label='Regular-Spiking (RS) ~0.6 ms')

# Mark peaks and valleys
ax.plot(fs_peak_time, -150, 'bo', markersize=10, label='FS Peak')
ax.plot(fs_valley_time, 60, 'bs', markersize=10, label='FS Valley')
ax.plot(rs_peak_time, -120, 'ro', markersize=10, label='RS Peak')
ax.plot(rs_valley_time, 40, 'rs', markersize=10, label='RS Valley')

# Draw peak-to-valley duration arrows
# FS arrow
ax.annotate('', xy=(fs_valley_time, -80), xytext=(fs_peak_time, -80),
            arrowprops=dict(arrowstyle='<->', color='blue', lw=2))
ax.text((fs_peak_time + fs_valley_time)/2, -95, 'FS: 0.3 ms', 
        ha='center', fontsize=11, color='blue', fontweight='bold')

# RS arrow
ax.annotate('', xy=(rs_valley_time, -60), xytext=(rs_peak_time, -60),
            arrowprops=dict(arrowstyle='<->', color='red', lw=2))
ax.text((rs_peak_time + rs_valley_time)/2, -75, 'RS: 0.6 ms', 
        ha='center', fontsize=11, color='red', fontweight='bold')

# Labels and formatting
ax.set_xlabel('Time (ms)', fontsize=14, fontweight='bold')
ax.set_ylabel('Voltage (μV)', fontsize=14, fontweight='bold')
ax.set_title('Peak-to-Valley Duration Measurement', fontsize=16, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
ax.set_xlim(0, 2)
ax.set_ylim(-180, 80)

# Legend
ax.legend(loc='upper right', fontsize=10)

plt.tight_layout()
plt.savefig('/home/izzy/.gemini/antigravity/brain/7f67b28f-d691-4e00-ae9a-6fbf3ff19ec8/peak_to_valley_correct.png', 
            dpi=300, bbox_inches='tight')
print("✅ Diagram saved!")
plt.close()

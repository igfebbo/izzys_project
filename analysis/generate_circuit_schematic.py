import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Configure professional academic font
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
})

def generate_detailed_circuit():
    fig, ax = plt.subplots(figsize=(10, 10), facecolor='white')
    ax.set_facecolor('white')
    
    # Theme Colors
    color_navy = '#1C2C46'
    color_sage = '#BACDB0'
    color_terracotta = '#A62A2A' # Project FS color?
    color_ntsr1 = '#5B8662'    # Muted Professional Green
    color_exc = '#4E5A65'      # Muted Grey/Blue for EXCs
    color_som = '#7D5BA6'      # Muted Purple
    color_l4_exc = '#4A6FA5'   # Muted Blue
    
    # 1. Define Layer Boundaries (Y coordinates)
    # Total Height 1.0
    layers = {
        'L1': (0.90, 0.98),
        'L2/3': (0.75, 0.90),
        'L4': (0.58, 0.75),
        'L5a': (0.45, 0.58),
        'L5b': (0.35, 0.45),
        'L6': (0.15, 0.35),
    }
    
    # Draw Layer Lines
    for name, (top, bottom) in layers.items():
        ax.axhline(top, color='#DCDCDC', lw=1, zorder=0)
        ax.text(0.05, (top + bottom)/2, name, va='center', fontsize=22, fontweight='bold', color=color_navy)
    ax.axhline(0.98, color='#DCDCDC', lw=1, zorder=0)

    # 2. Draw Cell Bodies
    # Coordinates (x, y)
    coords = {
        'L4_FS': (0.4, 0.68),
        'L4_EXC': (0.6, 0.68),
        'L5a_FS': (0.4, 0.52),
        'L5a_EXC': (0.65, 0.52),
        'L5a_SOM': (0.25, 0.52),
        'L6_NTSR1': (0.45, 0.25),
    }

    # FS (Red Circles)
    for c in ['L4_FS', 'L5a_FS']:
        x, y = coords[c]
        ax.scatter(x, y, s=400, color=color_terracotta, edgecolor=color_navy, lw=1.5, zorder=5)
    
    # L4 EXC (Blue Circle)
    x, y = coords['L4_EXC']
    ax.scatter(x, y, s=400, color=color_l4_exc, edgecolor=color_navy, lw=1.5, zorder=5)
    
    # L5a SOM (Purple Circle)
    x, y = coords['L5a_SOM']
    ax.scatter(x, y, s=400, color=color_som, edgecolor=color_navy, lw=1.5, zorder=5)
    
    # L5a EXC (Grey Triangle)
    x, y = coords['L5a_EXC']
    ax.scatter(x, y, s=600, color=color_exc, marker='^', edgecolor=color_navy, lw=1.5, zorder=5)
    
    # L6 NTSR1 (Green Triangle)
    x, y = coords['L6_NTSR1']
    ax.scatter(x, y, s=600, color=color_ntsr1, marker='^', edgecolor=color_navy, lw=1.5, zorder=5)

    # 3. Draw Projections
    
    # A. Ntsr1 Down to Thalamus
    # Aligning the VPM precisely under the Ntsr1 cell
    ntsr1_x, ntsr1_y = coords['L6_NTSR1']
    # Moving bubble lower (y=0.03) and keeping label consistent
    vpm_center = (ntsr1_x, 0.03) 
    ax.annotate("", xy=(ntsr1_x, 0.07), xytext=(ntsr1_x, ntsr1_y),
                arrowprops=dict(arrowstyle="->", color=color_ntsr1, lw=3, mutation_scale=20), zorder=4)
    vpm_oval = patches.Ellipse(vpm_center, 0.25, 0.08, edgecolor=color_ntsr1, facecolor='none', lw=2)
    ax.add_patch(vpm_oval)
    ax.text(vpm_center[0], vpm_center[1], 'VPM/POm', ha='center', va='center', fontweight='bold', color=color_ntsr1, fontsize=18)

    # B. Ntsr1 Axon branching to L5a and L4 FS
    # Trunk is now perfectly vertical starting from the cell
    trunk_x = ntsr1_x 
    ax.plot([trunk_x, trunk_x], [ntsr1_y, 0.68], color=color_ntsr1, lw=2.5, zorder=3)
    # Branches
    ax.annotate("", xy=coords['L5a_FS'], xytext=(trunk_x, coords['L5a_FS'][1]),
                arrowprops=dict(arrowstyle="->", color=color_ntsr1, lw=2.5, mutation_scale=15), zorder=3)
    ax.annotate("", xy=coords['L4_FS'], xytext=(trunk_x, coords['L4_FS'][1]),
                arrowprops=dict(arrowstyle="->", color=color_ntsr1, lw=2.5, mutation_scale=15), zorder=3)
    ax.annotate("", xy=coords['L5a_EXC'], xytext=(trunk_x, coords['L5a_EXC'][1]),
                arrowprops=dict(arrowstyle="->", color=color_ntsr1, lw=2.5, alpha=0.6, mutation_scale=15), zorder=3)
    
    # C. FS inhibition (Loop/Blob style from image)
    # ... (same)
    # L4 FS -> L4 EXC
    ax.annotate("", xy=coords['L4_EXC'], xytext=coords['L4_FS'],
                arrowprops=dict(arrowstyle="-|>", color=color_terracotta, lw=4, 
                               connectionstyle="arc3,rad=-0.3", mutation_scale=25), zorder=4)
    # L5a FS -> L5a EXC
    ax.annotate("", xy=coords['L5a_EXC'], xytext=coords['L5a_FS'],
                arrowprops=dict(arrowstyle="-|>", color=color_terracotta, lw=2, alpha=0.5,
                               connectionstyle="arc3,rad=-0.2", mutation_scale=15), zorder=4)

    # D. L5a EXC Outward projections (Now perfectly vertical)
    exc_x, exc_y = coords['L5a_EXC']
    # Up to L2/3
    ax.annotate("", xy=(exc_x, 0.9), xytext=(exc_x, exc_y),
                arrowprops=dict(arrowstyle="->", color=color_exc, lw=2.5, mutation_scale=20), zorder=3)
    # Down out of cortex
    ax.annotate("", xy=(exc_x, 0.0), xytext=(exc_x, exc_y),
                arrowprops=dict(arrowstyle="->", color=color_exc, lw=2.5, mutation_scale=20), zorder=3)

    # E. SOM -> L5a FS (?) or EXC? (Image shows branch to FS and EXC area)
    ax.annotate("", xy=coords['L5a_FS'], xytext=coords['L5a_SOM'],
                arrowprops=dict(arrowstyle="->", color=color_som, lw=2.5, alpha=0.7), zorder=3)

    # 4. Legend (Matches first image style)
    legend_items = [
        (color_exc, '^', 'L5a EXC'),
        (color_l4_exc, 'o', 'L4 EXC'),
        (color_terracotta, 'o', 'FS'),
        (color_som, 'o', 'SOM'),
        (color_ntsr1, '^', 'L6 NTSR1'),
    ]
    
    leg_x = 0.8
    leg_y_start = 0.7
    for i, (col, mark, txt) in enumerate(legend_items):
        ax.scatter(leg_x, leg_y_start - i*0.06, s=200, color=col, marker=mark, edgecolor=color_navy, lw=1)
        ax.text(leg_x + 0.04, leg_y_start - i*0.06, txt, va='center', fontsize=20, fontweight='bold', color=color_navy)

    # 5. Citation (Bottom Left)
    ax.text(0.01, -0.04, 'Adapted from Kim & Brown et al. 2014', 
            ha='left', va='bottom', fontsize=14, fontstyle='italic', color=color_navy, alpha=0.7)

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.02)
    ax.axis('off')
    
    output_path = "/home/izzy/data/results_plots/Circuit_Diagram_Detailed.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Detailed schematic saved to {output_path}")

if __name__ == "__main__":
    generate_detailed_circuit()

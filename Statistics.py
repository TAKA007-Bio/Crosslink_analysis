"""
Crosslink Mass Spectrometry (XLMS) Data Analysis
Analysis of 4 Beads (A1, A2, B1, B2) with DSSO crosslinker

FILES ANALYZED:
- result_2026.03.30.filtered_cross-linked_peptides.csv
- result_2026.03.30.filtered_loop-linked_peptides.csv
- result_2026.03.30.filtered_mono-linked_peptides.csv
- result_2026.03.30.filtered_regular_peptides.csv

ANALYSIS GOALS:
1. Total spectrum count per Bead (A1, A2, B1, B2)
2. Count and proportion of cross / loop / mono / regular per Bead
3. Pearson correlation between B1 and B2
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import numpy as np
import re
import os
from pathlib import Path
from scipy import stats

# Set English fonts only
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_palette("husl")

# ============ SETUP PATHS ============
# SCRIPT_DIR is resolved from __file__ so input CSVs and output files
# are always read/written from the same folder as this script,
# regardless of which directory you launch Python from.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = SCRIPT_DIR

print(f"Script / output directory: {SCRIPT_DIR}")


# ============ DATA LOADING ============
print("=" * 80)
print("CROSSLINK MASS SPECTROMETRY DATA ANALYSIS - BEAD COMPARISON")
print("=" * 80)

# File paths - matched by keyword so any filename prefix/suffix is handled automatically
import glob

def find_file(keyword):
    """
    FILE MATCHING METHOD:
    - Uses glob to search for files containing a keyword in their name
    - Example: keyword='cross-linked_peptides' matches
      '1774957114764_result_2026_03_30_filtered_cross-linked_peptides.csv'
    - Raises a clear error if 0 or 2+ matches are found
    """
    matches = glob.glob(os.path.join(SCRIPT_DIR, f'*{keyword}*'))
    if len(matches) == 1:
        return matches[0]
    elif len(matches) == 0:
        raise FileNotFoundError(f"No file found in {SCRIPT_DIR} matching '*{keyword}*'")
    else:
        raise ValueError(f"Multiple files match '*{keyword}*': {matches}\nPlease keep only one per type.")

FILE_CROSS   = find_file('cross-linked_peptides')
FILE_LOOP    = find_file('loop-linked_peptides')
FILE_MONO    = find_file('mono-linked_peptides')
FILE_REGULAR = find_file('regular_peptides')

BEAD_LIST = ['A1', 'A2', 'B1', 'B2']
TYPE_LIST  = ['cross', 'loop', 'mono', 'regular']


# ============ FILE PARSER ============
def parse_bead_file(filepath, pep_type):
    """
    HIERARCHICAL FILE FORMAT PARSER
    HOW IT WORKS:
    - The pLink output CSV has a 2-level row structure:
      * Peptide row:  cols[0] = Peptide_Order (integer), cols[1] = Peptide sequence
      * Spectrum row: cols[0] = empty,                  cols[1] = Spectrum_Order,
                      cols[2] = Title (DTA filename)

    BEAD IDENTIFICATION:
    - DTA filename contains: BeadsAB_A1, BeadsAB_A2, BeadsAB_B1, BeadsAB_B2
    - Example: Ex1_20260327_CJQ_tBuPhoX_BeadsAB_B1.32830.32830.3.1.dta
    - Regex pattern: BeadsAB_(A1|A2|B1|B2) extracts the bead label

    RETURNS: list of dicts with keys Peptide, Title, Bead, Type
    """
    records = []
    current_peptide = None

    with open(filepath, 'r', encoding='utf-8', errors='replace') as fh:
        lines = fh.readlines()

    # Skip the 2 header rows (column name rows)
    for line in lines[2:]:
        line = line.rstrip('\r\n')
        if not line:
            continue
        cols = line.split(',')

        # Peptide row: first column is a non-empty integer
        if cols[0].strip().isdigit():
            current_peptide = cols[1].strip() if len(cols) > 1 else None

        # Spectrum row: first column is empty, second column is integer
        elif cols[0].strip() == '' and len(cols) > 2 and cols[1].strip().isdigit():
            title = cols[2].strip()
            # Extract bead label from filename
            match = re.search(r'BeadsAB_(A1|A2|B1|B2)', title)
            bead = match.group(1) if match else 'Unknown'
            records.append({
                'Peptide': current_peptide,
                'Title':   title,
                'Bead':    bead,
                'Type':    pep_type,
            })

    return records


# ============ LOAD ALL 4 FILES ============
print(f"\nLoading 4 peptide type files...")
print("-" * 40)

all_records = []
file_map = [
    (FILE_CROSS,   'cross'),
    (FILE_LOOP,    'loop'),
    (FILE_MONO,    'mono'),
    (FILE_REGULAR, 'regular'),
]

for filename, pep_type in file_map:
    recs = parse_bead_file(filename, pep_type)
    print(f"{pep_type:8s}: {len(recs):7d} spectra loaded  ({filename})")
    all_records.extend(recs)

df = pd.DataFrame(all_records)
print(f"\nTotal spectra loaded: {len(df)}")
print(f"Columns: {list(df.columns)}")
print(f"Beads detected: {sorted(df['Bead'].unique())}")


# ============ REQUIREMENT 1: TOTAL SPECTRUM COUNT PER BEAD ============
print("\n" + "=" * 80)
print("REQUIREMENT 1: TOTAL SPECTRUM COUNT PER BEAD")
print("=" * 80)

"""
SPECTRUM COUNTING:
- Total spectra = all rows belonging to that bead (across all 4 peptide types)
- Each row in the spectrum-level data = one spectrum detection event
- No deduplication here: raw spectrum count reflects instrument acquisition depth
"""

total_per_bead = df.groupby('Bead').size().reindex(BEAD_LIST, fill_value=0)

print("\nTotal spectra per Bead:")
print("-" * 40)
grand_total = total_per_bead.sum()
for bead in BEAD_LIST:
    count = total_per_bead[bead]
    percent = 100 * count / grand_total
    print(f"Bead {bead}: {count:7d} spectra ({percent:5.1f}%)")
print(f"\nGrand total: {grand_total}")


# ============ REQUIREMENT 2: COUNT AND PROPORTION PER TYPE PER BEAD ============
print("\n" + "=" * 80)
print("REQUIREMENT 2: SPECTRUM COUNT & PROPORTION BY TYPE PER BEAD")
print("=" * 80)

"""
TYPE BREAKDOWN:
- cross:   cross-linked peptide pairs (two peptides connected by DSSO)
- loop:    loop-linked peptides (one peptide with two crosslink sites)
- mono:    mono-linked peptides (one reactive end unreacted / hydrolyzed)
- regular: unmodified regular peptides
For each Bead: count per type + percentage of that Bead's total
"""

# Build count table: rows = Bead, cols = Type
count_table = df.groupby(['Bead', 'Type']).size().unstack(fill_value=0)
count_table = count_table.reindex(index=BEAD_LIST, columns=TYPE_LIST, fill_value=0)
count_table['Total'] = count_table[TYPE_LIST].sum(axis=1)

# Proportion table
prop_table = count_table[TYPE_LIST].div(count_table['Total'], axis=0) * 100

print("\nSpectrum counts per Bead × Type:")
print("-" * 60)
header = f"{'Bead':>6}  {'cross':>8}  {'loop':>8}  {'mono':>8}  {'regular':>8}  {'Total':>8}"
print(header)
print("-" * 60)
for bead in BEAD_LIST:
    row = "  ".join(f"{int(count_table.loc[bead, t]):>8}" for t in TYPE_LIST)
    total = int(count_table.loc[bead, 'Total'])
    print(f"  {bead:>4}  {row}  {total:>8}")

print("\nProportions (%) per Bead:")
print("-" * 60)
print(header.replace('Total', '     '))
print("-" * 60)
for bead in BEAD_LIST:
    row = "  ".join(f"{prop_table.loc[bead, t]:>7.1f}%" for t in TYPE_LIST)
    print(f"  {bead:>4}  {row}")


# ============ REQUIREMENT 3: PEARSON CORRELATION B1 vs B2 ============
print("\n" + "=" * 80)
print("REQUIREMENT 3: PEARSON CORRELATION B1 vs B2")
print("=" * 80)

"""
PEARSON CORRELATION METHOD:
- For each unique peptide: count how many spectra it generated in B1 and B2 separately
- This gives two vectors of spectrum counts (one per bead) aligned by peptide
- Only peptides detected in BOTH B1 and B2 are included (inner join)
- Pearson r measures linear correlation of detection depth between replicates

WHY THIS METRIC:
- Highly abundant peptides should generate many spectra in both B1 and B2
- High r (close to 1.0) indicates B1 and B2 are consistent biological replicates
- Low r suggests sample preparation or fractionation variability
"""

# Count spectra per peptide for B1 and B2 (across all types)
b1_counts = df[df['Bead'] == 'B1'].groupby('Peptide').size().rename('B1')
b2_counts = df[df['Bead'] == 'B2'].groupby('Peptide').size().rename('B2')

# Merge: keep only peptides present in BOTH beads
merged_b1b2 = pd.concat([b1_counts, b2_counts], axis=1).dropna()

# Log2 transform spectrum counts before correlation
# WHY LOG2:
# - Spectrum counts span a wide dynamic range (1 to hundreds)
# - Log2 compresses the range so highly abundant peptides don't dominate
# - log2(x+1) used to safely handle count = 1 (log2(1) = 0, avoids log(0))
merged_b1b2['B1_log2'] = np.log2(merged_b1b2['B1'] + 1)
merged_b1b2['B2_log2'] = np.log2(merged_b1b2['B2'] + 1)

print(f"\nPeptides detected in B1:            {len(b1_counts):6d}")
print(f"Peptides detected in B2:            {len(b2_counts):6d}")
print(f"Peptides in BOTH B1 and B2:         {len(merged_b1b2):6d}  (used for correlation)")
print(f"B1-only peptides:                   {len(b1_counts) - len(merged_b1b2):6d}")
print(f"B2-only peptides:                   {len(b2_counts) - len(merged_b1b2):6d}")

pearson_r, pearson_p = stats.pearsonr(merged_b1b2['B1_log2'], merged_b1b2['B2_log2'])

print(f"\nPearson correlation coefficient r = {pearson_r:.4f}")
print(f"p-value                           = {pearson_p:.2e}")

if pearson_r >= 0.95:
    interpretation = "Excellent reproducibility"
elif pearson_r >= 0.90:
    interpretation = "Very good reproducibility"
elif pearson_r >= 0.80:
    interpretation = "Good reproducibility"
else:
    interpretation = "Moderate reproducibility - check sample prep"
print(f"Interpretation:                      {interpretation}")


# ============ VISUALIZATION 1: SPECTRUM COUNT AND PROPORTION PER BEAD ============
print("\n" + "=" * 80)
print("GENERATING VISUALIZATIONS")
print("=" * 80)

fig, axes = plt.subplots(1, 3, figsize=(20, 7))
fig.suptitle('XLMS Bead Analysis: Spectrum Counts and Proportions',
             fontsize=16, fontweight='bold', y=1.01)

type_colors = plt.cm.Set2(np.linspace(0, 0.8, len(TYPE_LIST)))
color_map = dict(zip(TYPE_LIST, type_colors))

# Plot 1: Total spectra per bead
ax1 = axes[0]
bead_colors = plt.cm.viridis(np.linspace(0, 1, len(BEAD_LIST)))
bars1 = ax1.bar(BEAD_LIST, [total_per_bead[b] for b in BEAD_LIST],
                color=bead_colors, edgecolor='black', linewidth=1.5, alpha=0.85)
ax1.set_xlabel('Bead', fontsize=12, fontweight='bold')
ax1.set_ylabel('Total Spectrum Count', fontsize=12, fontweight='bold')
ax1.set_title('Total Spectra per Bead', fontsize=13, fontweight='bold')
ax1.grid(axis='y', alpha=0.3)
for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2., height,
             f'{int(height):,}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Plot 2: Stacked bar - absolute counts by type
ax2 = axes[1]
bottoms = np.zeros(len(BEAD_LIST))
for ptype, color in zip(TYPE_LIST, type_colors):
    vals = [int(count_table.loc[b, ptype]) for b in BEAD_LIST]
    bars2 = ax2.bar(BEAD_LIST, vals, bottom=bottoms,
                    color=color, edgecolor='black', linewidth=0.8,
                    alpha=0.85, label=ptype.capitalize())
    # Label each segment if it's large enough to read
    for bar, val, bot in zip(bars2, vals, bottoms):
        if val > total_per_bead.max() * 0.03:
            ax2.text(bar.get_x() + bar.get_width() / 2., bot + val / 2.,
                     f'{int(val):,}', ha='center', va='center',
                     fontsize=8, fontweight='bold', color='black')
    bottoms += np.array(vals, dtype=float)
# Total label on top of each bar
for i, bead in enumerate(BEAD_LIST):
    ax2.text(i, total_per_bead[bead] + total_per_bead.max() * 0.01,
             f'{int(total_per_bead[bead]):,}', ha='center', va='bottom',
             fontsize=9, fontweight='bold')
ax2.set_xlabel('Bead', fontsize=12, fontweight='bold')
ax2.set_ylabel('Spectrum Count', fontsize=12, fontweight='bold')
ax2.set_title('Spectrum Count by Type (Absolute)', fontsize=13, fontweight='bold')
ax2.legend(loc='upper left', fontsize=10)
ax2.grid(axis='y', alpha=0.3)

# Plot 3: Stacked bar - proportions (%)
ax3 = axes[2]
bottoms3 = np.zeros(len(BEAD_LIST))
for ptype, color in zip(TYPE_LIST, type_colors):
    vals3 = [prop_table.loc[b, ptype] for b in BEAD_LIST]
    bars3 = ax3.bar(BEAD_LIST, vals3, bottom=bottoms3,
                    color=color, edgecolor='black', linewidth=0.8,
                    alpha=0.85, label=ptype.capitalize())
    for bar, val, bot in zip(bars3, vals3, bottoms3):
        if val > 2.0:
            ax3.text(bar.get_x() + bar.get_width() / 2., bot + val / 2.,
                     f'{val:.1f}%', ha='center', va='center',
                     fontsize=8, fontweight='bold', color='black')
    bottoms3 += np.array(vals3)
ax3.set_xlabel('Bead', fontsize=12, fontweight='bold')
ax3.set_ylabel('Proportion (%)', fontsize=12, fontweight='bold')
ax3.set_title('Spectrum Proportion by Type (%)', fontsize=13, fontweight='bold')
ax3.set_ylim(0, 108)
ax3.legend(loc='upper left', fontsize=10)
ax3.grid(axis='y', alpha=0.3)

plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, 'bead_spectrum_overview.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Saved: {output_path}")


# ============ VISUALIZATION 2: B1 vs B2 PEARSON SCATTER ============
fig2, ax_scatter = plt.subplots(figsize=(8, 7))

# Scatter plot - using log2-transformed counts
ax_scatter.scatter(merged_b1b2['B1_log2'], merged_b1b2['B2_log2'],
                   alpha=0.3, s=15, color='steelblue', edgecolors='none',
                   label=f'Shared peptides (n={len(merged_b1b2):,})')

# Linear regression line
slope, intercept = np.polyfit(merged_b1b2['B1_log2'], merged_b1b2['B2_log2'], 1)
x_fit = np.array([merged_b1b2['B1_log2'].min(), merged_b1b2['B1_log2'].max()])
ax_scatter.plot(x_fit, slope * x_fit + intercept,
                color='crimson', lw=2, label=f'Regression: y={slope:.2f}x+{intercept:.2f}')

# Identity line y=x
lim = max(merged_b1b2['B1_log2'].max(), merged_b1b2['B2_log2'].max())
ax_scatter.plot([0, lim], [0, lim], 'k--', lw=1.2, alpha=0.4, label='y = x (ideal)')

# Annotate r value
ax_scatter.text(0.05, 0.92,
                f'Pearson r = {pearson_r:.4f}\np = {pearson_p:.2e}\nn = {len(merged_b1b2):,}',
                transform=ax_scatter.transAxes, fontsize=12,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.6))

ax_scatter.set_xlabel('B1 log2(Spectrum Count + 1)', fontsize=12, fontweight='bold')
ax_scatter.set_ylabel('B2 log2(Spectrum Count + 1)', fontsize=12, fontweight='bold')
ax_scatter.set_title('B1 vs B2 Reproducibility (Pearson Correlation, log2)\nAll Peptide Types Combined',
                     fontsize=13, fontweight='bold')
ax_scatter.legend(fontsize=10)
ax_scatter.grid(alpha=0.3)

plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, 'B1_B2_pearson_correlation.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Saved: {output_path}")


# ============ EXPORT SUMMARY DATA ============
print("\n" + "=" * 80)
print("DATA EXPORT")
print("=" * 80)

# Export 1: Bead summary table
summary_rows = []
for bead in BEAD_LIST:
    row = {'Bead': bead, 'Total_Spectra': int(count_table.loc[bead, 'Total'])}
    for ptype in TYPE_LIST:
        row[f'{ptype}_count']   = int(count_table.loc[bead, ptype])
        row[f'{ptype}_percent'] = round(prop_table.loc[bead, ptype], 2)
    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
output_path = os.path.join(OUTPUT_DIR, 'bead_type_summary.csv')
summary_df.to_csv(output_path, index=False)
print(f"\nExported: {output_path}")
print(summary_df.to_string(index=False))

# Export 2: Pearson result
pearson_df = pd.DataFrame([{
    'Metric':        'B1_vs_B2_Pearson',
    'Pearson_r':     round(pearson_r, 4),
    'p_value':       f'{pearson_p:.2e}',
    'n_shared_peptides': len(merged_b1b2),
    'B1_total_peptides': len(b1_counts),
    'B2_total_peptides': len(b2_counts),
    'Interpretation': interpretation,
}])
output_path = os.path.join(OUTPUT_DIR, 'B1_B2_pearson_result.csv')
pearson_df.to_csv(output_path, index=False)
print(f"\nExported: {output_path}")
print(pearson_df.to_string(index=False))


# ============ FINAL STATISTICS SUMMARY ============
print("\n" + "=" * 80)
print("FINAL STATISTICS SUMMARY")
print("=" * 80)

print(f"\nTotal spectra analyzed: {len(df):,}")
print(f"Beads analyzed: {', '.join(BEAD_LIST)}")
print(f"Peptide types: {', '.join(TYPE_LIST)}")
print(f"\nSpectrum count range: {total_per_bead.min():,} (Bead {total_per_bead.idxmin()}) "
      f"to {total_per_bead.max():,} (Bead {total_per_bead.idxmax()})")
print(f"\nDominant peptide type in all beads: mono "
      f"(avg {prop_table['mono'].mean():.1f}%)")
print(f"Cross-linked peptide proportion:    avg {prop_table['cross'].mean():.1f}%")
print(f"\nB1 vs B2 Pearson r = {pearson_r:.4f} → {interpretation}")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)

plt.close('all')
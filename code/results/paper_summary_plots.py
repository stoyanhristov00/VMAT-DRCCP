import sys
sys.path.append('..')
import portpy.photon as pp
import numpy as np
import os  
import pandas as pd
import cvxpy as cp
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.lines import Line2D
import argparse 

## IMPORT DATA ##

parser = argparse.ArgumentParser(description="Visualise DVH clouds for a PortPy patient folder.")
parser.add_argument("folder", type=str)
args = parser.parse_args()

if not os.path.isdir(args.folder):
    raise ValueError(f"Provided folder does not exist: {args.folder}")

input_path_dao = args.folder
patient_id = os.path.basename(os.path.normpath(input_path_dao))

sol_det = pp.load_optimal_sol(sol_name="sol_SCP_DAO_det_ctv.pkl", path=input_path_dao)
sol_so = pp.load_optimal_sol(sol_name="sol_SCP_DAO_r_ctv.pkl", path=input_path_dao)
sol_dro_02 = pp.load_optimal_sol(sol_name="sol_SCP_DAO_dr__radius02_ctv.pkl", path=input_path_dao)
sol_dro_05 = pp.load_optimal_sol(sol_name="sol_SCP_DAO_dr__radius05_ctv.pkl", path=input_path_dao)
sol_dro_08 = pp.load_optimal_sol(sol_name="sol_SCP_DAO_dr__radius08_ctv.pkl", path=input_path_dao)
sol_det_ptv = pp.load_optimal_sol(sol_name="sol_SCP_DAO_det_ptv.pkl", path=input_path_dao)

my_plan_det = pp.load_plan(plan_name = 'my_plan_SCP_DAO_det_1arcs.pkl', path=input_path_dao)

## SCENARIO DEFINITIONS ##

# Scenario codes match the shifted-structure naming convention used when the
# shifted CTV structures were created (CTV_x+6, CTV_y-6, etc.); 0 / 'nominal'
# maps to the unshifted 'CTV' structure itself.

# In-sample: nominal + 6mm shifts along each axis
IN_SAMPLE_SCENARIOS = ['x-6', 'x+6', 'y-6', 'y+6', 'z-6', 'z+6']

# Out-of-sample: 3mm and 9mm shifts along each axis. Built now but NOT yet
# included in `shifts` below -- add OUT_OF_SAMPLE_SCENARIOS into shifts when
# ready to include these on the plot.
OUT_OF_SAMPLE_SCENARIOS = [
    #'x-3', 'x+3', 
    'x-9', 'x+9',
    #'y-3', 'y+3', 
    'y-9', 'y+9',
    #'z-3', 'z+3', 
    'z-9', 'z+9',
]


def scenario_struct_name(struct, scenario):
    """
    Map a scenario code/label to the structure name holding that scenario's
    shifted mask (e.g. 'CTV_x+6'), mirroring `_scenario_struct_name` in the
    optimization classes.
    """
    if scenario == 0 or scenario == 'nominal':
        return struct
    return f'{struct}_{scenario}'


## BUILD PLOTS ##

# OAR names and mappings
oar_mapping = {
    'ESOPHAGUS': 'Oesophagus',
    'LUNG_L': 'Left Lung',
    'LUNG_R': 'Right Lung',
    'CORD': 'Cord'
    #'LUNGS_NOT_GTV': 'Lungs-GTV'
}
oars = list(oar_mapping.keys())

# Solution names and mappings
solution_mapping = {
    'sol_det': 'N-SCP',
    'sol_so': 'R-SCP',
    'sol_dro_02': "DR-SCP (2%)",
    'sol_dro_05': "DR-SCP (5%)",
    'sol_dro_08': 'DR-SCP (8%)',
    'sol_det_ptv': 'Margin'
}
solutions = {
    'sol_det': sol_det['optimal_intensity'],
    'sol_so': sol_so['optimal_intensity'],
    'sol_dro_02': sol_dro_02['optimal_intensity'],
    'sol_dro_05': sol_dro_05['optimal_intensity'],
    'sol_dro_08': sol_dro_08['optimal_intensity'],
    'sol_det_ptv': sol_det_ptv['optimal_intensity']
}
plt.figure(figsize=(14, 9))
x_categories = ['Mean Dose', 'Coverage']
x_positions = np.linspace(0, 0.6, len(x_categories))  # Compress x positions to be closer

x_offsets = {
    'N-SCP': -0.2,
    'R-SCP': -0.12,
    'DR-SCP (2%)': -0.04,
    'DR-SCP (5%)': 0.04,
    'DR-SCP (8%)': 0.12,
    'Margin': 0.2
}
# Get prescription
target = ['CTV']
ctv_pres = my_plan_det.get_prescription()
num_frac = my_plan_det.get_num_of_fractions()
Dij = my_plan_det.inf_matrix.A

# Scenarios to plot: nominal + in-sample shifts (out-of-sample built above,
# not included yet)
shifts = [0] + IN_SAMPLE_SCENARIOS
shifts += OUT_OF_SAMPLE_SCENARIOS 

# CTV dose plot with Mean Dose and 90% CVaR
ctv_data = {'Mean Dose': [], 'Coverage': [], 'Solution': [], 'Shift': []}
for sol_name, x in solutions.items():
    for shift in shifts:
        ctv_voxels = my_plan_det.inf_matrix.get_opt_voxels_idx(scenario_struct_name('CTV', shift))
        ctv_dose = Dij[ctv_voxels] @ x
        mean_dose = (ctv_dose.mean()  * num_frac ) / ctv_pres * 100

        # Compute CVaR (mean conditional on being below 90th percentile)
        percentile_90 = np.percentile(ctv_dose, 10)
        cvar_90 = (ctv_dose[ctv_dose <= percentile_90].mean() * num_frac ) / ctv_pres * 100

        # Store results
        ctv_data['Mean Dose'].append(mean_dose)
        ctv_data['Coverage'].append(cvar_90)
        ctv_data['Solution'].append(solution_mapping[sol_name])
        ctv_data['Shift'].append(shift)
        
colors = {'N-SCP': 'b', 'R-SCP': 'g', 'DR-SCP (2%)': 'mediumorchid', 'DR-SCP (5%)': 'darkorchid', 'DR-SCP (8%)': 'rebeccapurple', 'Margin':'r'}
# In-sample (nominal + 6mm shifts) get an open black border; out-of-sample
# shifts (if added to `shifts` above) get no border -- see the scatter loop.
highlight_shifts = {0} | set(IN_SAMPLE_SCENARIOS)

for sol_name in solution_mapping.values():
    sol_indices = [i for i, label in enumerate(ctv_data['Solution']) if label == sol_name]
    
    for i, category in enumerate(x_categories):
        x_pos = i + x_offsets[sol_name]
        
        for j in sol_indices:
            dose_value = ctv_data[category][j]
            shift_value = ctv_data['Shift'][j]

            # Apply black border only for selected shifts
            edge_color = 'black' if shift_value in highlight_shifts else 'none'

            # Use two scatter plots to separate border and fill transparency
            plt.scatter(x_pos, dose_value, 
                        color=colors[sol_name], alpha=0.5,  # Semi-transparent fill
                        edgecolors='none', s=150, # No edge so it's just the fill
                                    label=sol_name if i == 0 and j == sol_indices[0] else "")  

            # Overlay a second scatter for the border (fully opaque)
            if shift_value in highlight_shifts:
                plt.scatter(x_pos, dose_value, 
                            facecolor='none', edgecolors='black', s=150, linewidths=1.2)  # Only border

plt.axhline(y=95, color='black', linestyle='--', linewidth=2, alpha=0.9, xmin=0.65, xmax=0.99) 
plt.axhline(y=100, color='black', linestyle='--', linewidth=2, alpha=0.9, xmin=0.01, xmax=0.35,
            label="Goal") 
in_sample = mlines.Line2D([], [], marker='o', color='black', markerfacecolor='none', markersize=10, label="In sample", linestyle='None')
out_sample = mlines.Line2D([], [], marker='o', color='black', markerfacecolor='black', markersize=10, label="Out of sample", linestyle='None')

plt.xticks(ticks=range(len(x_categories)), labels=x_categories, fontsize=18)
# plt.xlabel("Dose Metric",fontsize=18)
plt.ylabel("% of Prescription", fontsize=18)
plt.title("")
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(handles=[*plt.gca().get_legend_handles_labels()[0], in_sample, out_sample], loc="lower center", fontsize=14)

plt.show()

plot_dir = os.path.join(input_path_dao, 'summaries')
os.makedirs(plot_dir, exist_ok=True)  # Create the folder if it doesn't exist
plt.savefig(os.path.join(plot_dir, 'dotplot.png'), format='png', dpi=300, bbox_inches='tight')

## OARPLOT ##

# Data collection
oar_dose_data = {sol: {oar: [] for oar in oars} for sol in solutions.keys()}

for sol_name, x in solutions.items():
    for oar in oars:
        if oar == "LUNG_L":
            lung_voxels = set(my_plan_det.inf_matrix.get_opt_voxels_idx(oar))
            ctv_voxels = set(my_plan_det.inf_matrix.get_opt_voxels_idx("CTV"))
            oar_voxels = np.array(sorted(lung_voxels - ctv_voxels))
        else:
            oar_voxels = my_plan_det.inf_matrix.get_opt_voxels_idx(oar)

        oar_dose = Dij[oar_voxels] @ x * num_frac  # Compute dose for the nominal case
        oar_dose_data[sol_name][oar] = oar_dose

# Matplotlib box plot
plt.figure(figsize=(10, 6))
colors = {'sol_det': 'b', 'sol_so': 'g', 'sol_dro_02': 'mediumorchid', 'sol_dro_05': 'darkorchid', 'sol_dro_08': 'rebeccapurple', 'sol_det_ptv': 'r'}

positions = np.arange(len(oars))
width = 0.1  # Small width offset for visualization

for i, sol_name in enumerate(solutions.keys()):
    data = [oar_dose_data[sol_name][oar] for oar in oars]
    plt.boxplot(data, positions=positions + (i - 2.5) * width, widths=width, 
                patch_artist=True, boxprops=dict(facecolor=colors[sol_name], alpha=0.6),
                medianprops=dict(color='black'),
                whis=[5,95], showfliers=False)

plt.xlabel("OAR")
plt.ylabel("Dose (Gy)")
plt.title("")
plt.xticks(ticks=range(len(oars)), labels=[oar_mapping[oar] for oar in oars], rotation=0)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend([plt.Line2D([0], [0], color=colors[sol], lw=4, alpha=0.6) for sol in solutions.keys()],
           [solution_mapping[sol] for sol in solutions.keys()])

plt.show()

plot_dir = os.path.join(input_path_dao, 'summaries')
os.makedirs(plot_dir, exist_ok=True)  # Create the folder if it doesn't exist
plt.savefig(os.path.join(plot_dir, 'oarplot.png'), format='png', dpi=300, bbox_inches='tight')
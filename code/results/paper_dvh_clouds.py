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
#sol_dro_08 = pp.load_optimal_sol(sol_name="sol_SCP_DAO_dr__radius08_ctv.pkl", path=input_path_dao)
sol_det_ptv = pp.load_optimal_sol(sol_name="sol_SCP_DAO_det_ptv.pkl", path=input_path_dao)

my_plan_det = pp.load_plan(plan_name = 'my_plan_SCP_DAO_det_1arcs.pkl', path=input_path_dao)

## BUILD DVH CLOUDS ##

# Scenario codes are now the shift labels themselves (e.g. 'x+6', 'y-6',
# 'z+9'), matching the structure naming convention used when the shifted CTV
# structures were created (see `_scenario_struct_name` in
# vmat_scp_optimization_dro_oars.py / vmat_scp_optimization_so_3D.py):
# 0 / 'nominal' maps to the structure itself; every other code maps to a
# structure named f'{struct}_{label}' (e.g. 'CTV_x+6').
# NOTE: confirm these labels match what's actually in your pickled structures
# (i.e. the `scenarios=[...]` kwarg passed to run_sequential_cvx_algo) --
# adjust the lists below if the y/z naming convention differs.

# In-sample: nominal + 6mm shifts along each axis
IN_SAMPLE_SCENARIOS = ['x-6', 'x+6', 'y-6', 'y+6', 'z-6', 'z+6']

# Out-of-sample: 3mm and 9mm shifts along each axis. Built now but NOT yet
# included in scenario_list below -- add OUT_OF_SAMPLE_SCENARIOS into
# scenario_list (and uncomment the corresponding scenario_labels entries
# further down) when ready to plot/report these too.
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
    shifted mask, mirroring `_scenario_struct_name` in the optimization classes.
    """
    if scenario == 0 or scenario == 'nominal':
        return struct
    return f'{struct}_{scenario}'


def get_dvh_cloud(sol: dict, struct: str, dose_1d: np.ndarray = None, weight_flag: bool = True, offset = 0):
        """
        Get dvh for the struct_name / scenario combination.

        The Dij (influence) matrix `sol['inf_matrix'].A` is shared across all
        scenarios. What differs per scenario is *which structure's voxel mask*
        gets indexed into it: each shifted scenario has its own structure
        (e.g. 'CTV_x+6') whose optimization voxels, volumes, and fraction-in-
        calc-box are pulled independently -- rather than shifting the nominal
        structure's voxel indices by a fixed integer offset.

        :param sol: optimal solution dictionary
        :param dose_1d: dose_1d which is not in solution dictionary
        :param struct: base struct_name (e.g. 'CTV')
        :param weight_flag: for non uniform voxels weight flag always True
        :param offset: scenario code (see SCENARIO_LABELS) identifying which
            shifted structure to pull dose from
        :return: x, y --> dvh for the struct_name/scenario

        :Example:

        >>> Evaluation.get_dvh(sol=sol, struct='PTV')

        """
        inf_matrix = sol['inf_matrix']
        struct_name = scenario_struct_name(struct, offset)
        vox = inf_matrix.get_opt_voxels_idx(struct_name)
        if len(vox) == 0:
            return np.array([0]), np.array([0])  # bug fix. if single 0 it can throw error while doing interpolation
        if dose_1d is None:
            dose_1d = sol['dose_1d']
        org_sort_dose = np.sort(dose_1d[vox])
        sort_ind = np.argsort(dose_1d[vox])
        org_sort_dose = np.append(org_sort_dose, org_sort_dose[-1] + 0.01)
        x = org_sort_dose
        if weight_flag:
            org_weights = inf_matrix.get_opt_voxels_volume_cc(struct_name)
            org_sort_weights = org_weights[sort_ind]
            sum_weight = np.sum(org_sort_weights)
            frac_vol = inf_matrix.get_fraction_of_vol_in_calc_box(struct_name)
            if frac_vol is None:
                y = [1]
            else:
                y = [frac_vol]
            for j in range(len(org_sort_weights)):
                y.append(y[-1] - (org_sort_weights[j] / sum_weight)*frac_vol)
        else:
            y = np.ones(len(vox) + 1) - np.arange(0, len(vox) + 1) / len(vox)
        y[-1] = 0
        y = np.array(y)
        return x, y
    
def plot_dvh_cloud(my_plan, sol, dose_1d, struct_names, radius, scenarios,
                dose_scale = "Absolute(Gy)",
                volume_scale = "Relative(%)", **options):

    if dose_1d is None:
        if 'dose_1d' not in sol:
            dose_1d = sol['inf_matrix'].A @ (sol['optimal_intensity'] * my_plan.get_num_of_fractions())
        else:
            dose_1d = sol['dose_1d']

    if sol is None:
        sol = dict()
        sol['inf_matrix'] = my_plan.inf_matrix

    # Get plotting options
    style = options.get('style', 'solid')
    width = options.get('width', 3)
    colors = options.get('colors', pp.Visualization.get_colors())
    legend_font_size = options.get('legend_font_size', 15)
    figsize = options.get('figsize', (12, 8))
    title = options.get('title', None)
    filename = options.get('filename', None)
    show = options.get('show', False)
    show_criteria = options.get('show_criteria', None)
    ax = options.get('ax', None)
    fontsize = options.get('fontsize', 12)
    legend_loc = options.get("legend_loc", "upper right")
    norm_flag = options.get('norm_flag', False)
    norm_volume = options.get('norm_volume', 90)
    norm_struct = options.get('norm_struct', 'PTV')

    if struct_names is None:
        struct_names = my_plan.structures.structures_dict['name']
    all_orgs = my_plan.structures.structures_dict['name']
    pres = my_plan.get_prescription()
    max_dose = 0.0
    max_vol = 0.0
    legend_handles = {}
    count = 0

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    if norm_flag:
        norm_factor = pp.Evaluation.get_dose(sol, dose_1d=dose_1d, struct=norm_struct, volume_per=norm_volume) / pres
        dose_1d = dose_1d / norm_factor

    y_min = None
    y_max = None
    all_x = None

    for scenario in scenarios:
        # === Modified color and label assignment ===
        if scenario == 0 or scenario == 'nominal':
            color = 'red'
            label = "Nominal Position"
        elif scenario in IN_SAMPLE_SCENARIOS:
            color = 'blue'
            label = "In-Sample Rigid Shifts"
        elif scenario in OUT_OF_SAMPLE_SCENARIOS:
            color = 'purple'
            label = "Out-of-Sample Rigid Shifts"
        else:
            color = 'gray'
            label = f"Scenario {scenario}"
        # === End of modified section ===

        for i in range(np.size(all_orgs)):
            if all_orgs[i] not in struct_names:
                continue
            if my_plan.structures.get_fraction_of_vol_in_calc_box(all_orgs[i]) == 0:
                print('Skipping Structure {} as it is not within calculation box.'.format(all_orgs[i]))
                continue

            x, y = get_dvh_cloud(sol, struct=all_orgs[i], dose_1d=dose_1d, offset=scenario)

            if dose_scale == 'Absolute(Gy)':
                x_label = 'Dose (Gy)'
                x = x
                max_dose = np.maximum(max_dose, x[-1])
            elif dose_scale == 'Relative(%)':
                x_label = 'Dose ($\%$)'
                x = x / pres * 100
                max_dose = np.maximum(max_dose, x[-1])

            if volume_scale == 'Absolute(cc)':
                y = y * my_plan.structures.get_volume_cc(all_orgs[i]) / 100
                y_label = 'Volume (cc)'
                max_vol = np.maximum(max_vol, y[1] * 100)
            elif volume_scale == 'Relative(%)':
                y_label = 'Volume Fraction ($\%$)'
                max_vol = np.maximum(max_vol, y[0] * 100)

            if all_x is None:
                all_x = np.copy(x)

            all_x_new = np.union1d(all_x, x)
            y_min_interp = np.interp(all_x_new, all_x, y_min) if y_min is not None else np.inf
            y_max_interp = np.interp(all_x_new, all_x, y_max) if y_max is not None else -np.inf
            y_new = np.interp(all_x_new, x, y, left=np.nan, right=np.nan)
            y_min = np.minimum(y_min_interp, np.nan_to_num(y_new, nan=np.inf))
            y_max = np.maximum(y_max_interp, np.nan_to_num(y_new, nan=-np.inf))
            all_x = all_x_new

            # Only show each legend once
            show_label = label if label not in legend_handles else None
            line, = ax.plot(x, 100 * y, linestyle=style, linewidth=width, color=color, alpha=0.3 if scenario != 0 else 1.0, label=show_label)
            if show_label:
                legend_handles[label] = line

    # Reference line at prescription
    y = np.arange(0, 101)
    x = (pres if dose_scale == "Absolute(Gy)" else 100) * np.ones_like(y)
    ax.plot(x, y, color='black', linestyle='--', linewidth=2, label='Prescription')

    ax.set_xlabel(x_label, fontsize=fontsize)
    ax.set_ylabel(y_label, fontsize=fontsize)
    ax.set_xlim(0, options.get("xmax", max_dose * 1.1))
    ax.set_ylim(0, max_vol)

    # Criteria markers
    if show_criteria is not None:
        for s in show_criteria:
            if 'dose_volume' in s['type']:
                x = s['parameters']['dose_gy']
                y = s['constraints']['limit_volume_perc']
                ax.plot(x, y, marker='x', color='red', markersize=20)

    # Legend and grid
    ax.legend(prop={'size': legend_font_size}, loc="upper left")
    ax.grid(visible=True, which='major', color='#666666', linestyle='-')
    ax.minorticks_on()
    plt.grid(visible=True, which='minor', color='#999999', linestyle='--', alpha=0.2)

    if title:
        ax.set_title(title)
    if show:
        plt.show()
    if filename:
        plt.savefig(filename, bbox_inches="tight", dpi=300)

    return ax

## PLOT DVH CLOUDS ##

# Nominal

scenario_list = [0] + IN_SAMPLE_SCENARIOS
scenario_list += OUT_OF_SAMPLE_SCENARIOS  # uncomment to also plot out-of-sample shifts

fig, ax = plt.subplots(figsize=(12,8))
plot_dvh_cloud(my_plan_det, sol=sol_det, dose_1d=None, struct_names=['CTV'], radius = 100, scenarios = scenario_list, style="solid", title="Nominal (CTV)" ,xmax=66, ax=ax)
ax.plot(0.95 * 60, 90, marker='*', color='black', markersize=20, label="Goal CVaR")

ax.set_xlim(right=90)

# Define legend elements manually
legend_elements = [
    Line2D([0], [0], color='black', marker='*', linestyle='None', markersize=15, label='Goal CVaR'),
    Line2D([0], [0], color='red', linestyle='solid',linewidth=3, label='CTV (Nominal Position)'),
    Line2D([0], [0], color='blue', linestyle='solid', linewidth=3, label='CTV (In-Sample Rigid Shifts)'),
    Line2D([0], [0], color='purple', linestyle='solid', linewidth=3, label='CTV (Out-of-Sample Rigid Shifts)'),
    Line2D([0], [0], color='black', linestyle='dashed', linewidth=3, label='Prescription'),
]


ax.legend(handles=legend_elements, loc='lower left', fontsize=22)
ax.set_title("N-SCP", fontsize=22)

ax.set_xlabel("Dose (Gy)", fontsize=18)        
ax.set_ylabel("Volume Fraction (%)", fontsize=18)
ax.tick_params(axis='both', labelsize=18)  

plt.show()

dvh_dir = os.path.join(input_path_dao, 'dvh')
os.makedirs(dvh_dir, exist_ok=True)  # Create the folder if it doesn't exist
plt.savefig(os.path.join(dvh_dir, 'nscp.png'), format='png', dpi=300, bbox_inches='tight')

# Robust

fig, ax = plt.subplots(figsize=(12,8))
plot_dvh_cloud(my_plan_det, sol=sol_so, dose_1d=None, struct_names=['CTV'], radius = 100, scenarios = scenario_list, style="solid", title="Robust (CTV)" ,xmax=66,ax=ax)
ax.plot(0.95 * 60, 90, marker='*', color='black', markersize=20, label="Goal CVaR")

ax.set_xlim(right=90)

# Define legend elements manually
legend_elements = [
    Line2D([0], [0], color='black', marker='*', linestyle='None', markersize=15, label='Goal CVaR'),
    Line2D([0], [0], color='red', linestyle='solid',linewidth=3, label='CTV (Nominal Position)'),
    Line2D([0], [0], color='blue', linestyle='solid', linewidth=3, label='CTV (In-Sample Rigid Shifts)'),
    Line2D([0], [0], color='purple', linestyle='solid', linewidth=3, label='CTV (Out-of-Sample Rigid Shifts)'),
    Line2D([0], [0], color='black', linestyle='dashed', linewidth=3, label='Prescription'),
]


ax.legend(handles=legend_elements, loc='lower left', fontsize=22)
ax.set_title("R-SCP", fontsize=22)

ax.set_xlabel("Dose (Gy)", fontsize=18)        
ax.set_ylabel("Volume Fraction (%)", fontsize=18)
ax.tick_params(axis='both', labelsize=18) 

plt.show()

dvh_dir = os.path.join(input_path_dao, 'dvh')
os.makedirs(dvh_dir, exist_ok=True)  # Create the folder if it doesn't exist
plt.savefig(os.path.join(dvh_dir, 'rscp.png'), format='png', dpi=300, bbox_inches='tight')

# Distributionally Robust

fig, ax = plt.subplots(figsize=(12,8))
plot_dvh_cloud(my_plan_det, sol=sol_dro_05, dose_1d=None, struct_names=['CTV'], radius = 100, scenarios = scenario_list, style="solid", title="Distributionally Robust (CTV)" ,xmax=66,ax=ax)
ax.plot(0.95 * 60, 90, marker='*', color='black', markersize=20, label="Goal CVaR")

ax.set_xlim(right=90)

# Define legend elements manually
legend_elements = [
    Line2D([0], [0], color='black', marker='*', linestyle='None', markersize=15, label='Goal CVaR'),
    Line2D([0], [0], color='red', linestyle='solid',linewidth=3, label='CTV (Nominal Position)'),
    Line2D([0], [0], color='blue', linestyle='solid', linewidth=3, label='CTV (In-Sample Rigid Shifts)'),
    Line2D([0], [0], color='purple', linestyle='solid', linewidth=3, label='CTV (Out-of-Sample Rigid Shifts)'),
    Line2D([0], [0], color='black', linestyle='dashed', linewidth=3, label='Prescription'),
]

ax.legend(handles=legend_elements, loc='lower left', fontsize=22)
ax.set_title("DR-SCP (5%)", fontsize=22)

ax.set_xlabel("Dose (Gy)", fontsize=18)        
ax.set_ylabel("Volume Fraction (%)", fontsize=18)
ax.tick_params(axis='both', labelsize=18) 

plt.show()

dvh_dir = os.path.join(input_path_dao, 'dvh')
os.makedirs(dvh_dir, exist_ok=True)  # Create the folder if it doesn't exist
plt.savefig(os.path.join(dvh_dir, 'drscp05.png'), format='png', dpi=300, bbox_inches='tight')

# PTV-Benchmark

fig, ax = plt.subplots(figsize=(12,8))
plot_dvh_cloud(my_plan_det, sol=sol_det_ptv, dose_1d=None, struct_names=['CTV'], radius = 100, scenarios = scenario_list, style="solid", title="PTV Benchmark (CTV)" ,xmax=66,ax=ax)
ax.plot(0.95 * 60, 90, marker='*', color='black', markersize=20, label="Goal CVaR")

ax.set_xlim(right=90)

# Define legend elements manually
legend_elements = [
    Line2D([0], [0], color='black', marker='*', linestyle='None', markersize=15, label='Goal CVaR'),
    Line2D([0], [0], color='red', linestyle='solid',linewidth=3, label='CTV (Nominal Position)'),
    Line2D([0], [0], color='blue', linestyle='solid', linewidth=3, label='CTV (In-Sample Rigid Shifts)'),
    Line2D([0], [0], color='purple', linestyle='solid', linewidth=3, label='CTV (Out-of-Sample Rigid Shifts)'),
    Line2D([0], [0], color='black', linestyle='dashed', linewidth=3, label='Prescription'),
]


ax.legend(handles=legend_elements, loc='lower left', fontsize=22)
ax.set_title("PTV-Benchmark", fontsize=22)

ax.set_xlabel("Dose (Gy)", fontsize=18)        
ax.set_ylabel("Volume Fraction (%)", fontsize=18)
ax.tick_params(axis='both', labelsize=18) 

plt.show()

dvh_dir = os.path.join(input_path_dao, 'dvh')
os.makedirs(dvh_dir, exist_ok=True)  # Create the folder if it doesn't exist
plt.savefig(os.path.join(dvh_dir, 'ptvbenchmark.png'), format='png', dpi=300, bbox_inches='tight')

## BUILD FUNCTIONS ##

def plot_cvar_table(my_plan, sol, sol_type, dose_1d, struct_names, scenarios, upper_pcnt, lower_pcnt,
                dose_scale = "Absolute(Gy)",
                volume_scale = "Relative(%)", **options):

    if dose_1d is None:
        if 'dose_1d' not in sol:
            dose_1d = sol['inf_matrix'].A @ (sol['optimal_intensity'] * my_plan.get_num_of_fractions())
        else:
            dose_1d = sol['dose_1d']

    if sol is None:
        sol = dict()
        sol['inf_matrix'] = my_plan.inf_matrix  # create temporary solution

    # getting options_fig:
    width = options['width'] if 'width' in options else None
    colors = options['colors'] if 'colors' in options else None
    ax = options['ax'] if 'ax' in options else None
    fontsize = options['fontsize'] if 'fontsize' in options else 12
   
    if width is None:
        width = 3
    if colors is None:
        colors = pp.Visualization.get_colors()
    if struct_names is None:
        struct_names = my_plan.structures.structures_dict['name']
    max_dose = 0.0
    max_vol = 0.0
    all_orgs = my_plan.structures.structures_dict['name']
    pres = my_plan.get_prescription()
    
    upper_var_results = [] 
    lower_var_results = []
    upper_cvar_results = [] 
    lower_cvar_results = []
    for scenario in scenarios:
        for i in range(np.size(all_orgs)):
            if all_orgs[i] not in struct_names:
                continue
            if my_plan.structures.get_fraction_of_vol_in_calc_box(all_orgs[i]) == 0:  # check if the structure is within calc box
                print('Skipping Structure {} as it is not within calculation box.'.format(all_orgs[i]))
                continue
            x, y = get_dvh_cloud(sol, struct=all_orgs[i], dose_1d=dose_1d, offset=scenario)
            
            upper_var = np.percentile(x, upper_pcnt)
            lower_var = np.percentile(x, lower_pcnt)
            upper_cvar = x[x>=upper_var].mean()
            lower_cvar = x[x<=lower_var].mean()
            
            upper_var_results.append(upper_var)
            lower_var_results.append(lower_var)
            upper_cvar_results.append(upper_cvar)
            lower_cvar_results.append(lower_cvar)
    
    
    cvar_df = pd.DataFrame({"scenario":scenarios, 
                            "upper_VaR":upper_var_results,   
                            "upper_CVaR":upper_cvar_results, 
                            "lower_VaR":lower_var_results,
                            "lower_CVaR":lower_cvar_results
                            })
    
    cvar_table = cvar_df
    return cvar_table

def rearrange_df(df):
    df['lower_CVaR_pcnt'] = df['lower_CVaR'] / 60
    df = df[['scenario','lower_CVaR_pcnt']]
    return df

## PRINT METRICS ##

scenario_list = [0] + IN_SAMPLE_SCENARIOS
scenario_list += OUT_OF_SAMPLE_SCENARIOS  # uncomment to also report out-of-sample shifts
det_CVaR = plot_cvar_table(my_plan_det, sol=sol_det, sol_type='Deterministic Model with CVaR', dose_1d=None, struct_names='CTV', scenarios = scenario_list, upper_pcnt = 90, lower_pcnt = 10)
det_CVaR = rearrange_df(det_CVaR)

so_CVaR = plot_cvar_table(my_plan_det, sol=sol_so, sol_type='Deterministic Model with CVaR', dose_1d=None, struct_names='CTV', scenarios = scenario_list, upper_pcnt = 90, lower_pcnt = 10)
so_CVaR = rearrange_df(so_CVaR)

dro02_CVaR = plot_cvar_table(my_plan_det, sol=sol_dro_02, sol_type='Deterministic Model with CVaR', dose_1d=None, struct_names='CTV', scenarios = scenario_list, upper_pcnt = 90, lower_pcnt = 10)
dro02_CVaR = rearrange_df(dro02_CVaR)

dro05_CVaR = plot_cvar_table(my_plan_det, sol=sol_dro_05, sol_type='Deterministic Model with CVaR', dose_1d=None, struct_names='CTV', scenarios = scenario_list, upper_pcnt = 90, lower_pcnt = 10)
dro05_CVaR = rearrange_df(dro05_CVaR)

#dro08_CVaR = plot_cvar_table(my_plan_det, sol=sol_dro_08, sol_type='Deterministic Model with CVaR', dose_1d=None, struct_names='CTV', scenarios = scenario_list, upper_pcnt = 90, lower_pcnt = 10)
#dro08_CVaR = rearrange_df(dro08_CVaR)

ptv_CVaR = plot_cvar_table(my_plan_det, sol=sol_det_ptv, sol_type='Deterministic Model with CVaR', dose_1d=None, struct_names='CTV', scenarios = scenario_list, upper_pcnt = 90, lower_pcnt = 10)
ptv_CVaR = rearrange_df(ptv_CVaR)

cvar_df = pd.DataFrame({
    'Scenario': det_CVaR['scenario'],
    'N-SCP': det_CVaR['lower_CVaR_pcnt'] * 100,
    'R-SCP': so_CVaR['lower_CVaR_pcnt'] * 100,
    'DR-SCP (2%)': dro02_CVaR['lower_CVaR_pcnt'] * 100,
    'DR-SCP (5%)': dro05_CVaR['lower_CVaR_pcnt'] * 100,
    'DR-SCP (8%)': dro08_CVaR['lower_CVaR_pcnt'] * 100,
    'PTV-Benchmark': ptv_CVaR['lower_CVaR_pcnt'] * 100
})

cvar_df = cvar_df.round(2)

import pandas as pd

# Define scenario labels
scenario_labels = {
    0: "Nominal",
    'x-6': "6 mm left (x)",
    'x+6': "6 mm right (x)",
    'y-6': "6 mm left (y)",
    'y+6': "6 mm right (y)",
    'z-6': "6 mm left (z)",
    'z+6': "6 mm right (z)",
    # Out-of-sample -- uncomment once OUT_OF_SAMPLE_SCENARIOS is added to
    # scenario_list above
    #'x-3': "3 mm left (x)", 'x+3': "3 mm right (x)",
    #'y-3': "3 mm left (y)", 'y+3': "3 mm right (y)",
    #'z-3': "3 mm left (z)", 'z+3': "3 mm right (z)",
    'x-9': "9 mm left (x)", 'x+9': "9 mm right (x)",
    'y-9': "9 mm left (y)", 'y+9': "9 mm right (y)",
    'z-9': "9 mm left (z)", 'z+9': "9 mm right (z)",
}

# Create a copy and round values to 1 decimal place
df = cvar_df.copy()
df.iloc[:, 1:] = df.iloc[:, 1:].round(1)

# Start LaTeX table
latex_lines = [
    r"\toprule",
    r"Scenario & N-SCP & R-SCP & DR-SCP (2\%) & DR-SCP (5\%) & DR-SCP (8\%) & PTV-Benchmark \\",
    r"\midrule"
]

# Iterate through each row
for i, row in df.iterrows():
    scenario = row["Scenario"]
    label = scenario_labels[scenario]
    
    # Apply bolding rule: bold if value >= 95.0
    formatted_values = [
        fr"\textbf{{{v:.1f}}}" if v >= 95.0 else f"{v:.1f}"
        for v in row.iloc[1:]
    ]
    
    # Add row to LaTeX table
    latex_line = f"{label} & " + " & ".join(formatted_values) + r" \\"
    
    # Insert midrules
    # NOTE: previously also split after scenario 2 (== old x+6 code) to
    # separate the two in-sample shifts; with 6 in-sample shifts now (x/y/z),
    # this just puts a midrule after the nominal row -- adjust if you want
    # per-axis grouping instead.
    if scenario == 0:
        latex_lines.append(latex_line)
        latex_lines.append(r"\midrule")
    else:
        latex_lines.append(latex_line)

# End LaTeX table
latex_lines.append(r"\bottomrule")

# Output LaTeX code
latex_table = "\n".join(latex_lines)
print(latex_table)
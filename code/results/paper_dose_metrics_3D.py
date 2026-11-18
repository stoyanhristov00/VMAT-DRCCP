import sys
sys.path.append('..')
import portpy.photon as pp
import numpy as np
import os
import pandas as pd
import argparse

## ARGUMENT PARSING ##

parser = argparse.ArgumentParser(description="Generate multi-patient CVaR LaTeX table.")
parser.add_argument("folders", type=str, nargs='+', help="Patient folder paths")
args = parser.parse_args()

patient_folders = args.folders
for folder in patient_folders:
    if not os.path.isdir(folder):
        raise ValueError(f"Provided folder does not exist: {folder}")

## MODEL / SOLUTION REGISTRY ##
# (display column name, sol filename). Order here = column order in every table.
MODEL_SPECS = [
    ('N-SCP',         'sol_SCP_DAO_det_ctv.pkl'),
    ('R-SCP',         'sol_SCP_DAO_r_ctv.pkl'),
    ('DR-SCP (2%)',   'sol_SCP_DAO_dr__radius02_ctv.pkl'),
    ('DR-SCP (5%)',   'sol_SCP_DAO_dr__radius05_ctv.pkl'),
    ('DR-SCP (8%)',   'sol_SCP_DAO_dr__radius08_ctv.pkl'),
    ('PTV-Benchmark', 'sol_SCP_DAO_det_ptv.pkl'),
]

# The det plan is the one used for every patient/model: all solutions share the
# same ct/structs/beams/inf_matrix, and this is the plan file confirmed to have
# every shifted CTV structure (in-sample AND out-of-sample) registered in its
# influence matrix.
PLAN_FILENAME = 'my_plan_SCP_DAO_det_1arcs.pkl'

## SCENARIO DEFINITIONS (structure-based, matches the shifted-structure naming) ##
# label -> pretty row label for the tables. Order here = row order.
#
# Nominal:        no shift, the structure the plan was optimized against.
# In-sample:      +-6mm shifts along each axis -- these are the scenarios the
#                  DR-SCP / R-SCP models were trained/optimized against.
# Out-of-sample:  +-3mm and +-9mm shifts along each axis -- these are *not*
#                  part of the training scenario set and are used purely to
#                  stress-test how each model generalizes to shift magnitudes
#                  it never saw during optimization.
IN_SAMPLE_LABELS = ['x+6', 'x-6', 'y+6', 'y-6', 'z+6', 'z-6']
OUT_OF_SAMPLE_LABELS = [
    'x+3', 'x-3', 'y+3', 'y-3', 'z+3', 'z-3',
    'x+9', 'x-9', 'y+9', 'y-9', 'z+9', 'z-9',
]

SCENARIO_DISPLAY = {'nominal': 'Nominal'}
SCENARIO_DISPLAY.update({lbl: f"6 mm {lbl[1]}{lbl[0]}" for lbl in IN_SAMPLE_LABELS})
SCENARIO_DISPLAY.update({
    lbl: f"{lbl[2]} mm {lbl[1]}{lbl[0]}" for lbl in OUT_OF_SAMPLE_LABELS
})

SCENARIO_LABELS = ['nominal'] + IN_SAMPLE_LABELS + OUT_OF_SAMPLE_LABELS

# scenario labels *after* which to draw a \cmidrule, splitting the table into
# Nominal | In-sample (6mm) | Out-of-sample (3mm & 9mm) blocks.
CMIDRULE_AFTER = {'nominal', IN_SAMPLE_LABELS[-1]}


def scenario_struct_name(base_struct, scenario_label):
    """
    Map (base structure, scenario label) -> actual structure name in inf_matrix,
    matching the naming used when the shifted structures were created
    (e.g. base_struct='CTV', scenario_label='x+6' -> 'CTV_x+6';
          base_struct='CTV', scenario_label='x+3' -> 'CTV_x+3';
          base_struct='CTV', scenario_label='nominal' -> 'CTV').
    """
    if scenario_label == 'nominal':
        return base_struct
    return f'{base_struct}_{scenario_label}'


## SAFE LOADERS ##

def try_load_sol(sol_name, folder):
    """Returns the loaded sol dict, or None (with a printed reason) if unavailable."""
    if not os.path.exists(os.path.join(folder, sol_name)):
        return None
    try:
        return pp.load_optimal_sol(sol_name=sol_name, path=folder)
    except Exception as e:
        print(f"  [skip] failed to load {sol_name} from {folder}: {e}")
        return None


def try_load_plan(folder):
    """
    Loads the deterministic plan (PLAN_FILENAME) for this patient folder. We
    always use this specific plan rather than falling back to whichever plan
    file happens to exist, since different plan pickles are not guaranteed to
    have the same set of shifted CTV structures (in-sample or out-of-sample)
    registered in their influence matrix.
    """
    plan_path = os.path.join(folder, PLAN_FILENAME)
    if not os.path.exists(plan_path):
        raise FileNotFoundError(
            f"No '{PLAN_FILENAME}' found in {folder}. "
            f"Note: pp.save_plan(...) is commented out in the tutorial script by default -- "
            f"you'll need to uncomment and rerun it at least once to produce this plan file."
        )
    return pp.load_plan(plan_name=PLAN_FILENAME, path=folder)


def load_available_models(folder):
    """Returns dict {column_label: sol_dict} for whichever models actually exist in folder."""
    available = {}
    for label, fname in MODEL_SPECS:
        sol = try_load_sol(fname, folder)
        if sol is not None:
            available[label] = sol
        else:
            print(f"  [info] '{label}' not available for {folder} (missing {fname})")
    return available


def get_common_model_columns(all_available):
    """Intersection of model labels present across ALL patient folders, in MODEL_SPECS order."""
    label_order = [label for label, _ in MODEL_SPECS]
    common = set(label_order)
    for avail in all_available:
        common &= set(avail.keys())
    return [label for label in label_order if label in common]


## DVH / METRIC HELPERS ##

def get_dvh_cloud(sol: dict, struct: str, dose_1d: np.ndarray = None, weight_flag: bool = True):
    """
    Get dvh for the given structure name (already fully resolved -- e.g. 'CTV',
    'CTV_x+6', or 'CTV_x+3' -- no scenario-offset arithmetic happens here).

    :param sol: optimal solution dictionary
    :param struct: fully-resolved structure name
    :param dose_1d: dose_1d which is not in solution dictionary
    :param weight_flag: for non uniform voxels weight flag always True
    :return: x, y --> dvh for the struct
    """
    inf_matrix = sol['inf_matrix']
    vox = inf_matrix.get_opt_voxels_idx(struct)
    if len(vox) == 0:
        return np.array([0]), np.array([0])  # bug fix: single 0 avoids interpolation errors
    if dose_1d is None:
        dose_1d = sol['dose_1d']
    org_sort_dose = np.sort(dose_1d[vox])
    sort_ind = np.argsort(dose_1d[vox])
    org_sort_dose = np.append(org_sort_dose, org_sort_dose[-1] + 0.01)
    x = org_sort_dose
    if weight_flag:
        org_weights = inf_matrix.get_opt_voxels_volume_cc(struct)
        org_sort_weights = org_weights[sort_ind]
        sum_weight = np.sum(org_sort_weights)
        frac_vol = inf_matrix.get_fraction_of_vol_in_calc_box(struct)
        y = [frac_vol if frac_vol is not None else 1]
        for j in range(len(org_sort_weights)):
            y.append(y[-1] - (org_sort_weights[j] / sum_weight) * (frac_vol if frac_vol is not None else 1))
    else:
        y = np.ones(len(vox) + 1) - np.arange(0, len(vox) + 1) / len(vox)
    y[-1] = 0
    y = np.array(y)
    return x, y


def mean_dose_metric(sol, struct_name, dose_1d):
    x, _ = get_dvh_cloud(sol, struct=struct_name, dose_1d=dose_1d)
    return x.mean() / 60 * 100


def lower_cvar_metric(sol, struct_name, dose_1d, lower_pcnt=10):
    x, _ = get_dvh_cloud(sol, struct=struct_name, dose_1d=dose_1d)
    lower_var = np.percentile(x, lower_pcnt)
    lower_cvar = x[x <= lower_var].mean()
    return lower_cvar / 60 * 100


def compute_scenario_series(sol, my_plan, base_struct, metric_fn):
    """
    Runs metric_fn(sol, struct_name, dose_1d) for every scenario in SCENARIO_LABELS
    (nominal, in-sample 6mm, out-of-sample 3mm/9mm), resolving each scenario to its
    actual (possibly shifted) structure name.
    Returns a pandas Series indexed by SCENARIO_LABELS; entries are NaN wherever the
    scenario's structure doesn't exist in this plan or has no volume in the calc box.
    """
    dose_1d = sol['inf_matrix'].A @ (sol['optimal_intensity'] * my_plan.get_num_of_fractions())
    all_orgs = my_plan.structures.structures_dict['name']
    values = {}
    for label in SCENARIO_LABELS:
        struct_name = scenario_struct_name(base_struct, label)
        if struct_name not in all_orgs:
            print(f"    [skip] structure '{struct_name}' not in plan; skipping scenario '{label}'")
            values[label] = np.nan
            continue
        if my_plan.structures.get_fraction_of_vol_in_calc_box(struct_name) == 0:
            values[label] = np.nan
            continue
        values[label] = metric_fn(sol, struct_name, dose_1d)
    return pd.Series(values).reindex(SCENARIO_LABELS)


## PER-PATIENT TABLE BUILDERS ##

def compute_patient_cvar_df(folder, model_columns):
    print(f"Loading CVaR data for {folder} ...")
    available = load_available_models(folder)
    my_plan = try_load_plan(folder)
    df = pd.DataFrame({'Scenario': SCENARIO_LABELS})
    for label in model_columns:
        sol = available.get(label)
        if sol is None:
            df[label] = np.nan
            continue
        df[label] = compute_scenario_series(sol, my_plan, 'CTV', lower_cvar_metric).values
    return df.round(1)


def compute_patient_mean_df(folder, model_columns):
    print(f"Loading mean-dose data for {folder} ...")
    available = load_available_models(folder)
    my_plan = try_load_plan(folder)
    df = pd.DataFrame({'Scenario': SCENARIO_LABELS})
    for label in model_columns:
        sol = available.get(label)
        if sol is None:
            df[label] = np.nan
            continue
        df[label] = compute_scenario_series(sol, my_plan, 'CTV', mean_dose_metric).values
    return df.round(1)


def compute_patient_oar_df(folder, model_columns):
    print(f"Loading OAR data for {folder} ...")
    available = load_available_models(folder)
    my_plan = try_load_plan(folder)
    oar_names = ['LUNG_L', 'LUNG_R', 'ESOPHAGUS', 'CORD']
    df = pd.DataFrame({'OAR': oar_names})
    for label in model_columns:
        sol = available.get(label)
        if sol is None:
            df[label] = np.nan
            continue
        dose_1d = sol['inf_matrix'].A @ (sol['optimal_intensity'] * my_plan.get_num_of_fractions())
        vals = []
        for oar in oar_names:
            if my_plan.structures.get_fraction_of_vol_in_calc_box(oar) == 0:
                print(f"    [skip] '{oar}' not within calculation box.")
                vals.append(np.nan)
                continue
            x, _ = get_dvh_cloud(sol, struct=oar, dose_1d=dose_1d)
            vals.append(round(x.mean(), 1))
        df[label] = vals
    return df


## GENERIC LATEX TABLE BUILDER ##

def fmt_val(v, bold_threshold=None):
    if pd.isna(v):
        return '--'
    if bold_threshold is not None and v >= bold_threshold:
        return fr"\textbf{{{v:.1f}}}"
    return f"{v:.1f}"


def build_latex_table(dfs, row_key_col, row_label_map, model_columns, caption, label,
                       cmidrule_after_keys=None, bold_threshold=None):
    """
    dfs: list of per-patient DataFrames, each with columns [row_key_col] + model_columns
    row_label_map: dict mapping each row key -> pretty row label
    """
    cmidrule_after_keys = cmidrule_after_keys or set()
    n_rows = len(dfs[0])
    body_lines = []

    for p_idx, df in enumerate(dfs):
        patient_label = f"P{p_idx + 1}"
        if p_idx > 0:
            body_lines.append(r"\midrule")
        body_lines.append(fr"\multirow{{{n_rows}}}{{*}}{{{patient_label}}}")

        for _, row in df.iterrows():
            key = row[row_key_col]
            label_str = row_label_map.get(key, str(key))
            values = " & ".join(fmt_val(row[c], bold_threshold) for c in model_columns)
            body_lines.append(f"& {label_str} & {values} \\\\")
            if key in cmidrule_after_keys:
                body_lines.append(fr"\cmidrule(lr){{2-{2 + len(model_columns)}}}")

        mrow_idx = next(i for i in range(len(body_lines) - 1, -1, -1)
                        if body_lines[i].startswith(r"\multirow"))
        first_data_idx = mrow_idx + 1
        body_lines[first_data_idx] = body_lines[first_data_idx].replace("&", f"{body_lines[mrow_idx]} &", 1)
        del body_lines[mrow_idx]

    col_spec = 'll' + 'c' * len(model_columns)
    header_models = " & ".join(c.replace('%', r'\%') for c in model_columns)
    row_key_header = 'Scenario' if row_key_col == 'Scenario' else row_key_col

    latex = fr"""\begin{{table}}[htbp]
    \centering
    \resizebox{{\textwidth}}{{!}}{{%
    \begin{{tabular}}{{{col_spec}}}
\toprule
& {row_key_header} & {header_models} \\
\midrule
"""
    latex += "\n".join(body_lines)
    latex += fr"""
\bottomrule
    \end{{tabular}}
    }}
    \caption{{{caption}}}
    \label{{{label}}}
\end{{table}}"""
    return latex


## COLLECT DATA FOR ALL PATIENTS ##

print("Scanning available solutions per patient...")
all_available = [load_available_models(folder) for folder in patient_folders]
model_columns = get_common_model_columns(all_available)

if not model_columns:
    raise RuntimeError(
        "No solution files are available in common across ALL provided patient folders -- "
        "nothing to tabulate. Check the folder paths and filenames in MODEL_SPECS."
    )

print(f"\nUsing model columns (present for every patient folder): {model_columns}\n")

all_patient_cvar_dfs = [compute_patient_cvar_df(f, model_columns) for f in patient_folders]
all_patient_mean_dfs = [compute_patient_mean_df(f, model_columns) for f in patient_folders]
all_patient_oar_dfs = [compute_patient_oar_df(f, model_columns) for f in patient_folders]

## BUILD + PRINT LATEX TABLES ##

cvar_latex = build_latex_table(
    all_patient_cvar_dfs, row_key_col='Scenario', row_label_map=SCENARIO_DISPLAY,
    model_columns=model_columns, cmidrule_after_keys=CMIDRULE_AFTER, bold_threshold=95.0,
    caption=r"The mean dose received by the 10\% least-dosed voxels in the CTV under each "
            r"shift when treated by each model, shown for three patients. Rows are grouped "
            r"into Nominal, In-sample ($\pm$6\,mm, the shifts used during optimization), and "
            r"Out-of-sample ($\pm$3\,mm and $\pm$9\,mm, unseen at optimization time). Bold "
            r"indicates a scenario achieves the desired dose. `--' indicates the model or "
            r"scenario was unavailable.",
    label="tab:cvar-metrics",
)
print(cvar_latex)

mean_latex = build_latex_table(
    all_patient_mean_dfs, row_key_col='Scenario', row_label_map=SCENARIO_DISPLAY,
    model_columns=model_columns, cmidrule_after_keys=CMIDRULE_AFTER, bold_threshold=None,
    caption=r"The mean dose received by CTV voxels under each shift when treated by each "
            r"model, shown for three patients. Rows are grouped into Nominal, In-sample "
            r"($\pm$6\,mm), and Out-of-sample ($\pm$3\,mm and $\pm$9\,mm) scenarios. `--' "
            r"indicates the model or scenario was unavailable.",
    label="tab:mean-dose-metrics",
)
print(mean_latex)

oar_labels = {
    'LUNG_L':    'Left Lung',
    'LUNG_R':    'Right Lung',
    'ESOPHAGUS': 'Oesophagus',
    'CORD':      'Cord',
}
oar_latex = build_latex_table(
    all_patient_oar_dfs, row_key_col='OAR', row_label_map=oar_labels,
    model_columns=model_columns, cmidrule_after_keys=set(), bold_threshold=None,
    caption=r"Mean dose (Gy) received by each OAR when treated by each model, shown for "
            r"three patients. `--' indicates the model was unavailable.",
    label="tab:oar-mean-dose",
)
print(oar_latex)
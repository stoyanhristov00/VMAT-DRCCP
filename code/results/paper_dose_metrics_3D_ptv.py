import sys
sys.path.append('..')
import portpy.photon as pp
import numpy as np
import os
import pandas as pd
import argparse

## ARGUMENT PARSING ##

parser = argparse.ArgumentParser(description="Generate multi-patient PTV nominal-dose LaTeX table.")
parser.add_argument("folders", type=str, nargs='+', help="Patient folder paths")
args = parser.parse_args()

patient_folders = args.folders
for folder in patient_folders:
    if not os.path.isdir(folder):
        raise ValueError(f"Provided folder does not exist: {folder}")

## CONFIG ##

STRUCT = 'PTV'
PRESCRIPTION_GY = 60.0      # metrics are reported as % of prescription
LOWER_PCNT = 10             # bottom-CVaR tail (%)
CVAR_BOLD_THRESHOLD = 95.0  # bold CVaR entries >= this (% of prescription)

MODEL_SPECS = [
    ('N-SCP',         'sol_SCP_DAO_det_ctv.pkl'),
    ('R-SCP',         'sol_SCP_DAO_r_ctv.pkl'),
    ('DR-SCP (2%)',   'sol_SCP_DAO_dr__radius02_ctv.pkl'),
    ('DR-SCP (5%)',   'sol_SCP_DAO_dr__radius05_ctv.pkl'),
    ('DR-SCP (8%)',   'sol_SCP_DAO_dr__radius08_ctv.pkl'),
    ('PTV-Benchmark', 'sol_SCP_DAO_det_ptv.pkl'),
]
PLAN_FILENAME = 'my_plan_SCP_DAO_det_1arcs.pkl'

# metric key -> (row label, bold threshold or None)
METRIC_ROWS = {
    'mean': ('Mean dose', None),
    'cvar': (fr'Lower CVaR$_{{{LOWER_PCNT}\%}}$', CVAR_BOLD_THRESHOLD),
}

## SAFE LOADERS ##

def try_load_sol(sol_name, folder):
    if not os.path.exists(os.path.join(folder, sol_name)):
        return None
    try:
        return pp.load_optimal_sol(sol_name=sol_name, path=folder)
    except Exception as e:
        print(f"  [skip] failed to load {sol_name} from {folder}: {e}")
        return None


def try_load_plan(folder):
    plan_path = os.path.join(folder, PLAN_FILENAME)
    if not os.path.exists(plan_path):
        raise FileNotFoundError(
            f"No '{PLAN_FILENAME}' found in {folder}. "
            f"Note: pp.save_plan(...) is commented out in the tutorial script by default -- "
            f"you'll need to uncomment and rerun it at least once to produce this plan file."
        )
    return pp.load_plan(plan_name=PLAN_FILENAME, path=folder)


def load_available_models(folder):
    available = {}
    for label, fname in MODEL_SPECS:
        sol = try_load_sol(fname, folder)
        if sol is not None:
            available[label] = sol
        else:
            print(f"  [info] '{label}' not available for {folder} (missing {fname})")
    return available


def get_common_model_columns(all_available):
    label_order = [label for label, _ in MODEL_SPECS]
    common = set(label_order)
    for avail in all_available:
        common &= set(avail.keys())
    return [label for label in label_order if label in common]


## DVH / METRIC HELPERS ##

def get_dvh_cloud(sol: dict, struct: str, dose_1d: np.ndarray = None, weight_flag: bool = True):
    inf_matrix = sol['inf_matrix']
    vox = inf_matrix.get_opt_voxels_idx(struct)
    if len(vox) == 0:
        return np.array([0]), np.array([0])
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
    return x.mean() / PRESCRIPTION_GY * 100


def lower_cvar_metric(sol, struct_name, dose_1d, lower_pcnt=LOWER_PCNT):
    x, _ = get_dvh_cloud(sol, struct=struct_name, dose_1d=dose_1d)
    lower_var = np.percentile(x, lower_pcnt)
    return x[x <= lower_var].mean() / PRESCRIPTION_GY * 100


METRIC_FNS = {'mean': mean_dose_metric, 'cvar': lower_cvar_metric}

## PER-PATIENT TABLE BUILDER ##

def compute_patient_ptv_df(folder, model_columns):
    """Rows = metrics (mean, lower CVaR) for STRUCT at nominal; columns = models."""
    print(f"Loading {STRUCT} data for {folder} ...")
    available = load_available_models(folder)
    my_plan = try_load_plan(folder)

    metric_keys = list(METRIC_ROWS)
    df = pd.DataFrame({'Metric': metric_keys})

    struct_ok = (STRUCT in my_plan.structures.structures_dict['name']
                 and my_plan.structures.get_fraction_of_vol_in_calc_box(STRUCT) != 0)
    if not struct_ok:
        print(f"    [skip] '{STRUCT}' missing from plan or outside calculation box.")

    for label in model_columns:
        sol = available.get(label)
        if sol is None or not struct_ok:
            df[label] = np.nan
            continue
        dose_1d = sol['inf_matrix'].A @ (sol['optimal_intensity'] * my_plan.get_num_of_fractions())
        df[label] = [METRIC_FNS[k](sol, STRUCT, dose_1d) for k in metric_keys]
    return df.round(1)

## LATEX TABLE BUILDER ##

def fmt_val(v, bold_threshold=None):
    if pd.isna(v):
        return '--'
    if bold_threshold is not None and v >= bold_threshold:
        return fr"\textbf{{{v:.1f}}}"
    return f"{v:.1f}"


def build_latex_table(dfs, model_columns, caption, label):
    n_rows = len(dfs[0])
    body_lines = []

    for p_idx, df in enumerate(dfs):
        if p_idx > 0:
            body_lines.append(r"\midrule")
        for r_idx, (_, row) in enumerate(df.iterrows()):
            row_label, thresh = METRIC_ROWS[row['Metric']]
            values = " & ".join(fmt_val(row[c], thresh) for c in model_columns)
            patient_cell = fr"\multirow{{{n_rows}}}{{*}}{{P{p_idx + 1}}}" if r_idx == 0 else ""
            body_lines.append(f"{patient_cell} & {row_label} & {values} \\\\")

    col_spec = 'll' + 'c' * len(model_columns)
    header_models = " & ".join(c.replace('%', r'\%') for c in model_columns)

    return fr"""\begin{{table}}[htbp]
    \centering
    \resizebox{{\textwidth}}{{!}}{{%
    \begin{{tabular}}{{{col_spec}}}
\toprule
& Metric & {header_models} \\
\midrule
""" + "\n".join(body_lines) + fr"""
\bottomrule
    \end{{tabular}}
    }}
    \caption{{{caption}}}
    \label{{{label}}}
\end{{table}}"""

## MAIN ##

print("Scanning available solutions per patient...")
all_available = [load_available_models(folder) for folder in patient_folders]
model_columns = get_common_model_columns(all_available)

if not model_columns:
    raise RuntimeError(
        "No solution files are available in common across ALL provided patient folders -- "
        "nothing to tabulate. Check the folder paths and filenames in MODEL_SPECS."
    )
print(f"\nUsing model columns (present for every patient folder): {model_columns}\n")

all_patient_dfs = [compute_patient_ptv_df(f, model_columns) for f in patient_folders]

ptv_latex = build_latex_table(
    all_patient_dfs, model_columns,
    caption=fr"Mean dose and lower CVaR (mean dose of the {LOWER_PCNT}\% least-dosed voxels) "
            fr"in the PTV under the nominal scenario, as a percentage of the {PRESCRIPTION_GY:g}\,Gy "
            r"prescription, for each model. Bold indicates the desired dose is achieved. "
            r"`--' indicates the model or structure was unavailable.",
    label="tab:ptv-nominal",
)
print(ptv_latex)
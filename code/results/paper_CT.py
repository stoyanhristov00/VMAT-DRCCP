import argparse
import os
import pickle
import portpy.photon as pp
import matplotlib.pyplot as plt
 
 
def load_pkl(folder, filename):
    filepath = os.path.join(folder, filename)
    with open(filepath, 'rb') as f:
        return pickle.load(f)
 
 
def viz_ct_dose(folder):
    patient_id = os.path.basename(os.path.normpath(folder))
 
    sol_det_ctv = 'sol_SCP_DAO_det_ctv.pkl'
    sol_det_ptv = 'sol_SCP_DAO_det_ptv.pkl'
    sol_so      = 'sol_SCP_DAO_r_ctv.pkl'
    sol_dr02    = 'sol_SCP_DAO_dr__radius02_ctv.pkl'
    sol_dr05    = 'sol_SCP_DAO_dr__radius05_ctv.pkl'
    sol_dr08    = 'sol_SCP_DAO_dr__radius08_ctv.pkl'
    plan_file   = 'my_plan_SCP_DAO_det_1arcs.pkl'
 
    solution_files = [sol_det_ctv, sol_det_ptv, sol_so, sol_dr02, sol_dr05, sol_dr08]
    structs = ['ESOPHAGUS', 'LUNG_L', 'LUNG_R', 'CORD', 'CTV', 'PTV']

    # Map solution filename -> variable name (used in save path)
    varname_map = {
        sol_det_ctv: 'sol_det_ctv',
        sol_det_ptv: 'sol_det_ptv',
        sol_so:      'sol_so',
        sol_dr02:    'sol_dr02',
        sol_dr05:    'sol_dr05',
        sol_dr08:    'sol_dr08',
    }

    print(f"Loading plan from: {plan_file}")
    my_plan = load_pkl(folder, plan_file)
 
    solutions = {}
    for sol_file in solution_files:
        print(f"Loading solution: {sol_file}")
        solutions[sol_file] = load_pkl(folder, sol_file)
 
    for sol_file, sol in solutions.items():
        plt.rcdefaults()  # reset any lingering global state from previous plot
        fig, ax = plt.subplots(figsize=(8, 8))
 
        ax = pp.Visualization.plot_2d_slice(
        my_plan,
        sol=sol,
        struct_names=structs,
        slice_num=60,
        ax=ax,
        )

        for im in ax.get_images():
            im.set_clim(0, 100)

        ax.set_title('')

        # Modify the legend PortPy already created
        legend = ax.get_legend()
        if legend is not None:
            legend._loc = 4
            legend.set_bbox_to_anchor(None)   # (0,0) for lower-left corner
            #legend.set_loc('lower right')
            for text in legend.get_texts():
                text.set_fontsize(14)

        # Save using variable name
        save_name = f"{patient_id}_ctviz_{varname_map[sol_file]}.png"
        save_path = os.path.join(folder, save_name)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")

        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Visualise CT dose slices for a PortPy patient folder."
    )
    parser.add_argument(
        "folder",
        type=str,
        help=(
            "Path to the patient solution folder, e.g. "
            "/home/.../python_files/some_subfolder/Lung_Patient_6"
        ),
    )
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        raise ValueError(f"Provided folder does not exist: {args.folder}")

    viz_ct_dose(args.folder)


if __name__ == "__main__":
    main()
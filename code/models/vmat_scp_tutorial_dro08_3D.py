import os
import portpy.photon as pp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import copy
import argparse
from scipy import ndimage


def vmat_scp_tutorial(patient):

    # specify the patient data location.
    data_dir = ''
    data = pp.DataExplorer(data_dir=data_dir)
    data.patient_id = patient
    beams_df, structs_df = data.display_patient_metadata(return_beams_df=True, return_structs_df=True)
    ct = pp.CT(data)
    structs = pp.Structures(data)

    # Select beam ids based upon target location
    
    beam_ids = list(np.arange(0, 72)) # benchmark
    beams = pp.Beams(data, beam_ids=beam_ids)
                     
    protocol_name = 'Lung_2Gy_30Fx'
    clinical_criteria = pp.ClinicalCriteria(data, protocol_name=protocol_name)

    protocol_name = 'Lung_2Gy_30Fx_vmat'
    vmat_opt_params = data.load_config_opt_params(protocol_name=protocol_name)
    structs.expand(struct_name='GTV', margin_mm=5, new_struct_name='CTV')

    def shift_structure_mask(structs, struct_name, shift_mm_xyz):
        ind = structs.structures_dict['name'].index(struct_name)
        mask_3d = structs.structures_dict['structure_mask_3d'][ind]

        res_xyz = np.asarray(structs._ct_voxel_resolution_xyz_mm)
        shift_vox_xyz = np.round(np.asarray(shift_mm_xyz) / res_xyz).astype(int)
        shift_vox_zyx = shift_vox_xyz[::-1]

        shifted = ndimage.shift(
            mask_3d.astype(np.uint8), shift=shift_vox_zyx,
            order=0, mode='constant', cval=0
        ).astype(mask_3d.dtype)
        return shifted


    scenarios = {
        'nominal': (0, 0, 0), 
        'x+6': (6, 0, 0), 'x-6': (-6, 0, 0), 'y+6': (0, 6, 0), 'y-6': (0, -6, 0), 'z+6': (0, 0, 6), 'z-6': (0, 0, -6), # in sample
        'x+3': (3, 0, 0), 'x-3': (-3, 0, 0), 'y+3': (0, 3, 0), 'y-3': (0, -3, 0), 'z+3': (0, 0, 3), 'z-3': (0, 0, -3), # oos small
        'x+9': (9, 0, 0), 'x-9': (-9, 0, 0), 'y+9': (0, 9, 0), 'y-9': (0, -9, 0), 'z+9': (0, 0, 9), 'z-9': (0, 0, -9), # oos large
    }

    # add every shifted variant into the SAME structs object, with unique names
    for label, shift_mm in scenarios.items():
        if label == 'nominal':
            continue  # CTV already exist under their normal names
        shifted_mask = shift_structure_mask(structs, 'CTV', shift_mm)
        structs.create_structure(new_struct_name=f'CTV_{label}', mask_3d=shifted_mask)
        
    # build ONCE
    structs.create_opt_structures(opt_params=vmat_opt_params, clinical_criteria=clinical_criteria)
    inf_matrix = pp.InfluenceMatrix(ct=ct, structs=structs, beams=beams)
    arcs_dict = {'arcs': [{'arc_id': "01", "control_point_ids": beam_ids}]}
    arcs = pp.Arcs(arcs_dict=arcs_dict, inf_matrix=inf_matrix)
    my_plan = pp.Plan(ct=ct, structs=structs, beams=beams, inf_matrix=inf_matrix,
                    clinical_criteria=clinical_criteria, arcs=arcs)

    """
    Make edits to weights 
     
    """
    vmat_opt_params = data.load_config_opt_params(protocol_name=protocol_name)
    vmat_opt_params_new = copy.deepcopy(vmat_opt_params)

    # Remove 'RIND_' entries from 'objective_functions'
    vmat_opt_params_new['objective_functions'] = [
        obj_func for obj_func in vmat_opt_params_new['objective_functions']
        if 'structure_name' not in obj_func or not obj_func['structure_name'].startswith("RIND_")
    ]

    # Remove 'RIND_' entries from 'constraints'
    vmat_opt_params_new['constraints'] = [
        constraint for constraint in vmat_opt_params_new['constraints']
        if 'parameters' not in constraint or 
        'structure_name' not in constraint['parameters'] or 
        not constraint['parameters']['structure_name'].startswith("RIND_")
    ]

    # change target to CTV for robustness
    for obj_func in vmat_opt_params_new['objective_functions']:
        if 'structure_name' in obj_func and obj_func['structure_name'] == "PTV":
            obj_func['structure_name'] = "CTV"

    # use equally weighted hyperparams
    for obj_func in vmat_opt_params_new['objective_functions']:
        obj_func['weight'] = 1

    # use lungs only as OARs
    for obj_func in vmat_opt_params_new['objective_functions']:
        if 'structure_name' in obj_func and obj_func['structure_name'] == 'LUNG_R':
            obj_func['weight'] = 0
    for obj_func in vmat_opt_params_new['objective_functions']:
        if 'structure_name' in obj_func and obj_func['structure_name'] == 'LUNG_L':
            obj_func['weight'] = 0

    # remove smoothness 
    for obj_func in vmat_opt_params_new['objective_functions']:
        if 'type' in obj_func and obj_func['type'] == 'smoothness-quadratic':
            obj_func['weight'] = 0

    # remove double cord
    for obj_func in vmat_opt_params_new['objective_functions']:
        if obj_func['type'] == 'linear-overdose' and obj_func['structure_name'] == 'CORD':
            obj_func['weight'] = 0

    vmat_opt_params_new['opt_parameters']['dose_threshold'] = 0.01
    vmat_opt_params_new['opt_parameters']['penalty_type'] = 'linear' 

    print("Printing VMAT opt params new (post-patch)...")
    print(vmat_opt_params_new['opt_parameters'].keys())
    vmat_opt = pp.VmatScpOptimization_dro_3D(my_plan=my_plan,
                                      opt_params=vmat_opt_params_new)
    sol, convergence = vmat_opt.run_sequential_cvx_algo(solver='GUROBI', 
                                                        plan_org="CTV", lower_alpha=0.9, lower_gamma=0.95,
                                                        scenarios=['nominal', 'x+6', 'x-6', 'y+6', 'y-6', 'z+6', 'z-6'],
                                                        p_shifts=[0.55,0.075,0.075,0.075,0.075,0.075,0.075], 
                                                        upper_p = [0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08], lower_p = [-0.08, -0.08, -0.08, -0.08, -0.08,-0.08,-0.08],
                                                        tol=0.2,
                                                        verbose=True)

    # Visualize convergence. The convergence dataframe contains the following columns:
    df = pd.DataFrame(convergence, columns=['outer_iteration', 'inner_iteration', 'step_size_f_b', 'forward_backward', 'intermediate_obj_value', 'actual_obj_value', 'accept'])
    # We can, for example, plot the actual and intermediate objective values against the outer iteration
    df.plot(x='outer_iteration', y=['actual_obj_value', 'intermediate_obj_value'])
    plt.show()

    """
     4) Evaluate and save the plan

    """

    # Evaluate clinical criteria
    pp.Evaluation.display_clinical_criteria(my_plan=my_plan, sol=sol)

    scheme = 'SCP'
    aperture_type = 'DAO'
    new_dir = os.path.join(r'Round2', scheme, aperture_type, data.patient_id)
    os.makedirs(new_dir, exist_ok=True)
    pp.save_optimal_sol(sol, sol_name=f'sol_{scheme}_{aperture_type}_dr__radius08_ctv.pkl', path=new_dir)
    df.to_csv(os.path.join(new_dir, f"convergence_{scheme}_{aperture_type}_dr__radius08_ctv.csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run VMAT SCP tutorial for a given patient")
    
    parser.add_argument(
        "--patient",
        type=str,
        default="Lung_Patient_6",
        help="Patient ID (e.g., Lung_Patient_6, Lung_Patient_7, ...)"
    )

    args = parser.parse_args()

    vmat_scp_tutorial(args.patient)
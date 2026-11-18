# VMAT-DRCCP
Code for our paper "Distributionally Robust Chance Constraints in Radiotherapy Treatment Planning"

Step 1: Install dependencies

>Our models are built on top of [PortPy](https://github.com/PortPy-Project/PortPy). To access the package, please clone this repo and run `pip install -e .`

Step 2: Download data 

>Select any patient from the PortPy [dataset](https://huggingface.co/datasets/PortPy-Project/PortPy_Dataset) and download all the files. Place them in a separate folder. 

Step 3: Run models 

>Navigate to the /code/models folder, where you can update the directory your data is found in and find code that runs eah of our models. For example `python vmat_scp_tutorial_dro05_3D.py --patient Lung_Patient_3` runs the distributionally robust chance constrained model with a 5% ambiguity set on lung patient 3. 

Step 4: Run results

>Navigate to the /code/results folder, where you can find code that takes the output of the model and prints results. For example `python paper_dvh_clouds.py /directory/for/Lung_Patient_3` will build DVH curves for all the scenarios under each of the models. 

Optional: Development 

>If you would like to make changes to the models (objective functions, new constraints, etc) or develop new ones, navigate to the portpy/photon/vmat_scp/ where you will find the source code for each model (the original VMAT from PortPy, as well as our deterministic, stochastic, and distributionally robust models).  

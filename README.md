This project mainly uses the Central Peripheral Distillation (CPD) algorithm to perform data distillation on a system of hydrogen undergoing a liquid-liquid phase transition at 1000K.

Run `"pip install -r requirements.txt"` to configure the environment.

The raw data is stored in `./data/raw_data`. `training.xyz` is the training set containing 575 structures used for distillation, and `validation.xyz` is the test set containing 95 structures used for test during training.

The data after being processed by the model descriptors is saved in `./data/embedded_data`. We used the MACE and SchNet models as descriptors.

Modify the parameters in `./method/PCA/PCA.py` and run it to obtain the results after applying PCA to the embedded data.
Modify the parameters in `./method/CPD_try.py` and run it to find a better radius value by trying different values.
Using the obtained radius value, modify and run `./method/CPD.py` to get the indices of the distilled data.
Run `./method/idx2xyz.py` to obtain the distilled training set using the indices and the full training set.


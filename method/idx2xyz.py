import os
import numpy as np
from ase.io import read, write

xyz_path = './data/raw_data/training.xyz'
descriptor_type = "MACE" # Can be replaced with "SchNet" or other descriptors
target_samples = 200
tag = f'{descriptor_type}_pca_w_{target_samples}'

# Directly specify the file paths
npy_path = f"./results/{tag}/selected_indices.npy"
output_path = f"./results/{tag}/{tag}.xyz"

# Ensure the output directory exists
os.makedirs(os.path.dirname(output_path), exist_ok=True)

print(f"Using index file: {npy_path}")

# Read all structures
print("Reading all structures...")
all_structures = read(xyz_path, index=':')
print(f"Read a total of {len(all_structures)} structures")

# Read indices
print(f"Reading index file: {npy_path}")
indices = np.load(npy_path)

print(f"Read {len(indices)} indices")
print(f"Index range: {np.min(indices)} - {np.max(indices)}")

indices = indices.tolist()

# Select specified structures
print("Extracting selected structures...")
selected_structures = [all_structures[i] for i in indices]

# Write to a new xyz file
print(f"Saving to: {output_path}")
write(output_path, selected_structures, format='extxyz')
print(f"Saved {len(selected_structures)} structures to file: {output_path}")

# Output some statistics
print(f"Selection ratio: {len(selected_structures)}/{len(all_structures)} = {len(selected_structures)/len(all_structures):.1%}")
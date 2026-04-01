import numpy as np
import os
from sklearn.neighbors import NearestNeighbors
import torch

# =================== Configuration Parameters ===================
target_samples = 50
descriptor_type = "MACE" # Can be replaced with "SchNet" or other descriptors
OUTPUT_PATH = f'./results/{descriptor_type}_pca_w_{target_samples}/selected_indices.npy'
RADIUS = 4.6

# Create output directory
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# Load PCA-processed data
pca_data_path = f'./method/PCA/{descriptor_type}_pca_results.pt'
pca_data_raw = torch.load(pca_data_path, weights_only=False)

# Handle data format
if isinstance(pca_data_raw, dict):
    print(f"Data is in dictionary format, keys: {list(pca_data_raw.keys())}")
    possible_keys = ['pca_data', 'data', 'features', 'transformed_data', 'X_pca', 'pca_features']
    pca_data = None
    
    for key in possible_keys:
        if key in pca_data_raw:
            data_candidate = pca_data_raw[key]
            if isinstance(data_candidate, torch.Tensor):
                pca_data = data_candidate.cpu().numpy()
                print(f"Loading PCA data using key '{key}'")
                break
            elif isinstance(data_candidate, np.ndarray):
                pca_data = data_candidate
                print(f"Loading PCA data using key '{key}'")
                break
    
    if pca_data is None:
        for key, value in pca_data_raw.items():
            if isinstance(value, (torch.Tensor, np.ndarray)) and len(value.shape) >= 2:
                if isinstance(value, torch.Tensor):
                    pca_data = value.cpu().numpy()
                else:
                    pca_data = value
                print(f"Loading PCA data using key '{key}'")
                break
elif isinstance(pca_data_raw, torch.Tensor):
    pca_data = pca_data_raw.cpu().numpy()
else:
    pca_data = np.array(pca_data_raw)

print(f"PCA data shape: {pca_data.shape}")

def compute_local_density(data, radius):
    """Compute the number of neighbors for each point within a given radius"""
    print(f"Computing local density with radius={radius}...")
    nbrs = NearestNeighbors(radius=radius, algorithm='ball_tree').fit(data)
    distances, indices = nbrs.radius_neighbors(data)
    densities = np.array([len(neighbors) - 1 for neighbors in indices])
    return densities

def create_density_based_w_sampling(densities, sparsity_ratio=0.2, density_ratio=0.2):
    """Create W-shaped sampling weights based on local density"""
    n_samples = len(densities)
    sorted_indices = np.argsort(densities)
    
    sparse_boundary = int(n_samples * sparsity_ratio)
    dense_boundary = int(n_samples * (1 - density_ratio))
    
    weights = np.full(n_samples, 0.01)
    high_weight = 100.0
    
    sparse_indices = sorted_indices[:sparse_boundary]
    weights[sparse_indices] = high_weight
    
    dense_indices = sorted_indices[dense_boundary:]
    weights[dense_indices] = high_weight
    
    return weights, sorted_indices, sparse_boundary, dense_boundary

# Compute local density
local_densities = compute_local_density(pca_data, radius=RADIUS)

print(f"\n=== Local Density Statistics ===")
print(f"Density range: {np.min(local_densities)} - {np.max(local_densities)}")
print(f"Mean density: {np.mean(local_densities):.2f}")

# Create W-shaped sampling weights
w_weights, sorted_density_indices, sparse_boundary, dense_boundary = create_density_based_w_sampling(
    local_densities, sparsity_ratio=0.2, density_ratio=0.2
)

# Perform weighted sampling
sampling_probabilities = w_weights / np.sum(w_weights)
np.random.seed(42)
selected_indices = np.random.choice(
    len(pca_data), 
    size=target_samples, 
    replace=False, 
    p=sampling_probabilities
)

# Save results
np.save(OUTPUT_PATH, selected_indices)
print(f"\n=== Save Results ===")
print(f"Selected indices saved to: {OUTPUT_PATH}")
print(f"Number of saved indices: {len(selected_indices)}")
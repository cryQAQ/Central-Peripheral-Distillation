import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
import torch

# Load PCA-processed data
descriptor_type = "MACE" # Can be replaced with "SchNet" or other descriptors
pca_data_path = f'./method/PCA/{descriptor_type}_pca_results.pt'
pca_data_raw = torch.load(pca_data_path, weights_only=False)

# Handle different data formats
if isinstance(pca_data_raw, torch.Tensor):
    pca_data = pca_data_raw.cpu().numpy()
elif isinstance(pca_data_raw, list):
    if len(pca_data_raw) > 0 and isinstance(pca_data_raw[0], torch.Tensor):
        pca_data = np.array([item.cpu().numpy() if item.is_cuda else item.numpy() for item in pca_data_raw])
    else:
        pca_data = np.array(pca_data_raw)
elif isinstance(pca_data_raw, np.ndarray):
    pca_data = pca_data_raw
elif isinstance(pca_data_raw, dict):
    print(f"Dictionary keys: {list(pca_data_raw.keys())}")
    
    # Try common key names
    possible_keys = ['pca_data', 'data', 'features', 'transformed_data', 'X_pca', 'pca_features']
    pca_data = None
    
    for key in possible_keys:
        if key in pca_data_raw:
            data_candidate = pca_data_raw[key]
            if isinstance(data_candidate, torch.Tensor):
                pca_data = data_candidate.cpu().numpy()
                break
            elif isinstance(data_candidate, np.ndarray):
                pca_data = data_candidate
                break
    
    # If no matching key is found, use the first 2D array
    if pca_data is None:
        for key, value in pca_data_raw.items():
            if isinstance(value, (torch.Tensor, np.ndarray)) and len(value.shape) >= 2:
                if isinstance(value, torch.Tensor):
                    pca_data = value.cpu().numpy()
                else:
                    pca_data = value
                break
else:
    pca_data = np.array(pca_data_raw)

print(f"PCA data shape: {pca_data.shape}")

def compute_local_density(data, radius):
    """Compute the number of neighbors for each point within a given radius"""
    nbrs = NearestNeighbors(radius=radius, algorithm='ball_tree').fit(data)
    distances, indices = nbrs.radius_neighbors(data)
    return np.array([len(neighbors) - 1 for neighbors in indices])

def evaluate_discrimination_quality(densities):
    """Evaluate the quality of discrimination of the density distribution"""
    sorted_densities = np.sort(densities)
    n = len(densities)
    
    # Calculate thresholds for sparse and dense regions (20th percentile)
    sparse_threshold = np.percentile(densities, 20)
    dense_threshold = np.percentile(densities, 80)
    
    # Interval separation
    gap = dense_threshold - sparse_threshold
    total_range = np.max(densities) - np.min(densities)
    separation_score = gap / total_range if total_range > 0 else 0
    
    # Distribution variance score
    cv = np.std(densities) / np.mean(densities) if np.mean(densities) > 0 else 0
    variance_score = min(cv / 2.0, 1.0)
    
    # Zero density penalty
    zero_ratio = np.sum(densities == 0) / n
    zero_penalty = max(0, 1 - zero_ratio * 5)
    
    # Comprehensive score
    discrimination_score = separation_score * 0.5 + variance_score * 0.3 + zero_penalty * 0.2
    
    return {
        'discrimination_score': discrimination_score,
        'sparse_threshold': sparse_threshold,
        'dense_threshold': dense_threshold,
        'zero_ratio': zero_ratio,
        'cv': cv
    }

# Test a larger range of radius values - extended to 0.5-5.0, step 0.1
radius_list = np.arange(0.5, 5.1, 0.1)
print("\nAnalyzing the effect of different radii (extended range)...")

best_radius = None
best_score = 0
results = {}

print(f"{'Radius':<8} {'Min':<6} {'Max':<6} {'Mean':<8} {'Zero':<8} {'Score':<8}")
print("-" * 52)

for radius in radius_list:
    densities = compute_local_density(pca_data, radius)
    disc_info = evaluate_discrimination_quality(densities)
    
    results[radius] = {'densities': densities, 'disc_info': disc_info}
    
    if disc_info['discrimination_score'] > best_score:
        best_score = disc_info['discrimination_score']
        best_radius = radius
    
    print(f"{radius:<8.1f} {np.min(densities):<6d} {np.max(densities):<6d} "
          f"{np.mean(densities):<8.1f} {np.sum(densities == 0):<8d} "
          f"{disc_info['discrimination_score']:<8.3f}")

print(f"\nRecommended radius: {best_radius:.1f} (Comprehensive discrimination score: {best_score:.3f})")

# Detailed analysis of the recommended radius
best_densities = results[best_radius]['densities']
best_disc = results[best_radius]['disc_info']

print(f"\nDetailed analysis for recommended radius {best_radius:.1f}:")
print(f"Density range: {np.min(best_densities)} - {np.max(best_densities)}")
print(f"Sparse threshold: {best_disc['sparse_threshold']:.1f}")
print(f"Dense threshold: {best_disc['dense_threshold']:.1f}")
print(f"Number of zero density points: {np.sum(best_densities == 0)} ({best_disc['zero_ratio']*100:.1f}%)")

# Display the top 10 best radius scores
print(f"\nTop 10 best radius scores:")
sorted_results = sorted(results.items(), key=lambda x: x[1]['disc_info']['discrimination_score'], reverse=True)
for i, (radius, result) in enumerate(sorted_results[:10]):
    score = result['disc_info']['discrimination_score']
    zero_count = np.sum(result['densities'] == 0)
    print(f"{i+1:2d}. Radius {radius:.1f}: Score {score:.3f}, Zero density points {zero_count}")

# Visualize the results
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

# 1. Density distribution histogram
ax1.hist(best_densities, bins=30, alpha=0.7, edgecolor='black')
ax1.axvline(best_disc['sparse_threshold'], color='red', linestyle='--', 
           label=f'Sparse threshold ({best_disc["sparse_threshold"]:.1f})')
ax1.axvline(best_disc['dense_threshold'], color='blue', linestyle='--', 
           label=f'Dense threshold ({best_disc["dense_threshold"]:.1f})')
ax1.set_xlabel('Local Density')
ax1.set_ylabel('Frequency')
ax1.set_title(f'Best Radius = {best_radius:.1f}')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Visualization in PCA space
if pca_data.shape[1] >= 2:
    scatter = ax2.scatter(pca_data[:, 0], pca_data[:, 1], c=best_densities, 
                         cmap='viridis', alpha=0.6, s=10)
    plt.colorbar(scatter, ax=ax2, label='Local Density')
    ax2.set_xlabel('PC1')
    ax2.set_ylabel('PC2')
    ax2.set_title(f'Local Density in PC Space (r={best_radius:.1f})')

# 3. Radius vs. score curve
radii = list(results.keys())
scores = [results[r]['disc_info']['discrimination_score'] for r in radii]
ax3.plot(radii, scores, 'b-', linewidth=2)
ax3.axvline(best_radius, color='red', linestyle='--', alpha=0.7, label=f'Best r={best_radius:.1f}')
ax3.set_xlabel('Radius')
ax3.set_ylabel('Discrimination Score')
ax3.set_title('Radius vs Discrimination Score')
ax3.grid(True, alpha=0.3)
ax3.legend()

# 4. Number of zero density points vs. radius
zero_counts = [np.sum(results[r]['densities'] == 0) for r in radii]
ax4.plot(radii, zero_counts, 'g-', linewidth=2)
ax4.axvline(best_radius, color='red', linestyle='--', alpha=0.7, label=f'Best r={best_radius:.1f}')
ax4.set_xlabel('Radius')
ax4.set_ylabel('Number of Zero Density Points')
ax4.set_title('Zero Density Points vs Radius')
ax4.grid(True, alpha=0.3)
ax4.legend()

plt.tight_layout()
plt.show()

print(f"\nBest radius {best_radius:.1f} is suitable for W-shaped sampling to distinguish between sparse and dense regions")
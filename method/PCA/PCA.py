import torch
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from PCA_tool import PrincipalComponentAnalysis

descriptor_type = "SchNet" # Can be replaced with "MACE" or other descriptor types, adjust input data path and processing accordingly
print(f"Processing descriptor type: {descriptor_type}")

print("Loading " + descriptor_type + " descriptor data...")
descriptor_data = np.load('./data/embedded_data/' + descriptor_type + '_descriptor_result.npy')
print(f"Original data shape: {descriptor_data.shape}")

print("Flattening data...")
features = descriptor_data.reshape(descriptor_data.shape[0], -1)
print(f"Shape of flattened feature matrix: {features.shape}")

print("Standardizing data...")
scaler = StandardScaler()
normalized_features = scaler.fit_transform(features)
print(f"Shape of normalized feature matrix: {normalized_features.shape}")

print("Performing PCA analysis...")
pca = PrincipalComponentAnalysis(weighting_PCs=True)
pca.fit(normalized_features)

pca_features = pca.transform(normalized_features)
print(f"Shape of feature matrix after PCA transformation: {pca_features.shape}")

print("\n=== PCA Analysis Results ===")
print(f"Original feature dimension: {normalized_features.shape[1]}")
print(f"Number of selected principal components: {pca_features.shape[1]}")
print(f"Explained variance ratio of the first 5 principal components: {pca.pca.explained_variance_ratio_[:5]}")
print(f"Total explained variance ratio: {np.sum(pca.pca.explained_variance_ratio_[:pca_features.shape[1]]):.4f}")

# Save PCA results
output_dir = './method/PCA/'
os.makedirs(output_dir, exist_ok=True)

# Save as PyTorch format
output_path = os.path.join(output_dir, descriptor_type + '_pca_results.pt')
torch.save({
    'pca_features': torch.from_numpy(pca_features),
    'explained_variance_ratio': pca.pca.explained_variance_ratio_[:pca_features.shape[1]],
    'n_components': pca_features.shape[1],
    'original_shape': features.shape,
    'scaler': scaler
}, output_path)

print(f"\nPCA results have been saved to:")
print(f"  - PyTorch format: {output_path}")

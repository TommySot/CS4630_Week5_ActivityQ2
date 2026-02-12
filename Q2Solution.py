import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 1. Dataset Preparation
# Data points provided in the prompt
data = np.array([
    [4, 21], [5, 19], [10, 24], [4, 17], [3, 16],
    [11, 25], [14, 24], [6, 22], [10, 21], [12, 21]
])

# 2. Elbow Method Implementation
inertias = []
k_range = range(1, 11) # Range 1 to 10 as per prompt

for k in k_range:
    # We use random_state=42 for reproducibility
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(data)
    inertias.append(kmeans.inertia_)

# 3. Plotting the Elbow Curve (For Slide 5)
plt.figure(figsize=(8, 4))
plt.plot(k_range, inertias, 'bo-')
plt.title('Elbow Method For Optimal k')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia (Sum of Squared Distances)')
plt.xticks(k_range)
plt.grid(True)
plt.show()

# 4. Final Clustering with Best K (Likely K=2 based on data)
best_k = 2
kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
y_kmeans = kmeans_final.fit_predict(data)

# 5. Plotting the Final Clusters (For Slide 6)
plt.figure(figsize=(8, 6))
# Plot points, colored by cluster
plt.scatter(data[:, 0], data[:, 1], c=y_kmeans, s=100, cmap='viridis', label='Data Points')
# Plot centroids
plt.scatter(kmeans_final.cluster_centers_[:, 0], kmeans_final.cluster_centers_[:, 1],
            s=300, c='red', marker='X', label='Centroids')
plt.title(f'K-Means Clustering Results (K={best_k})')
plt.xlabel('Feature 1 (x)')
plt.ylabel('Feature 2 (y)')
plt.legend()
plt.grid(True)
plt.show()
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import MeanShift, estimate_bandwidth
from itertools import cycle

try:
    X = np.loadtxt('data_clustering.txt', delimiter=',')
except FileNotFoundError:
    from sklearn.datasets import make_blobs
    X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)

bandwidth_X = estimate_bandwidth(X, quantile=0.1, n_samples=len(X))

meanshift_model = MeanShift(bandwidth=bandwidth_X, bin_seeding=True)
meanshift_model.fit(X)

cluster_centers = meanshift_model.cluster_centers_
labels = meanshift_model.labels_
num_clusters = len(np.unique(labels))

print(cluster_centers)
print(num_clusters)

plt.figure(figsize=(10, 6))
markers = cycle('o*xvs')

for i, marker in zip(range(num_clusters), markers):
    plt.scatter(X[labels == i, 0], X[labels == i, 1], marker=marker, color='black', s=30)
    cluster_center = cluster_centers[i]
    plt.plot(cluster_center[0], cluster_center[1], marker='o', 
             markerfacecolor='red', markeredgecolor='black', 
             markersize=15)

plt.title(f'Mean Shift Clustering (Clusters: {num_clusters})')
plt.show()
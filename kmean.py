import numpy as np
import matplotlib.pyplot as plt

# 1. Generate Virtual Points
np.random.seed(42)

points1 = np.random.randn(50, 2) + [2, 2]
points2 = np.random.randn(50, 2) + [7, 7]
points3 = np.random.randn(50, 2) + [2, 7]

X = np.vstack((points1, points2, points3))

# 2. Initialize K-Means
K = 3

random_indices = np.random.choice(len(X), K, replace=False)
centroids = X[random_indices]

# 3. Apply K-Means Algorithm
for iteration in range(100):

    # Calculate distances
    distances = np.linalg.norm(
        X[:, np.newaxis] - centroids,
        axis=2
    )

    # Assign points to nearest centroid
    labels = np.argmin(distances, axis=1)

    # Update centroids
    new_centroids = np.array([
        X[labels == i].mean(axis=0)
        for i in range(K)
    ])

    # Check convergence
    if np.allclose(centroids, new_centroids):
        break

    centroids = new_centroids

# 4. Visualize Results
for i in range(K):
    plt.scatter(
        X[labels == i, 0],
        X[labels == i, 1],
        label=f'Cluster {i+1}'
    )

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    color='red',
    marker='X',
    s=200,
    label='Centroids'
)

plt.title('K-Means Clustering')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True)
plt.show()

print("K-Means completed successfully!")
print("Number of clusters:", K)
print("Number of iterations:", iteration + 1)
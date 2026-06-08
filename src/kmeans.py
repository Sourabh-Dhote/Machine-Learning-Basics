from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)

model = KMeans(n_clusters=4, random_state=42, n_init=10)
labels = model.fit_predict(X)

print("Silhouette Score:", silhouette_score(X, labels))

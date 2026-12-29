from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import kruskal
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

K = 3  # number of clusters
NAMES = {1: "Low-cost", 2: "Expensive", 3: "Very expensive"}
COLORS = {1: "#2a9d8f", 2: "#e9a23b", 3: "#c8443c"}


def order_by_price(labels, Z):
    """Renumber the clusters 1, 2, 3... from the cheapest to the most expensive."""
    means = pd.Series(Z.mean(axis=1)).groupby(labels).mean().sort_values()
    new_number = {old: i + 1 for i, old in enumerate(means.index)}
    return np.array([new_number[c] for c in labels])


# Load the data and standardise it
df = pd.read_csv(ROOT / "data" / "cities_clean.csv")
X = df.drop(columns=["city", "country", "salary"])
Z = StandardScaler().fit_transform(X)
print("Cities and variables used:", Z.shape)

# Hierarchical clustering (Ward method)
H = linkage(Z, method="ward")
print("Cophenetic correlation:", round(cophenet(H, pdist(Z))[0], 3))

# Compare different numbers of clusters
rows = []
for k in range(2, 9):
    ward_k = fcluster(H, k, criterion="maxclust")
    km_k = KMeans(n_clusters=k, n_init=20, random_state=42).fit(Z)
    rows.append({
        "k": k,
        "inertia": km_k.inertia_,
        "silhouette_ward": silhouette_score(Z, ward_k),
        "silhouette_kmeans": silhouette_score(Z, km_k.labels_),
    })
scores = pd.DataFrame(rows).set_index("k").round(3)
scores.to_csv(OUT / "cluster_number_scores.csv")
print("\nScores for each number of clusters:\n", scores)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(scores.index, scores["inertia"], marker="o")
ax[0].set(title="Elbow method (K-means)", xlabel="Number of clusters", ylabel="Inertia")
ax[1].plot(scores.index, scores["silhouette_ward"], marker="o", label="Ward")
ax[1].plot(scores.index, scores["silhouette_kmeans"], marker="s", label="K-means")
ax[1].set(title="Average silhouette", xlabel="Number of clusters", ylabel="Silhouette")
ax[1].legend()
for a in ax:
    a.axvline(K, color="grey", linestyle="--", linewidth=1)
fig.tight_layout()
fig.savefig(OUT / "cluster_number.png", dpi=150)
plt.close(fig)

# Dendrogram, cut at K clusters
cut = (H[-K, 2] + H[-K + 1, 2]) / 2
fig, ax = plt.subplots(figsize=(18, 7))
dendrogram(H, labels=df["city"].tolist(), color_threshold=cut,
           above_threshold_color="grey", leaf_rotation=90, leaf_font_size=8, ax=ax)
ax.axhline(cut, color="black", linestyle="--", linewidth=1, label=f"Cut: {K} clusters")
ax.set(title="Ward dendrogram of European cities", ylabel="Ward distance")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "dendrogram.png", dpi=150)
plt.close(fig)

# Final clusters with both methods
df["ward"] = order_by_price(fcluster(H, K, criterion="maxclust"), Z)
kmeans = KMeans(n_clusters=K, n_init=20, random_state=42).fit(Z)
df["kmeans"] = order_by_price(kmeans.labels_, Z)
df["cluster_name"] = df["ward"].map(NAMES)

print("\nWard (rows) vs K-means (columns):\n", pd.crosstab(df["ward"], df["kmeans"]))
print("Adjusted Rand index:", round(adjusted_rand_score(df["ward"], df["kmeans"]), 3))
print("Cities placed differently:",
      df.loc[df["ward"] != df["kmeans"], "city"].tolist())
df[["city", "country", "ward", "kmeans", "cluster_name"]].to_csv(
    OUT / "city_clusters.csv", index=False)

# Silhouette of each city
df["silhouette"] = silhouette_samples(Z, df["ward"])
print("\nAverage silhouette per cluster:\n", df.groupby("ward")["silhouette"].mean().round(3))
print("Cities with negative silhouette:", df.loc[df["silhouette"] < 0, "city"].tolist())

# Salary was not used in the clustering, so this is an independent check
stat, p = kruskal(*[df.loc[df["ward"] == c, "salary"] for c in range(1, K + 1)])
print(f"\nKruskal-Wallis for salary: H = {stat:.1f}, p = {p:.2g}")

# Profile of each cluster
profile = df.groupby("ward")[list(X.columns) + ["salary"]].mean().round(2)
profile.insert(0, "cities", df["ward"].value_counts().sort_index())
profile.index = [NAMES[c] for c in profile.index]
profile.T.to_csv(OUT / "cluster_profile.csv")
print("\nAverage values per cluster:\n", profile.T)

z_means = pd.DataFrame(Z, columns=X.columns).groupby(df["ward"]).mean()
z_means.index = [NAMES[c] for c in z_means.index]
fig, ax = plt.subplots(figsize=(8, 7))
sns.heatmap(z_means.T, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
ax.set(title="Cluster profile (standardised averages, 0 = European average)", ylabel="")
fig.tight_layout()
fig.savefig(OUT / "cluster_profile.png", dpi=150)
plt.close(fig)

# Clusters on the first two principal components
pca = PCA(n_components=2).fit(Z)
points = pca.transform(Z)
if np.corrcoef(points[:, 0], Z.mean(axis=1))[0, 1] < 0:
    points[:, 0] *= -1  # the sign of a component is arbitrary: right = expensive
share = pca.explained_variance_ratio_ * 100

fig, ax = plt.subplots(figsize=(12, 8))
for c in range(1, K + 1):
    mask = (df["ward"] == c).to_numpy()
    ax.scatter(points[mask, 0], points[mask, 1], color=COLORS[c],
               label=f"{NAMES[c]} ({mask.sum()} cities)")
for (x, y), city in zip(points, df["city"]):
    ax.annotate(city, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set(title="City clusters on the first two principal components",
       xlabel=f"PC1 ({share[0]:.1f}% of variance)",
       ylabel=f"PC2 ({share[1]:.1f}% of variance)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "clusters_pca.png", dpi=150)
plt.close(fig)

print("\nCharts and tables saved in output/")

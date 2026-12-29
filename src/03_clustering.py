from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"

K = 5  # number of clusters
NAMES = {1: "Low-cost", 2: "Medium", 3: "Expensive",
         4: "High transport and utilities", 5: "Very expensive"}
COLORS = {1: "#2a9d8f", 2: "#4a7fb5", 3: "#e9a23b", 4: "#8e5ea2", 5: "#c8443c"}

# Load the clean data and the PCA scores (created by 02_pca.py)
df = pd.read_csv(ROOT / "data" / "cities_clean.csv")
variables = list(df.columns[2:])
scores = pd.read_csv(ROOT / "data" / "pca_scores.csv")
df = df.merge(scores, on=["city", "country"])
C = df[["PC1", "PC2"]].to_numpy()
print("Cities and components used:", C.shape)


def order_by_price(labels):
    """Renumber the clusters 1, 2, 3... from the lowest to the highest PC1."""
    means = df["PC1"].groupby(labels).mean().sort_values()
    new_number = {old: i + 1 for i, old in enumerate(means.index)}
    return [new_number[c] for c in labels]


# Hierarchical clustering (Ward method)
H = linkage(C, method="ward")

# Compare different numbers of clusters
rows = []
for k in range(2, 9):
    ward_k = fcluster(H, k, criterion="maxclust")
    km_k = KMeans(n_clusters=k, n_init=20, random_state=42).fit(C)
    rows.append({
        "k": k,
        "inertia": km_k.inertia_,
        "silhouette_ward": silhouette_score(C, ward_k),
        "silhouette_kmeans": silhouette_score(C, km_k.labels_),
        "rand_index": adjusted_rand_score(ward_k, km_k.labels_),
    })
table = pd.DataFrame(rows).set_index("k").round(3)
table.to_csv(OUT / "cluster_number_scores.csv")
print("\nScores for each number of clusters:\n", table)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(table.index, table["inertia"], marker="o")
ax[0].set(title="Elbow method (K-means)", xlabel="Number of clusters", ylabel="Inertia")
ax[1].plot(table.index, table["silhouette_ward"], marker="o", label="Ward")
ax[1].plot(table.index, table["silhouette_kmeans"], marker="s", label="K-means")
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
df["ward"] = order_by_price(fcluster(H, K, criterion="maxclust"))
df["kmeans"] = order_by_price(
    KMeans(n_clusters=K, n_init=20, random_state=42).fit(C).labels_)
df["cluster_name"] = df["ward"].map(NAMES)
print("\nWard (rows) vs K-means (columns):\n", pd.crosstab(df["ward"], df["kmeans"]))
print("Adjusted Rand index:", round(adjusted_rand_score(df["ward"], df["kmeans"]), 3))
df[["city", "country", "ward", "kmeans", "cluster_name"]].to_csv(
    OUT / "city_clusters.csv", index=False)

# Profile of each cluster, using the original prices
profile = df.groupby("ward")[variables].mean().round(2)
profile.insert(0, "cities", df["ward"].value_counts().sort_index())
profile.index = [NAMES[c] for c in profile.index]
profile.T.to_csv(OUT / "cluster_profile.csv")
print("\nAverage values per cluster:\n", profile.T.to_string())

Z = (df[variables] - df[variables].mean()) / df[variables].std(ddof=0)
z_means = Z.groupby(df["ward"]).mean()
z_means.index = [NAMES[c] for c in z_means.index]
fig, ax = plt.subplots(figsize=(8, 7))
sns.heatmap(z_means.T, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
ax.set(title="Cluster profile (0 = average of all cities)", ylabel="")
fig.tight_layout()
fig.savefig(OUT / "cluster_profile.png", dpi=150)
plt.close(fig)

# Map of the clusters on the two components
fig, ax = plt.subplots(figsize=(12, 8))
for c in range(1, K + 1):
    group = df[df["ward"] == c]
    ax.scatter(group["PC1"], group["PC2"], color=COLORS[c],
               label=f"{NAMES[c]} ({len(group)} cities)")
for city, x, y in zip(df["city"], df["PC1"], df["PC2"]):
    ax.annotate(city, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set(title="City clusters on the two principal components",
       xlabel="PC1: general price level", ylabel="PC2: energy and transport")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "clusters_pca.png", dpi=150)
plt.close(fig)

print("\nCharts and tables saved in output/")

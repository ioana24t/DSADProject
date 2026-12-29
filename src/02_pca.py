from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent

# load clean data
df = pd.read_csv(ROOT / "data" / "cities_clean.csv")
variables = [c for c in df.columns[2:] if c != "salary"]
X = df[variables]
n, p = X.shape
print("Cities:", n, " Variables:", p)

# standardisation
Z = (X - X.mean()) / X.std(ddof=0)

# correlation matrix
R = np.corrcoef(Z, rowvar=False)
plt.figure(figsize=(11, 9))
sns.heatmap(R, xticklabels=variables, yticklabels=variables,
            annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1)
plt.title("Correlation matrix")
plt.tight_layout()
plt.savefig(ROOT / "output" / "correlation_matrix.png", dpi=150)
plt.close()

# Bartlett test: is there any correlation?
chi_square = -(n - 1 - (2 * p + 5) / 6) * np.log(np.linalg.det(R))
degrees = p * (p - 1) / 2
p_value = chi2.sf(chi_square, degrees)
print(f"Bartlett: chi2 = {chi_square:.1f}, df = {degrees:.0f}, p-value = {p_value:.3g}")

#KMO: are the correlations strong enough for PCA?
inverse = np.linalg.inv(R)
d = np.sqrt(np.diag(inverse))
partial = -inverse / np.outer(d, d)       # partial correlations
r2 = R ** 2
a2 = partial ** 2
np.fill_diagonal(r2, 0)
np.fill_diagonal(a2, 0)
kmo = r2.sum() / (r2.sum() + a2.sum())
kmo_variables = r2.sum(axis=0) / (r2.sum(axis=0) + a2.sum(axis=0))
print(f"KMO: {kmo:.3f}")
print(pd.Series(kmo_variables, index=variables).round(2).sort_values())

# eigenvalues and eigenvectors of the correlation matrix
eigenvalues, eigenvectors = np.linalg.eigh(R)
order = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]

# how much information does each component keep?
percent = eigenvalues / p * 100
variance = pd.DataFrame({
    "eigenvalue": eigenvalues,
    "percent": percent,
    "cumulative": percent.cumsum(),
}, index=[f"PC{i + 1}" for i in range(p)])
print(variance.round(2))

# how many components?
kaiser = (eigenvalues > 1).sum()
seventy = (percent.cumsum() < 70).sum() + 1
print("Kaiser (eigenvalue > 1):", kaiser)
print("Components needed for 70%:", seventy)

# scree plot
numbers = range(1, p + 1)
plt.figure(figsize=(9, 5))
plt.plot(numbers, eigenvalues, marker="o")
plt.axhline(1, color="red", linestyle="--", label="Kaiser limit = 1")
plt.xticks(numbers)
plt.xlabel("Component")
plt.ylabel("Eigenvalue")
plt.title("Scree plot")
plt.legend()
plt.tight_layout()
plt.savefig(ROOT / "output" / "scree_plot.png", dpi=150)
plt.close()

#  correlation between each variable and each component
k = 2
loadings = eigenvectors[:, :k] * np.sqrt(eigenvalues[:k])
signs = np.sign(loadings.sum(axis=0))
loadings = loadings * signs
eigenvectors[:, :k] = eigenvectors[:, :k] * signs
loadings = pd.DataFrame(loadings, index=variables, columns=["PC1", "PC2"])

#how much of each variable the 2 components explain
table = loadings.copy()
table["communality"] = (loadings ** 2).sum(axis=1)
print(table.round(2).sort_values("PC1", ascending=False))

# correlation circle
fig, ax = plt.subplots(figsize=(9, 8))
ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="gray"))
ax.axhline(0, color="lightgray")
ax.axvline(0, color="lightgray")
label_y = np.linspace(-0.7, 0.7, p)
for name, ly in zip(loadings["PC2"].sort_values().index, label_y):
    x, y = loadings.loc[name]
    ax.plot([0, x], [0, y], color="steelblue", linewidth=1)
    ax.scatter(x, y, color="steelblue", s=20)
    ax.plot([x, 1.15], [y, ly], color="lightgray", linewidth=0.7)
    ax.text(1.17, ly, name, va="center", fontsize=9)
ax.set_xlim(-1.1, 1.6)
ax.set_ylim(-1.1, 1.1)
ax.set_aspect("equal")
ax.set_xlabel(f"PC1 ({percent[0]:.1f}%)")
ax.set_ylabel(f"PC2 ({percent[1]:.1f}%)")
ax.set_title("Correlation circle")
plt.tight_layout()
plt.savefig(ROOT / "output" / "correlation_circle.png", dpi=150)
plt.close()

# scores
C = Z.values @ eigenvectors[:, :k]
scores = df[["city", "country"]].copy()
scores["PC1"] = C[:, 0]
scores["PC2"] = C[:, 1]
scores.to_csv(ROOT / "data" / "pca_scores.csv", index=False)

# quality (0 = badly, 1 = perfectly)
quality = (C ** 2).sum(axis=1) / (Z.values ** 2).sum(axis=1)

# contribution
contribution = C[:, 0] ** 2 / (n * eigenvalues[0]) * 100

result = scores.copy()
result["quality"] = quality
result["contribution_PC1"] = contribution
result = result.sort_values("PC1", ascending=False).round(2)
print("Most expensive cities:")
print(result.head(5).to_string(index=False))
print("Least expensive cities:")
print(result.tail(5).to_string(index=False))

# map of the cities
show = ["Zurich", "Geneva", "Oslo", "Reykjavik", "Copenhagen", "London", "Paris",
        "Berlin", "Rome", "Madrid", "Prague", "Warsaw", "Bucharest", "Kyiv", "Moscow",
        "Amsterdam", "Gzira", "Kharkiv", "Dublin", "Stockholm", "Minsk", "Luxembourg"]
plt.figure(figsize=(11, 7))
plt.scatter(scores["PC1"], scores["PC2"], color="steelblue", alpha=0.6)
for city, x, y in zip(scores["city"], scores["PC1"], scores["PC2"]):
    if city in show:
        plt.annotate(city, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=9)
plt.axhline(0, color="lightgray", zorder=0)
plt.axvline(0, color="lightgray", zorder=0)
plt.xlabel(f"PC1 ({percent[0]:.1f}%): general price level")
plt.ylabel(f"PC2 ({percent[1]:.1f}%): energy and transport")
plt.title("European cities on the first two components")
plt.tight_layout()
plt.savefig(ROOT / "output" / "cities_pca.png", dpi=150)
plt.close()

#map with all the cities names
plt.figure(figsize=(22, 14))
plt.scatter(scores["PC1"], scores["PC2"], color="steelblue", alpha=0.6)
for city, x, y in zip(scores["city"], scores["PC1"], scores["PC2"]):
    plt.annotate(city, (x, y), xytext=(4, 3), textcoords="offset points", fontsize=8)
plt.axhline(0, color="lightgray", zorder=0)
plt.axvline(0, color="lightgray", zorder=0)
plt.xlabel(f"PC1 ({percent[0]:.1f}%): general price level")
plt.ylabel(f"PC2 ({percent[1]:.1f}%): energy and transport")
plt.title("All 111 cities on the first two components")
plt.tight_layout()
plt.savefig(ROOT / "output" / "cities_pca_all.png", dpi=150)
plt.close()

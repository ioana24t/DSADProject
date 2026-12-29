# DSADProject
PCA and Cluster analysis of prices in European cities
# Price Profiles of European Cities

PCA and cluster analysis of the cost of living in 111 European cities.

**Authors:** Ioana Tiron, Nicolas Tudose, Florina Vadineanu

## 1. Research question

Which European cities have similar price profiles, and what drives the differences between them?

- PCA shows -the main dimensions behind the prices.
- Cluster analysis -groups the cities with similar profiles.

# Price Profiles of European Cities

PCA and cluster analysis of the cost of living in 111 European cities.

**Authors:** Ioana Tiron, Nicolas Tudose, Florina Vadineanu

## 1. Research question

Which European cities have similar price profiles, and what drives the differences between them?

- PCA shows the main dimensions behind the prices.
- Cluster analysis groups the cities with similar profiles.

## 2. Data

- **Source:** [Global Cost of Living](https://www.kaggle.com/datasets/mvieira101/global-cost-of-living) (Kaggle), based on Numbeo
- **Raw data:** 4,956 cities, 55 price variables, around 2022, in US dollars
- **Final data:** 111 cities from 41 countries, 14 prices

| Category | Variables |
|---|---|
| Restaurants | `meal_cheap`, `mcmeal`, `cappuccino` |
| Food | `milk`, `bread`, `chicken`, `tomatoes` |
| Transport | `transport_pass`, `gasoline` |
| Home | `rent_centre`, `utilities`, `internet` |
| Leisure | `gym`, `cinema` |

The average net salary (`salary`) is not a price, so it was not used in the analysis. It was only used at the end, to check the clusters.

## 3. Data cleaning

| Raw data | 4,956 |
| Good quality only (`data_quality = 1`) | 923 |
| European cities | 410 |
| At most 3 cities per country | 111 |

- There were no duplicate rows, and no missing values were left after filtering.
- The limit of 3 cities stops large countries from dominating the results.
- Two Russian cities located in Asia (Novosibirsk and Yekaterinburg) were excluded.
- Luxembourg has a transport pass price of 0, because public transport is free there.
- The variables were standardised (mean 0, standard deviation 1), because their scales are very different.

## 4. PCA (Principal component analysis)

### 4.1 Is the data suitable?

| Test | Result | Conclusion |
|---|---|---|
| Bartlett | χ² = 1682.4, df = 91, p < 0.001 | The variables are correlated |
| KMO | 0.912 | Excellent |

![Correlation matrix](output/correlation_matrix.png)

All correlations are positive, so prices tend to rise together. Utilities have the weakest links with the other variables.

### 4.2 Number of components

| Component | Eigenvalue | Variance | Cumulative |
|---|---|---|---|
| PC1 | 9.23 | 66.0% | 66.0% |
| PC2 | 1.02 | 7.3% | 73.2% |
| PC3 | 0.78 | 5.5% | 78.7% |

![Scree plot](output/scree_plot.png)

We kept **two components**. Both have eigenvalues above 1 (Kaiser) and together they explain 73.2% of the variance. The scree plot shows that PC1 is by far the most important, while PC2 is only just above the limit.

### 4.3 Meaning of the components

![Correlation circle](output/correlation_circle.png)

- **PC1: general price level.** All variables have positive loadings. The strongest are `mcmeal` (0.96), `cinema` (0.95) and `meal_cheap` (0.94).
- **PC2: energy and transport costs compared with other prices.** The highest loadings are `utilities` (0.57), `gasoline` (0.43) and `transport_pass` (0.37), while `gym` (-0.36) and `milk` (-0.31) are negative.

### 4.4 Cities on the two components

![Cities on the first two components](output/cities_pca.png)

Zurich, Geneva and Bern have the highest price levels, and Kharkiv has the lowest. London, Berlin and Amsterdam have high energy and transport costs compared with their other prices. The three Swiss cities contribute about 20% of PC1, so they have a strong influence on it.

## 5. Cluster analysis

The clusters were built on the two PCA scores, using Ward's hierarchical method. K-means was used to check the result.

### 5.1 Number of clusters

| Clusters | Silhouette (Ward) | Silhouette (k-means) | Agreement (adjusted Rand index) |
|---|---|---|---|
| 2 | 0.436 | 0.521 | 0.315 |
| 3 | 0.428 | 0.464 | 0.549 |
| 4 | 0.403 | 0.427 | 0.671 |
| **5** | **0.433** | **0.435** | **0.743** |
| 6 | 0.452 | 0.419 | 0.585 |

![Number of clusters](output/cluster_number.png)

The scores do not point to a single best number. K-means has its highest silhouette with 2 clusters, but the two methods barely agree there. We chose **5 clusters**, because Ward and k-means agree well (0.743), both silhouettes are above 0.43, and every group has a clear meaning.

![Dendrogram](output/dendrogram.png)

### 5.2 Results

![Clusters on the two components](output/clusters_pca.png)

| Cluster | Cities | Examples |
|---|---|---|
| Low-cost | 39 | Bucharest, Warsaw, Budapest, Sofia |
| Medium | 28 | Madrid, Prague, Lisbon, Athens |
| Expensive | 22 | Paris, Rome, Vienna, Brussels |
| High transport and utilities | 9 | London, Berlin, Amsterdam, Dublin |
| Very expensive | 13 | Zurich, Oslo, Copenhagen, Reykjavik |

| Average | Low-cost | Medium | Expensive | High transport and utilities | Very expensive |
|---|---|---|---|---|---|
| Cheap meal | 6.75 | 10.81 | 15.26 | 16.74 | 20.83 |
| Transport pass | 21.97 | 37.79 | 51.80 | 104.00 | 71.21 |
| Utilities | 126.33 | 209.51 | 171.44 | 276.77 | 197.81 |
| Rent, city centre | 384.92 | 673.63 | 1,012.85 | 1,535.93 | 1,432.90 |
| *Net salary (not used)* | 679.30 | 1,402.76 | 2,162.02 | 3,324.94 | 4,102.04 |

![Cluster profile](output/cluster_profile.png)

Four clusters follow the general price level, from low-cost to very expensive. The fifth is different: its 9 cities, from the United Kingdom, Germany, the Netherlands and Ireland, have the highest transport, utilities and rent costs, although meals and food are cheaper than in the very expensive group.

### 5.3 Check with salaries

Salary was not used to build the clusters, but it increases from each cluster to the next. This supports the result: the clusters also reflect different income levels.

## 6. Conclusions

1. **One dimension explains most of the differences.** The general price level holds 66% of the variance.
2. **Price level is not the only difference.** Cities such as London, Berlin and Amsterdam stand out because of their transport, utilities and rent costs.
3. **Expensive does not always mean less affordable.** Average rent equals about 57% of the average salary in the low-cost group, but only about 35% in the very expensive one.

## 7. Limitations

- Numbeo prices are reported by users, and the data is from around 2022.
- The first 3 cities listed for each country were kept, and they are not always the largest.
- PC2 is weak (eigenvalue 1.02).
- The clusters overlap (silhouette about 0.43), and 12 cities are placed differently by k-means. For example, Moscow is in the expensive group with Ward, but in the medium group with k-means.
- The two components leave out about 27% of the variance.



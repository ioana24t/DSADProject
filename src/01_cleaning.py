
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

# 1.  raw data and check quality
df = pd.read_csv(ROOT / "data" / "cost-of-living_v2.csv")
print("Raw data (rows, columns):", df.shape)
print("Duplicate rows:", df.duplicated().sum())
print("Missing values in total:", df.isna().sum().sum())

# 2. Keep only the cities marked as good quality
good = df[df["data_quality"] == 1]
print("Good quality cities:", len(good))

# 3. only European countries
europe = [
    "Albania", "Austria", "Belarus", "Belgium", "Bosnia And Herzegovina",
    "Bulgaria", "Croatia", "Cyprus", "Czech Republic", "Denmark", "Estonia",
    "Finland", "France", "Germany", "Greece", "Hungary", "Iceland", "Ireland",
    "Italy", "Kosovo (Disputed Territory)", "Latvia", "Lithuania", "Luxembourg",
    "Malta", "Moldova", "Montenegro", "Netherlands", "North Macedonia",
    "Norway", "Poland", "Portugal", "Romania", "Russia", "Serbia", "Slovakia",
    "Slovenia", "Spain", "Sweden", "Switzerland", "Ukraine", "United Kingdom",
]
cities = good[good["country"].isin(europe)]
cities = cities[~cities["city"].isin(["Novosibirsk", "Yekaterinburg"])]  # these two are in Asia
print("European cities:", len(cities))

# 4. The 15 variables

names = {
    "x1": "meal_cheap",
    "x3": "mcmeal",
    "x6": "cappuccino",
    "x9": "milk",
    "x10": "bread",
    "x14": "chicken",
    "x19": "tomatoes",
    "x29": "transport_pass",
    "x33": "gasoline",
    "x36": "utilities",
    "x38": "internet",
    "x39": "gym",
    "x41": "cinema",
    "x48": "rent_centre",
    "x54": "salary",
}
cities = cities[["city", "country"] + list(names)].rename(columns=names)

# 5.  at most 3 cities per country (the first 3 listed in the file)
clean = cities.groupby("country").head(3).reset_index(drop=True)
print("Selected cities:", len(clean), "from", clean["country"].nunique(), "countries")

# 6.  missing values and zeros again
variables = list(names.values())
print("Missing values left:", clean[variables].isna().sum().sum())
print("Rows with a price of 0:")
print(clean.loc[(clean[variables] == 0).any(axis=1), ["city", "country", "transport_pass"]])

# 7. verify and save
print(clean[variables].describe().round(2).T)
clean.to_csv(ROOT / "data" / "cities_clean.csv", index=False)
print("Saved data/cities_clean.csv")

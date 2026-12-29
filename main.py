import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# STEP 1: DATA ACQUISITION

df = pd.read_excel("Real estate valuation data set.xlsx")

print("\nFIRST FIVE ROWS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nDATASET INFORMATION")
df.info()

print("\nMISSING VALUES")
print(df.isnull().sum())

target = "Y house price of unit area"

# Remove record number
df = df.drop("No", axis=1)


# STEP 2: STATISTICAL ANALYSIS

print("\nSTATISTICAL ANALYSIS")

print("\nMean:")
print(df.mean())

print("\nMedian:")
print(df.median())

print("\nMode:")
print(df.mode().iloc[0])

print("\nVariance:")
print(df.var())

print("\nStandard Deviation:")
print(df.std())


# STEP 3: OUTLIER DETECTION USING IQR

print("\nOUTLIER DETECTION")

Q1 = df.quantile(0.25)
Q3 = df.quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

for col in df.columns:

    count = 0

    for value in df[col]:

        if value < lower_limit[col] or value > upper_limit[col]:
            count = count + 1

    print(col, ":", count, "potential outliers")

print("Outliers detected. Original data is retained.")


# STEP 4: UNIVARIATE ANALYSIS - HISTOGRAM

plt.figure(figsize=(8, 5))

plt.hist(df[target], bins=20, edgecolor="black")

plt.title("Distribution of House Prices")
plt.xlabel("House Price per Unit Area")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


# STEP 5: BIVARIATE ANALYSIS - SCATTER PLOT

plt.figure(figsize=(8, 5))

plt.scatter(
    df["X3 distance to the nearest MRT station"],
    df[target]
)

plt.title("MRT Distance vs House Price")
plt.xlabel("Distance to Nearest MRT Station")
plt.ylabel("House Price per Unit Area")

plt.tight_layout()
plt.show()


# STEP 6: GROUPBY - AVERAGE PRICE BY HOUSE AGE

df["Age Group"] = pd.cut(
    df["X2 house age"],
    bins=[-1, 10, 20, 30, 50, float("inf")],
    labels=["0-10", "11-20", "21-30", "31-50", "50+"]
)

age_price = df.groupby("Age Group", observed=False)[target].mean()

print("\nAVERAGE PRICE BY AGE GROUP")
print(age_price)

age_price.plot(kind="bar", figsize=(8, 5))

plt.title("Average House Price by House Age")
plt.xlabel("House Age Group")
plt.ylabel("Average Price per Unit Area")
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()


# STEP 7: GROUPBY - PRICE BY CONVENIENCE STORES

store_price = df.groupby(
    "X4 number of convenience stores"
)[target].mean()

print("\nAVERAGE PRICE BY CONVENIENCE STORES")
print(store_price)

store_price.plot(
    kind="line",
    marker="o",
    figsize=(8, 5)
)

plt.title("Convenience Stores vs Average House Price")
plt.xlabel("Number of Convenience Stores")
plt.ylabel("Average Price per Unit Area")

plt.grid(True)
plt.tight_layout()
plt.show()


# STEP 8: CORRELATION HEATMAP

correlation_data = df.drop("Age Group", axis=1)

plt.figure(figsize=(11, 7))

sns.heatmap(
    correlation_data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.show()


# STEP 9: FEATURE SELECTION

X = df.drop([target, "Age Group"], axis=1)
y = df[target]


# STEP 10: TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAINING DATA SHAPE")
print(X_train.shape)

print("\nTESTING DATA SHAPE")
print(X_test.shape)


# STEP 11: MISSING VALUE HANDLING

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)


# STEP 12: FEATURE SCALING

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# STEP 13: MODEL TRAINING

model = LinearRegression()

model.fit(X_train, y_train)

print("\nLINEAR REGRESSION MODEL TRAINED SUCCESSFULLY")


# STEP 14: PREDICTION

y_pred = model.predict(X_test)

print("\nACTUAL AND PREDICTED PRICES")

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print(comparison.head(10).round(2))


# STEP 15: MODEL EVALUATION

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")

print("MAE:", round(mae, 4))
print("MSE:", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))


# STEP 16: INTERACTIVE PROPERTY MAP

map_data = df[
    ["X5 latitude", "X6 longitude", target]
].dropna()

# Calculate map center

center_lat = map_data["X5 latitude"].mean()
center_lon = map_data["X6 longitude"].mean()

median_price = map_data[target].median()

property_map = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=13
)

# Add map markers

for index, row in map_data.iterrows():

    if row[target] >= median_price:

        marker_color = "red"
        price_category = "At or above median"

    else:

        marker_color = "blue"
        price_category = "Below median"

    popup_text = (
        "Latitude: " + str(row["X5 latitude"]) +
        "<br>Longitude: " + str(row["X6 longitude"]) +
        "<br>Price: " + str(round(row[target], 2)) +
        "<br>Category: " + price_category
    )

    folium.CircleMarker(
        location=[
            row["X5 latitude"],
            row["X6 longitude"]
        ],
        radius=5,
        color=marker_color,
        fill=True,
        fill_color=marker_color,
        fill_opacity=0.75,
        popup=popup_text
    ).add_to(property_map)


# Save interactive map

property_map.save("taiwan_property_map.html")

print("\nINTERACTIVE MAP CREATED")

print("Map saved as taiwan_property_map.html")

print("Red markers: Prices at or above median")
print("Blue markers: Prices below median")

print("\nPROJECT COMPLETED SUCCESSFULLY!")
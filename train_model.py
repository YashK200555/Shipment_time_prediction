
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


print("STEP 1: Loading prepared dataset...")

df = pd.read_csv("dataset/india_trips.csv")

# Convert trip creation date
df["trip_creation_time"] = pd.to_datetime(
    df["trip_creation_time"],
    errors="coerce"
)

# Extract date-related features
df["trip_hour"] = df["trip_creation_time"].dt.hour
df["trip_day"] = df["trip_creation_time"].dt.day
df["trip_month"] = df["trip_creation_time"].dt.month
df["trip_weekday"] = df["trip_creation_time"].dt.dayofweek

# Define target
target = "actual_time_hours"

# Features known before/during trip planning
features = [
    "route_type",
    "source_name",
    "destination_name",
    "estimated_distance",
    "estimated_time_hours",
    "trip_hour",
    "trip_day",
    "trip_month",
    "trip_weekday"
]

# Use the dataset's existing split
train_df = df[df["data"] == "training"].copy()
test_df = df[df["data"] == "test"].copy()

# Remove rows without target
train_df = train_df.dropna(subset=[target])
test_df = test_df.dropna(subset=[target])

X_train = train_df[features]
y_train = train_df[target]

X_test = test_df[features]
y_test = test_df[target]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Separate numerical and categorical columns
numeric_features = [
    "estimated_distance",
    "estimated_time_hours",
    "trip_hour",
    "trip_day",
    "trip_month",
    "trip_weekday"
]

categorical_features = [
    "route_type",
    "source_name",
    "destination_name"
]

# Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=5
    ))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Models to compare
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=12,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        max_depth=20,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}

print("\nSTEP 2: Training models...")

for name, algorithm in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    # Travel time cannot be negative
    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[name] = pipeline

    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 3))


# Model comparison
results_df = pd.DataFrame(results)

print("\nSTEP 3: MODEL COMPARISON")
print(results_df.to_string(index=False))

# Select model with lowest MAE
best_model_name = results_df.loc[
    results_df["MAE"].idxmin(), "Model"
]

best_model = trained_models[best_model_name]

print("\nBEST MODEL:", best_model_name)

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump({
    "model": best_model,
    "model_name": best_model_name,
    "features": features,
    "target": target
}, "models/delivery_time_model.pkl")

# Save comparison results
results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

print("\nMODEL TRAINING COMPLETED!")
print("Best model saved successfully.")


import pandas as pd

print("Loading Delhivery dataset...")

df = pd.read_csv("dataset/delhivery_data.csv")

print("\nOriginal dataset shape:", df.shape)

# Sort records by trip and distance
df = df.sort_values(
    ["trip_uuid", "actual_distance_to_destination"]
)

# Combine multiple records into one trip
trips = df.groupby("trip_uuid").agg({
    "data": "first",
    "trip_creation_time": "first",
    "route_type": "first",
    "source_name": "first",
    "destination_name": "last",
    "actual_distance_to_destination": "max",
    "osrm_distance": "max",
    "osrm_time": "max",
    "actual_time": "max",
    "start_scan_to_end_scan": "max"
}).reset_index()

# Rename columns
trips.rename(columns={
    "actual_distance_to_destination": "actual_distance",
    "osrm_distance": "estimated_distance",
    "osrm_time": "estimated_time_minutes",
    "actual_time": "actual_time_minutes",
    "start_scan_to_end_scan": "scan_duration_minutes"
}, inplace=True)

# Convert minutes into hours
trips["actual_time_hours"] = trips["actual_time_minutes"] / 60
trips["estimated_time_hours"] = trips["estimated_time_minutes"] / 60
trips["scan_duration_hours"] = trips["scan_duration_minutes"] / 60

# Save prepared dataset
trips.to_csv("dataset/india_trips.csv", index=False)

print("\nTRIP DATASET CREATED SUCCESSFULLY")
print("Total trips:", len(trips))

print("\nTraining and testing split:")
print(trips["data"].value_counts())

print("\nMissing values:")
print(trips.isnull().sum())

print("\nActual travel time statistics (HOURS):")
print(trips["actual_time_hours"].describe())

print("\nFirst 5 records:")
print(trips[[
    "source_name",
    "destination_name",
    "route_type",
    "actual_distance",
    "estimated_time_hours",
    "actual_time_hours"
]].head())

print("\nSaved: dataset/india_trips.csv")

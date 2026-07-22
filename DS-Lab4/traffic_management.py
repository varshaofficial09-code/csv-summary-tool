# ============================================================
# Experiment 2
# Smart City Traffic Management System
# ============================================================
import pandas as pd
import numpy as np
import glob
import os
import random


# ============================================================
# Function 0 : Auto-Generate Sample Junction CSVs (if none exist)
# ============================================================
def generate_sample_junctions(n_junctions=3, rows_per_junction=100):
    random.seed(42)
    np.random.seed(42)

    weather_options = ["Clear", "Rain", "Fog", "Cloudy"]
    congestion_options = ["Low", "Medium", "High"]
    locations = ["MG_Road", "Silk_Board", "Hebbal", "KR_Puram", "Marathahalli"]

    for j in range(1, n_junctions + 1):
        location = locations[(j - 1) % len(locations)]
        rows = []
        timestamps = pd.date_range("2026-01-01", periods=rows_per_junction, freq="h")

        for i in range(rows_per_junction):
            rows.append({
                "Timestamp": timestamps[i].strftime("%Y-%m-%d %H:%M:%S"),
                "Location": location,
                "Vehicle_Count": random.randint(20, 400),
                "Average_Speed": round(random.uniform(5, 80), 2),
                "Weather": random.choice(weather_options),
                "Signal_Time": random.randint(20, 120),
                "Accidents": random.choice([0, 0, 0, 0, 1]),
                "Congestion_Level": random.choice(congestion_options),
            })

        df = pd.DataFrame(rows)

        # Inject missing sensor readings
        for col in ["Vehicle_Count", "Average_Speed", "Signal_Time"]:
            missing_idx = df.sample(3, random_state=j).index
            df.loc[missing_idx, col] = np.nan

        # Inject corrupted records (negative values, invalid congestion label)
        bad_idx = df.sample(2, random_state=j + 10).index
        df.loc[bad_idx[0], "Vehicle_Count"] = -15
        df.loc[bad_idx[1], "Average_Speed"] = -8
        df.loc[df.sample(1, random_state=j + 20).index, "Signal_Time"] = -30
        df.loc[df.sample(1, random_state=j + 30).index, "Congestion_Level"] = "Severe"

        # Inject a duplicate timestamp at this junction
        dup_row = df.iloc[[5]].copy()
        df = pd.concat([df, dup_row], ignore_index=True)

        file_name = f"Junction_{j}.csv"
        df.to_csv(file_name, index=False)
        print(f"Sample data generated -> {file_name} ({len(df)} records)")


# ============================================================
# Function 1 : Load Multiple CSV Files
# ============================================================
def load_datasets():
    files = glob.glob("Junction_*.csv")
    if len(files) == 0:
        print("No CSV files found.")
        return None

    dataframes = []
    for file in files:
        print("Loading :", file)
        df = pd.read_csv(file)
        dataframes.append(df)

    return dataframes


# ============================================================
# Function 2 : Merge All Datasets
# ============================================================
def merge_datasets(dataframes):
    merged_df = pd.concat(dataframes, ignore_index=True)
    print("\nDatasets merged successfully.")
    print("Total Records :", merged_df.shape[0])
    return merged_df


# ============================================================
# Function 3 : Dataset Inspection
# ============================================================
def inspect_dataset(df):
    print("\n==============================")
    print("DATASET INFORMATION")
    print("==============================")
    print(df.head())
    print("\nShape :", df.shape)
    print("\nData Types")
    print(df.dtypes)


# ============================================================
# Function 4 : Missing Value Report
# ============================================================
def missing_value_report(df):
    print("\n==============================")
    print("MISSING VALUE REPORT")
    print("==============================")

    missing = df.isnull().sum()
    percentage = (missing / len(df)) * 100

    report = pd.DataFrame({
        "Missing Values": missing,
        "Percentage": percentage.round(2)
    })
    print(report)


# ============================================================
# Function 5 : Detect Corrupted Records
# ============================================================
def detect_corrupted_records(df):
    print("\n==============================")
    print("CORRUPTED RECORD ANALYSIS")
    print("==============================")

    print("\nNegative Vehicle Count")
    print(df[df["Vehicle_Count"] < 0])

    print("\nNegative Speed")
    print(df[df["Average_Speed"] < 0])

    print("\nInvalid Congestion Level")
    print(df[~df["Congestion_Level"].isin(["Low", "Medium", "High"])])

    print("\nNegative Signal Time")
    print(df[df["Signal_Time"] < 0])


# ============================================================
# Function 6 : Duplicate Timestamp Detection
# ============================================================
def duplicate_timestamp(df):
    print("\n==============================")
    print("DUPLICATE TIMESTAMP REPORT")
    print("==============================")

    duplicates = df[df.duplicated(subset=["Timestamp", "Location"], keep=False)]

    if duplicates.empty:
        print("No Duplicate Timestamp Found")
    else:
        print(duplicates)


# ============================================================
# Function 7 : Compare Missing Value Techniques
# ============================================================
def compare_imputation(df):
    print("\n==============================")
    print("IMPUTATION TECHNIQUES")
    print("==============================")

    numerical = ["Vehicle_Count", "Average_Speed", "Signal_Time", "Accidents"]

    mean_df = df.copy()
    median_df = df.copy()
    mode_df = df.copy()

    for col in numerical:
        mean_df[col] = mean_df[col].fillna(mean_df[col].mean())
        median_df[col] = median_df[col].fillna(median_df[col].median())
        mode_df[col] = mode_df[col].fillna(mode_df[col].mode()[0])

    print("\nMean Imputation Completed")
    print("Median Imputation Completed")
    print("Mode Imputation Completed")

    return median_df


# ============================================================
# Function 8 : Traffic Density Report
# ============================================================
def traffic_density(df):
    print("\n==============================")
    print("TRAFFIC DENSITY REPORT")
    print("==============================")

    report = df.groupby("Location").agg(
        Total_Vehicles=("Vehicle_Count", "sum"),
        Average_Speed=("Average_Speed", "mean"),
        Total_Accidents=("Accidents", "sum"),
        Average_Signal_Time=("Signal_Time", "mean")
    )
    print(report)

    print("\nMost Congested Location")
    print(report["Total_Vehicles"].idxmax())


# ============================================================
# Function 9 : Clean Dataset
# ============================================================
def clean_dataset(df):
    df = df.drop_duplicates()
    df = df[df["Vehicle_Count"] >= 0]
    df = df[df["Average_Speed"] >= 0]
    df = df[df["Signal_Time"] >= 0]
    return df


# ============================================================
# Function 10 : Export Dataset
# ============================================================
def export_dataset(df):
    df.to_csv("Traffic_Management_Cleaned.csv", index=False)
    print("\nProcessed Dataset Saved Successfully.")


# ============================================================
# Main Program
# ============================================================
def main():
    if len(glob.glob("Junction_*.csv")) == 0:
        generate_sample_junctions()

    datasets = load_datasets()
    if datasets is None:
        return

    traffic_df = merge_datasets(datasets)
    inspect_dataset(traffic_df)
    missing_value_report(traffic_df)
    detect_corrupted_records(traffic_df)
    duplicate_timestamp(traffic_df)
    traffic_df = compare_imputation(traffic_df)
    traffic_density(traffic_df)
    traffic_df = clean_dataset(traffic_df)
    export_dataset(traffic_df)


if __name__ == "__main__":
    main()
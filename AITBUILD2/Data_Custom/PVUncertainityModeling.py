
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

# -----------------------------
# Load and preprocess
# -----------------------------
def load_pv_data(file_path):
    df = pd.read_csv(file_path, sep=None, engine="python")
    df.columns = df.columns.str.strip()
    df["time"] = pd.to_datetime(df["time"], dayfirst=True)

    def get_season(month):
        if month in [12, 1, 2]:
            return "Winter"
        elif month in [3, 4, 5]:
            return "Spring"
        elif month in [6, 7, 8]:
            return "Summer"
        else:
            return "Autumn"

    df["season"] = df["time"].dt.month.apply(get_season)
    df["date"] = df["time"].dt.date

    return df


# -----------------------------
# Daily profiles
# -----------------------------
def get_daily_profiles_with_time(df, pv_name):
    grouped = df.groupby("date")

    profiles = []
    times = []

    for _, group in grouped:
        group = group.sort_values("time")

        if len(group) == 96:
            profiles.append(group[pv_name].values)
            times.append(group["time"].values)

    return np.array(profiles), times


# -----------------------------
# Scenario statistics
# -----------------------------
from scipy.stats import wasserstein_distance

def compute_statistics(profiles):

    # ==========================================
    # Mean empirical profile
    # ==========================================
    mean_profile = np.mean(
        profiles,
        axis=0
    )

    # ==========================================
    # Wasserstein distance of each scenario
    # from empirical mean distribution
    # ==========================================
    wasserstein_distances = []

    for p in profiles:

        d = wasserstein_distance(
            mean_profile,
            p
        )

        wasserstein_distances.append(d)

    wasserstein_distances = np.array(
        wasserstein_distances
    )

    # ==========================================
    # Best and worst scenarios
    # ==========================================
    worst_idx = np.argmax(
        wasserstein_distances
    )

    best_idx = np.argmin(
        wasserstein_distances
    )

    # ==========================================
    # Ambiguity radius epsilon
    # 90% coverage of historical uncertainty
    # ==========================================
    epsilon = np.percentile(
        wasserstein_distances,
        90
    )

    # ==========================================
    # Scenario probabilities
    # ==========================================
    weights = np.exp(
        -wasserstein_distances / (epsilon + 1e-6)
    )

    weights = weights / np.sum(weights)

    # ==========================================
    # Return all DRO information
    # ==========================================
    return {

        "mean": mean_profile,

        "worst": profiles[worst_idx],

        "best": profiles[best_idx],

        "worst_idx": worst_idx,

        "best_idx": best_idx,

        "wasserstein_distances":
            wasserstein_distances,

        "epsilon":
            epsilon,

        "weights":
            weights
    }
# -----------------------------
# Main function
# -----------------------------
def get_pv_profiles(file_path, pv_name, season):

    df = load_pv_data(file_path)

    # Sort to ensure correct time order
    df = df.sort_values("time")

    # Normalize
    max_val = df[pv_name].max()
    if max_val > 0:
        df[pv_name] = df[pv_name] / max_val

    df_season = df[df["season"] == season]


    profiles, times = get_daily_profiles_with_time(df_season, pv_name)

    if len(profiles) == 0:
        raise ValueError("No valid PV profiles found")

    stats = compute_statistics(profiles)

    return {
        "profiles": profiles,
        "times": times,
        "mean": stats["mean"],
        "worst": stats["worst"],
        "best": stats["best"],
        "worst_idx": stats["worst_idx"],
        "best_idx": stats["best_idx"],
        "epsilon": stats["epsilon"],
        "weights": stats["weights"],
        "wasserstein_distances":
            stats["wasserstein_distances"]
    }
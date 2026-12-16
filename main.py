"""
Spatial Stratification & Contractor Operating Cost Analysis for Uttar Pradesh PDS
=================================================================================
Replication pipeline for evaluating Public Distribution System (PDS) doorstep
delivery distances, contractor operating cost metrics, sub-state electrification
corridors, and mixed EV-diesel duty-cycle envelopes across Uttar Pradesh, India.
"""

from pathlib import Path
import difflib
import re
from typing import Dict, List, Tuple

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import kruskal

# ==============================================================================
# 1. CONFIGURATION & CONSTANTS
# ==============================================================================
ROOT_DIR = Path(".")
OUTPUT_DIR = ROOT_DIR / "outputs"

FILES = {
    "boundaries": ROOT_DIR / "final_recovered_matched_up.geojson",
    "census_towns": ROOT_DIR / "UP_Census2011_Town_Population.csv",
    "godowns": ROOT_DIR / "Godowns_Deduplicated_LocationDetails.csv",
    "fps": ROOT_DIR / "FPS_Deduplicated_LocationDetails.csv",
    "beneficiaries": ROOT_DIR / "Beneficiaries_LocationDetails.csv",
}

CRS_GEOGRAPHIC = "EPSG:4326"    # WGS 84 Latitude/Longitude
CRS_PLANAR = "EPSG:32644"       # WGS 84 / UTM Zone 44N (meters)

POP_THRESHOLDS = [50_000, 75_000, 100_000, 150_000, 200_000]
BASELINE_THRESHOLD = 100_000    # Census of India Class-I / RBI Benchmark
ENTITLEMENT_MT_PER_BEN = 0.005  # 5 kg/month = 0.005 Metric Tons (MT)
TRUCK_CAPACITY_MT = 10.0        # Standard 10-ton (100-quintal) PDS truck
EDGE_FALLBACK_METERS = 5_000    # Nearest-polygon fallback for border-edge FPS
TOP_N_URBAN_DISTRICTS = 10      # Top-10 Class-I urban districts for metro cohort

SECTOR_ORDER = ["Urban", "Semi-Urban", "Rural"]
BUCKET_ORDER = ["Within 5 km", "5 km - 15 km", "15 km - 30 km", "Beyond 30 km"]

plt.style.use(
    "seaborn-v0_8-whitegrid"
    if "seaborn-v0_8-whitegrid" in plt.style.available
    else "default"
)
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


# ==============================================================================
# 2. TEXT NORMALIZATION & CLASSIFICATION HELPERS
# ==============================================================================
def clean_admin_name(name: object) -> str:
    """Standardize district/town/block names by removing statutory suffixes."""
    if pd.isna(name):
        return ""
    s = str(name).upper().strip()
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(
        r"\b(NAGAR NIGAM|NAGAR PALIKA PARISHAD|NAGAR PANCHAYAT|"
        r"MUNICIPAL CORP|NPP|NP|MB|CB|CT|UA|OG)\b",
        "",
        s,
    )
    s = re.sub(r"[^A-Z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def is_municipal_corporation(town_name: object) -> int:
    """Return 1 if Census town string denotes a Nagar Nigam / M.Corp, else 0."""
    s = str(town_name).upper()
    return int("M CORP" in s or "M.CORP" in s or "NAGAR NIGAM" in s)


def assign_haul_bucket(dist_km: float) -> str:
    """Map one-way godown distance (km) into operational EV/diesel haul bands."""
    if pd.isna(dist_km):
        return "Unknown"
    if dist_km < 5.0:
        return "Within 5 km"
    if dist_km < 15.0:
        return "5 km - 15 km"
    if dist_km <= 30.0:
        return "15 km - 30 km"
    return "Beyond 30 km"


# ==============================================================================
# 3. DATA LOADING & SPATIAL LINKAGE (ALGORITHM 1)
# ==============================================================================
def load_and_link_spatial_data() -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame]:
    """
    Load administrative polygons, Census 2011 town populations, FPS locations,
    godowns, and beneficiary totals; project to UTM Zone 44N and compute
    nearest-godown and inter-shop distances.
    """
    raw_gdf = gpd.read_file(FILES["boundaries"])
    raw_gdf["Area_Type"] = raw_gdf["Area_Type"].replace({"Semi-Urban": "Urban"})

    bounds_planar = raw_gdf.to_crs(CRS_PLANAR)[
        ["District", "Area_Type", "Town_Block_Name", "geometry"]
    ].copy()
    bounds_planar["District_Clean"] = bounds_planar["District"].apply(clean_admin_name)
    bounds_planar["Town_Clean"] = bounds_planar["Town_Block_Name"].apply(clean_admin_name)

    bounds_geo = raw_gdf.to_crs(CRS_GEOGRAPHIC)[
        ["District", "Area_Type", "Town_Block_Name", "geometry"]
    ].copy()
    bounds_geo["District_Clean"] = bounds_geo["District"].apply(clean_admin_name)
    bounds_geo["Town_Clean"] = bounds_geo["Town_Block_Name"].apply(clean_admin_name)

    # Link urban polygons to Census 2011 town population counts
    census_df = pd.read_csv(FILES["census_towns"])
    census_df["District_Clean"] = census_df["District"].apply(clean_admin_name)
    census_df["Town_Clean"] = census_df["Town_Name"].apply(clean_admin_name)
    census_df["Census_2011_Pop"] = pd.to_numeric(
        census_df["Census_2011_Pop"], errors="coerce"
    ).fillna(0.0)
    census_df["Is_MCorp"] = census_df["Town_Name"].apply(is_municipal_corporation)

    census_grouped = census_df.groupby(
        ["District_Clean", "Town_Clean"], as_index=False
    ).agg(Census_2011_Pop=("Census_2011_Pop", "sum"), Is_MCorp=("Is_MCorp", "max"))

    urban_unique = (
        bounds_planar[bounds_planar["Area_Type"] == "Urban"][
            ["District", "Town_Block_Name", "District_Clean", "Town_Clean"]
        ]
        .drop_duplicates(subset=["District_Clean", "Town_Clean"])
        .copy()
    )
    urban_matched = pd.merge(
        urban_unique, census_grouped, on=["District_Clean", "Town_Clean"], how="left"
    )

    for idx, row in urban_matched[urban_matched["Census_2011_Pop"].isna()].iterrows():
        candidates = census_grouped[
            census_grouped["District_Clean"] == row["District_Clean"]
        ]
        if not candidates.empty:
            matches = difflib.get_close_matches(
                row["Town_Clean"], candidates["Town_Clean"].tolist(), n=1, cutoff=0.72
            )
            if matches:
                hit = candidates[candidates["Town_Clean"] == matches[0]].iloc[0]
                urban_matched.loc[idx, "Census_2011_Pop"] = hit["Census_2011_Pop"]
                urban_matched.loc[idx, "Is_MCorp"] = hit["Is_MCorp"]

    urban_matched["Census_2011_Pop"] = urban_matched["Census_2011_Pop"].fillna(0.0)
    urban_matched["Is_MCorp"] = urban_matched["Is_MCorp"].fillna(0).astype(int)

    # Spatial tagging of active Fair Price Shops (point-in-polygon + fallback)
    raw_fps = pd.read_csv(FILES["fps"]).drop(
        columns=["District", "Area_Type", "Town_Block_Name"], errors="ignore"
    )
    raw_fps["temp_id"] = np.arange(len(raw_fps))

    fps_gdf = gpd.GeoDataFrame(
        raw_fps,
        geometry=gpd.points_from_xy(raw_fps["To_Long"], raw_fps["To_Lat"]),
        crs=CRS_GEOGRAPHIC,
    ).to_crs(CRS_PLANAR)

    tagged = (
        gpd.sjoin(fps_gdf, bounds_planar, how="left", predicate="within")
        .drop_duplicates("temp_id")
        .drop(columns=["index_right"], errors="ignore")
    )

    unmatched_mask = tagged["Town_Block_Name"].isna()
    if unmatched_mask.any():
        near = gpd.sjoin_nearest(
            fps_gdf[fps_gdf["temp_id"].isin(tagged.loc[unmatched_mask, "temp_id"])],
            bounds_planar,
            how="left",
            max_distance=EDGE_FALLBACK_METERS,
        ).drop_duplicates("temp_id")
        for col in ["District", "Area_Type", "Town_Block_Name", "District_Clean", "Town_Clean"]:
            tagged.loc[unmatched_mask, col] = tagged.loc[unmatched_mask, "temp_id"].map(
                dict(zip(near["temp_id"], near[col]))
            )

    fps_clean = (
        tagged.dropna(subset=["District", "Area_Type", "Town_Block_Name", "To_Lat", "To_Long"])
        .rename(columns={"Area_Type": "Base_Area_Type"})
        .copy()
    )

    # Sector-isolated PDS beneficiary & monthly grain volume allocation
    ben_df = pd.read_csv(FILES["beneficiaries"])
    for df_tmp, sec_col in [(ben_df, "Area_Type"), (fps_clean, "Base_Area_Type")]:
        df_tmp["Area_Type_Clean"] = (
            df_tmp[sec_col].replace({"Semi-Urban": "Urban"}).astype(str).str.strip().str.upper()
        )
        df_tmp["District_Clean"] = df_tmp["District"].apply(clean_admin_name)
        df_tmp["Town_Clean"] = df_tmp["Town_Block_Name"].apply(clean_admin_name)

    ben_summary = ben_df.groupby(
        ["District_Clean", "Town_Clean", "Area_Type_Clean"], as_index=False
    )["Total_Beneficiary"].sum()
    fps_counts = (
        fps_clean.groupby(["District_Clean", "Town_Clean", "Area_Type_Clean"])
        .size()
        .reset_index(name="Town_Sector_FPS_Count")
    )

    ben_merged = pd.merge(
        ben_summary, fps_counts, on=["District_Clean", "Town_Clean", "Area_Type_Clean"], how="left"
    )
    matched_sec = ben_merged[ben_merged["Town_Sector_FPS_Count"] > 0].copy()
    orphan_sec = ben_merged[
        ben_merged["Town_Sector_FPS_Count"].isna() | (ben_merged["Town_Sector_FPS_Count"] == 0)
    ].copy()

    matched_sec["Beneficiary_Per_FPS"] = (
        matched_sec["Total_Beneficiary"] / matched_sec["Town_Sector_FPS_Count"]
    )
    fps_clean = pd.merge(
        fps_clean,
        matched_sec[["District_Clean", "Town_Clean", "Area_Type_Clean", "Beneficiary_Per_FPS"]],
        on=["District_Clean", "Town_Clean", "Area_Type_Clean"],
        how="left",
    )
    fps_clean["Beneficiary_Per_FPS"] = fps_clean["Beneficiary_Per_FPS"].fillna(0.0)

    if not orphan_sec.empty:
        orphan_dist = orphan_sec.groupby(
            ["District_Clean", "Area_Type_Clean"], as_index=False
        )["Total_Beneficiary"].sum()
        dist_fps = (
            fps_clean.groupby(["District_Clean", "Area_Type_Clean"])
            .size()
            .reset_index(name="District_Sector_FPS_Count")
        )
        orphan_merged = pd.merge(
            orphan_dist, dist_fps, on=["District_Clean", "Area_Type_Clean"], how="left"
        )
        orphan_merged["Add_Ben_Per_FPS"] = (
            orphan_merged["Total_Beneficiary"] / orphan_merged["District_Sector_FPS_Count"]
        ).fillna(0.0)

        fps_clean = pd.merge(
            fps_clean,
            orphan_merged[["District_Clean", "Area_Type_Clean", "Add_Ben_Per_FPS"]],
            on=["District_Clean", "Area_Type_Clean"],
            how="left",
        )
        fps_clean["Beneficiary_Per_FPS"] += fps_clean["Add_Ben_Per_FPS"].fillna(0.0)
        fps_clean = fps_clean.drop(columns=["Add_Ben_Per_FPS"])

    fps_clean = pd.merge(
        fps_clean,
        urban_matched[["District_Clean", "Town_Clean", "Census_2011_Pop", "Is_MCorp"]],
        on=["District_Clean", "Town_Clean"],
        how="left",
    )
    fps_clean["Census_2011_Pop"] = fps_clean["Census_2011_Pop"].fillna(0.0)
    fps_clean["Is_MCorp"] = fps_clean["Is_MCorp"].fillna(0).astype(int)
    fps_clean["Monthly_MT"] = fps_clean["Beneficiary_Per_FPS"] * ENTITLEMENT_MT_PER_BEN

    # Exact 2D k-d Tree Euclidean distances (nearest godown & nearest neighbor FPS)
    raw_godowns = (
        pd.read_csv(FILES["godowns"])
        .dropna(subset=["From_Lat", "From_Long"])
        .drop(columns=["District"], errors="ignore")
    )
    godowns_gdf = gpd.GeoDataFrame(
        raw_godowns,
        geometry=gpd.points_from_xy(raw_godowns["From_Long"], raw_godowns["From_Lat"]),
        crs=CRS_GEOGRAPHIC,
    ).to_crs(CRS_PLANAR)

    godowns_gdf = gpd.sjoin(
        godowns_gdf, bounds_planar[["District", "geometry"]], how="left", predicate="within"
    )
    godowns_gdf = godowns_gdf[~godowns_gdf.index.duplicated(keep="first")].drop(
        columns=["index_right"], errors="ignore"
    )
    godowns_gdf["District"] = godowns_gdf["District"].fillna("Unknown")

    fps_xy = np.column_stack([fps_clean.geometry.x, fps_clean.geometry.y])
    godown_xy = np.column_stack([godowns_gdf.geometry.x, godowns_gdf.geometry.y])

    min_godown_m, godown_idx = cKDTree(godown_xy).query(fps_xy, k=1)
    nn_fps_m, _ = cKDTree(fps_xy).query(fps_xy, k=2)

    fps_clean["Statewide_Distance_KM"] = np.round(min_godown_m / 1000.0, 2)
    fps_clean["Nearest_FPS_KM"] = nn_fps_m[:, 1] / 1000.0
    fps_clean["Closest_Godown_ID"] = godowns_gdf.iloc[godown_idx]["From_ID"].values
    fps_clean["Closest_Godown_District"] = godowns_gdf.iloc[godown_idx]["District"].values

    return fps_clean, bounds_geo, urban_matched


# ==============================================================================
# 4. CONTRACTOR OPERATING COST METRICS (ALGORITHM 2)
# ==============================================================================
def compute_tier_metrics(df_tier: pd.DataFrame) -> Dict[str, float]:
    """Compute contractor operating cost metrics for a given settlement subset."""
    n_stops = len(df_tier)
    if n_stops == 0:
        return {
            "FPS_Stops": 0,
            "Beneficiaries": 0,
            "Monthly_MT": 0,
            "Mean_Dist_KM": np.nan,
            "TruckKM_Per_10MT": np.nan,
            "LongHaul_Over15km_Pct": np.nan,
            "TII_KM": np.nan,
            "Avg_Drop_MT": np.nan,
            "FPS_Spacing_KM": np.nan,
        }

    d = df_tier["Statewide_Distance_KM"].to_numpy()
    q = df_tier["Monthly_MT"].to_numpy()
    s = df_tier["Nearest_FPS_KM"].to_numpy()

    total_ben = float(df_tier["Beneficiary_Per_FPS"].sum())
    total_mt = float(np.sum(q))

    mean_dist = float(np.mean(d))
    trips = np.ceil(np.maximum(q, 0.01) / TRUCK_CAPACITY_MT)
    truck_km_10mt = float(np.sum(trips * 2.0 * d) / (total_mt / TRUCK_CAPACITY_MT))
    long_haul_pct = float(np.mean(d > 15.0) * 100.0)
    tii_km = float(np.sum(q * d) / total_mt)
    avg_drop_mt = float(np.mean(q))
    fps_spacing_km = float(np.mean(s))

    return {
        "FPS_Stops": int(n_stops),
        "Beneficiaries": int(round(total_ben)),
        "Monthly_MT": int(round(total_mt)),
        "Mean_Dist_KM": round(mean_dist, 2),
        "TruckKM_Per_10MT": round(truck_km_10mt, 2),
        "LongHaul_Over15km_Pct": round(long_haul_pct, 2),
        "TII_KM": round(tii_km, 2),
        "Avg_Drop_MT": round(avg_drop_mt, 2),
        "FPS_Spacing_KM": round(fps_spacing_km, 2),
    }


def compute_bucket_distribution(df_in: pd.DataFrame) -> pd.DataFrame:
    """Compute stop and grain-load shares across operational haul-radius bands."""
    df_tmp = df_in.copy()
    df_tmp["Haul_Bucket"] = df_tmp["Statewide_Distance_KM"].apply(assign_haul_bucket)
    valid = df_tmp[df_tmp["Haul_Bucket"] != "Unknown"]

    totals = {
        sec: {
            "stops": len(valid[valid["Area_Type"] == sec]),
            "load": valid[valid["Area_Type"] == sec]["Beneficiary_Per_FPS"].sum(),
        }
        for sec in SECTOR_ORDER
    }

    rows = []
    for bucket in BUCKET_ORDER:
        row: Dict[str, object] = {"Haul_Distance_Tier": bucket}
        for sec in SECTOR_ORDER:
            sub = valid[(valid["Area_Type"] == sec) & (valid["Haul_Bucket"] == bucket)]
            stops = len(sub)
            load = sub["Beneficiary_Per_FPS"].sum()
            row[f"{sec}_FPS_Stops"] = stops
            row[f"{sec}_FPS_Pct"] = round(stops / totals[sec]["stops"] * 100.0, 2) if totals[sec]["stops"] > 0 else 0.0
            row[f"{sec}_Load_Pct"] = round(load / totals[sec]["load"] * 100.0, 2) if totals[sec]["load"] > 0 else 0.0
        rows.append(row)

    return pd.DataFrame(rows)


def classify_by_threshold(df: pd.DataFrame, pop_cutoff: int) -> pd.Series:
    """Partition FPS outlets into Urban (>= tau), Semi-Urban (< tau), and Rural."""
    is_rural = df["Base_Area_Type"] == "Rural"
    is_urban = (~is_rural) & (df["Census_2011_Pop"] >= pop_cutoff)
    return pd.Series(
        np.where(is_rural, "Rural", np.where(is_urban, "Urban", "Semi-Urban")),
        index=df.index,
    )


# ==============================================================================
# 5. VISUALIZATION SUITE (FIGURES 1 TO 5)
# ==============================================================================
def render_all_figures(
    sensitivity_df: pd.DataFrame,
    state_buckets_df: pd.DataFrame,
    metro_buckets_df: pd.DataFrame,
    map_gdf: gpd.GeoDataFrame,
) -> None:
    """Generate and save all five 300-DPI publication figures to ./outputs/."""
    colors = {"Urban": "#1f4e78", "Semi-Urban": "#ff7f0e", "Rural": "#2b5c8f"}
    markers = {"Urban": "^", "Semi-Urban": "s", "Rural": "o"}
    cutoffs_str = [f">={t // 1000}k" for t in POP_THRESHOLDS]

    # Figure 1: Statewide Distance & Truck-km Gradient
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    for seg in SECTOR_ORDER:
        sub = sensitivity_df[sensitivity_df["Settlement_Tier"] == seg]
        ax1.plot(cutoffs_str, sub["Mean_Dist_KM"], marker=markers[seg], color=colors[seg], lw=2.5, label=seg)
        ax2.plot(cutoffs_str, sub["TruckKM_Per_10MT"], marker=markers[seg], color=colors[seg], lw=2.5, label=seg)

    ax1.set_title("A: Mean One-Way Trip Distance per Stop ($\\bar{D}_k$)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Census 2011 Class-I Population Threshold ($\\tau$)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Mean Distance to Godown (km)", fontsize=10, fontweight="bold")
    ax1.legend(frameon=True, loc="right")

    ax2.set_title("B: Round-Trip Truck-km per 10 MT ($\\mathrm{TKM}_{10, k}$)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Census 2011 Class-I Population Threshold ($\\tau$)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Round-Trip Truck-km per 10 MT (km)", fontsize=10, fontweight="bold")
    ax2.legend(frameon=True, loc="right")

    plt.suptitle("Statewide Contractor Cost-Driver Gradient Across Census 2011 Settlement Tiers", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "Figure1_Distance_Variation_By_Area_Type.png", dpi=300)
    plt.close()

    # Figure 2: Consolidated Truck-km Bar Comparison (>=50k vs >=100k)
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(SECTOR_ORDER))
    width = 0.35
    v50 = [
        sensitivity_df[(sensitivity_df["Cutoff_Tau"] == 50_000) & (sensitivity_df["Settlement_Tier"] == s)]["TruckKM_Per_10MT"].values[0]
        for s in SECTOR_ORDER
    ]
    v100 = [
        sensitivity_df[(sensitivity_df["Cutoff_Tau"] == 100_000) & (sensitivity_df["Settlement_Tier"] == s)]["TruckKM_Per_10MT"].values[0]
        for s in SECTOR_ORDER
    ]

    r1 = ax.bar(x - width / 2, v50, width, label=">=50k Census Population Cutoff", color="#1f4e78")
    r2 = ax.bar(x + width / 2, v100, width, label=">=100k Census Class-I Benchmark", color="#ff7f0e")
    ax.set_title("Monotonic Escalation in Round-Trip Truck-km per 10 MT ($\\mathrm{TKM}_{10, k}$)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Urban (Class-I Cities)", "Semi-Urban (Towns)", "Rural Sector"], fontsize=11, fontweight="bold")
    ax.set_ylabel("Round-Trip Truck-km per 10 MT (km)", fontsize=10, fontweight="bold")
    ax.legend(frameon=True, loc="upper left")

    for rect in list(r1) + list(r2):
        h = rect.get_height()
        ax.annotate(
            f"{h:.2f} km",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "Figure2_Consolidated_Experiment_Summary.png", dpi=300)
    plt.close()

    # Figure 3: Statewide Coverage Radius Distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(BUCKET_ORDER))
    width = 0.25
    palette = ["#1f4e78", "#ff7f0e", "#4a777a"]
    labels = ["Urban (Class-I Cities)", "Semi-Urban (Towns)", "Rural Sector"]

    for idx, (sec, col, lbl) in enumerate(zip(SECTOR_ORDER, palette, labels)):
        vals = [state_buckets_df.loc[state_buckets_df["Haul_Distance_Tier"] == b, f"{sec}_Load_Pct"].values[0] for b in BUCKET_ORDER]
        rects = ax.bar(x + (idx - 1) * width, vals, width, label=lbl, color=col)
        for rect in rects:
            h = rect.get_height()
            if h > 0:
                ax.annotate(
                    f"{h:.1f}%",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )

    ax.set_title("Statewide Share of Grain Load by Haul-Distance Tier (Census 2011 Class-I Benchmark)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(BUCKET_ORDER, fontsize=10, fontweight="bold")
    ax.set_ylabel("Share of Sector Load (%)", fontsize=10, fontweight="bold")
    ax.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "Figure3_Coverage_Radius_Distribution.png", dpi=300)
    plt.close()

    # Figure 4: Statewide Zonal Boundaries Map
    fig, ax = plt.subplots(figsize=(11, 8))
    zonal_colors = {"Rural": "#ffffff", "Semi-Urban": "#ff7f0e", "Urban": "#1f4e78"}
    for area_type in ["Rural", "Semi-Urban", "Urban"]:
        sub_gdf = map_gdf[map_gdf["Plot_Sector"] == area_type]
        sub_gdf.plot(
            ax=ax,
            color=zonal_colors[area_type],
            edgecolor="#cccccc" if area_type == "Rural" else "#555555",
            linewidth=0.2 if area_type == "Rural" else 0.4,
        )

    ax.set_title(
        "Statewide Spatial Distribution of Census 2011 Settlement Tiers in Uttar Pradesh\n"
        "(Census Class-I City Benchmark >= 100,000 Total Population)",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Longitude (°E)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Latitude (°N)", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)

    legend_elements = [
        mpatches.Patch(facecolor="#ffffff", edgecolor="#cccccc", label="Rural Sector"),
        mpatches.Patch(facecolor="#ff7f0e", edgecolor="#555555", label="Semi-Urban Statutory Towns (Census < 100k)"),
        mpatches.Patch(facecolor="#1f4e78", edgecolor="#555555", label="Urban Class-I Cities (Census >= 100k)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", frameon=True, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "Figure4_Statewide_Zonal_Boundaries.png", dpi=300)
    plt.close()

    # Figure 5: Top-10 Metro Cohort EV Duty-Cycle Envelope
    fig, ax = plt.subplots(figsize=(9.5, 5))
    x = np.arange(len(BUCKET_ORDER))
    width = 0.25
    for idx, (sec, col, lbl) in enumerate(zip(SECTOR_ORDER, palette, labels)):
        vals = [metro_buckets_df.loc[metro_buckets_df["Haul_Distance_Tier"] == b, f"{sec}_Load_Pct"].values[0] for b in BUCKET_ORDER]
        rects = ax.bar(x + (idx - 1) * width, vals, width, label=lbl, color=col)
        for rect in rects:
            h = rect.get_height()
            if h > 0:
                ax.annotate(
                    f"{h:.1f}%",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )

    ax.set_title(f"Top-{TOP_N_URBAN_DISTRICTS} Metro Districts: Grain Load by Haul Radius & EV Duty-Cycle Envelope", fontsize=11.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(
        ["Within 5 km\n(Multi-Trip EV)", "5 - 15 km\n(Standard EV)", "15 - 30 km\n(Extended Range)", "Beyond 30 km\n(Diesel Tail)"],
        fontsize=9.5,
        fontweight="bold",
    )
    ax.set_ylabel("Share of Metro Sector Load (%)", fontsize=10, fontweight="bold")
    ax.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "Figure5_Metro_EV_Coverage_Distribution.png", dpi=300)
    plt.close()


# ==============================================================================
# 6. MAIN REPLICATION WORKFLOW
# ==============================================================================
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Running Uttar Pradesh PDS Spatial Stratification & Cost Pipeline...\n")

    fps_df, bounds_geo, urban_matched = load_and_link_spatial_data()
    print(f"Mapped {len(fps_df):,} active FPS outlets ({fps_df['Monthly_MT'].sum():,.0f} MT/month).")

    # Statewide Census 2011 sensitivity across tau = 50k to 200k (Table 1)
    sensitivity_rows: List[Dict[str, object]] = []
    for tau in POP_THRESHOLDS:
        df_tau = fps_df.copy()
        df_tau["Area_Type"] = classify_by_threshold(df_tau, tau)
        u_tii = compute_tier_metrics(df_tau[df_tau["Area_Type"] == "Urban"])["TII_KM"]

        for sec in SECTOR_ORDER:
            metrics = compute_tier_metrics(df_tau[df_tau["Area_Type"] == sec])
            metrics["Cutoff_Tau"] = tau
            metrics["Settlement_Tier"] = sec
            metrics["Haul_Multiplier"] = round(metrics["TII_KM"] / u_tii, 2)
            sensitivity_rows.append(metrics)

    sensitivity_df = pd.DataFrame(sensitivity_rows)
    sensitivity_df.to_csv(OUTPUT_DIR / "table1_statewide_sensitivity_50k_to_200k.csv", index=False)

    # Baseline tau = 100k audit ledger, Kruskal-Wallis test & haul buckets (Table 2)
    fps_df["Area_Type"] = classify_by_threshold(fps_df, BASELINE_THRESHOLD)
    kw_stat, kw_pval = kruskal(
        fps_df.loc[fps_df["Area_Type"] == "Urban", "Statewide_Distance_KM"],
        fps_df.loc[fps_df["Area_Type"] == "Semi-Urban", "Statewide_Distance_KM"],
        fps_df.loc[fps_df["Area_Type"] == "Rural", "Statewide_Distance_KM"],
    )
    print(f"Statewide Kruskal-Wallis test (tau = 100k): H = {kw_stat:,.1f}, p = {kw_pval:.2e}")

    audit_ledger = pd.DataFrame({
        "FPS_ID": fps_df["To_ID"],
        "District": fps_df["District"],
        "Town_Block_Name": fps_df["Town_Block_Name"],
        "Area_Type": fps_df["Area_Type"],
        "Census_2011_Town_Pop": fps_df["Census_2011_Pop"].astype(int),
        "FPS_Latitude": fps_df["To_Lat"],
        "FPS_Longitude": fps_df["To_Long"],
        "Derived_Beneficiaries": fps_df["Beneficiary_Per_FPS"].round(2),
        "Monthly_Grain_MT": fps_df["Monthly_MT"].round(3),
        "Closest_Godown_ID": fps_df["Closest_Godown_ID"],
        "Statewide_Distance_KM": fps_df["Statewide_Distance_KM"],
        "Nearest_FPS_KM": fps_df["Nearest_FPS_KM"].round(2),
    })
    audit_ledger.to_csv(OUTPUT_DIR / "fps_detailed_mapping_census2011_100k.csv", index=False)

    state_buckets_df = compute_bucket_distribution(fps_df)
    state_buckets_df.to_csv(OUTPUT_DIR / "table2_statewide_haul_radius_buckets_100k.csv", index=False)

    # Pooled Electrification Corridors, Statutory Governance & Metro EV Buckets (Tables 3 & 4)
    dist_counts = fps_df.pivot_table(
        index="District", columns="Area_Type", values="temp_id", aggfunc="count", fill_value=0
    ).reset_index()
    for col in SECTOR_ORDER:
        if col not in dist_counts.columns:
            dist_counts[col] = 0
    dist_counts["Total_FPS"] = dist_counts[SECTOR_ORDER].sum(axis=1)
    dist_counts["Urban_Pct"] = (dist_counts["Urban"] / dist_counts["Total_FPS"]) * 100.0

    cohort_5_dists = dist_counts[
        (dist_counts["Urban"] >= 100) & (dist_counts["Urban_Pct"] >= 20.0)
    ]["District"].tolist()
    cohort_5_df = fps_df[fps_df["District"].isin(cohort_5_dists)].copy()

    top10_dists = (
        dist_counts[(dist_counts["Urban"] > 0) & (dist_counts["Rural"] > 0)]
        .sort_values(by=["Urban", "Urban_Pct"], ascending=[False, False])
        .head(TOP_N_URBAN_DISTRICTS)["District"]
        .tolist()
    )
    top10_df = fps_df[fps_df["District"].isin(top10_dists)].copy()

    fps_df["Statutory_Tier"] = np.where(
        fps_df["Base_Area_Type"] == "Rural",
        "Rural",
        np.where(fps_df["Is_MCorp"] == 1, "Urban", "Semi-Urban"),
    )

    robustness_rows: List[Dict[str, object]] = []
    panels = [
        ("High-Urbanization Cohort (5 Metro Districts)", cohort_5_df, "Area_Type"),
        ("Top-10 Urbanized Districts Cohort (Pooled)", top10_df, "Area_Type"),
        ("Statutory Governance Tier (M Corp vs. NPP/NP)", fps_df, "Statutory_Tier"),
    ]
    for panel_label, sub_df, tier_col in panels:
        u_tii = compute_tier_metrics(sub_df[sub_df[tier_col] == "Urban"])["TII_KM"]
        for sec in SECTOR_ORDER:
            m = compute_tier_metrics(sub_df[sub_df[tier_col] == sec])
            m["Identification_Scheme"] = panel_label
            m["Settlement_Tier"] = sec
            m["Haul_Multiplier"] = round(m["TII_KM"] / u_tii, 2)
            robustness_rows.append(m)

    robustness_df = pd.DataFrame(robustness_rows)
    robustness_df.to_csv(OUTPUT_DIR / "table3_cohorts_and_governance_robustness.csv", index=False)

    metro_buckets_df = compute_bucket_distribution(top10_df)
    metro_buckets_df.to_csv(OUTPUT_DIR / "table4_top10_metro_ev_duty_cycles.csv", index=False)

    # Render 300-DPI figures
    map_gdf = bounds_geo.merge(
        urban_matched[["District_Clean", "Town_Clean", "Census_2011_Pop"]],
        on=["District_Clean", "Town_Clean"],
        how="left",
    )
    map_gdf["Census_2011_Pop"] = map_gdf["Census_2011_Pop"].fillna(0.0)
    map_gdf["Plot_Sector"] = np.where(
        map_gdf["Area_Type"] == "Rural",
        "Rural",
        np.where(map_gdf["Census_2011_Pop"] >= BASELINE_THRESHOLD, "Urban", "Semi-Urban"),
    )

    render_all_figures(sensitivity_df, state_buckets_df, metro_buckets_df, map_gdf)
    print(f"\nAll CSV tables and 300-DPI figures exported cleanly to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
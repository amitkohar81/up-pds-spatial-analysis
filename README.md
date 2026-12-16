# Uttar Pradesh PDS Settlement-Size & Contractor Cost Pipeline (`up-pds-spatial-analysis`)

This repository provides a clean, self-contained geospatial replication pipeline for evaluating Public Distribution System (PDS) doorstep delivery distances, contractor operating cost drivers, sub-state electrification corridors, and mixed electric-vehicle (EV) and diesel duty-cycle envelopes across **Uttar Pradesh, India**.

Using harmonized administrative boundaries, official **2011 Census of India** town populations across all 915 enumerated towns, GPS coordinates for **73,910 Fair Price Shops (FPS)**, deduplicated storage godowns, and **147.13 million monthly beneficiaries** (`735,669 MT/month`), the script evaluates sensitivity across population thresholds ($\tau = 50\text{k}$ to $200\text{k}$, anchored at the Census Class-I benchmark of $\tau = 100\text{k}$) and outputs structured CSV tables and 300-DPI figures.

---

## 1. Repository Structure

```text
up-pds-spatial-analysis/
├── README.md                                       # Documentation, mathematical formulas & algorithms
├── requirements.txt                                # Reproducible Python package versions
├── .gitignore                                      # Git ignore rules
├── CITATION.cff                                    # Citation metadata for GitHub
├── main.py                                         # Modular replication pipeline (CSVs + Figures)
├── final_recovered_matched_up.geojson              # Harmonized UP administrative boundaries (EPSG:4326)
├── UP_Census2011_Town_Population.csv               # Official Census 2011 PCA town populations (915 towns)
├── Godowns_Deduplicated_LocationDetails.csv        # Deduplicated FCI/state storage depot coordinates
├── FPS_Deduplicated_LocationDetails.csv            # Active Fair Price Shop (FPS) coordinates
├── Beneficiaries_LocationDetails.csv               # District/town/sector PDS beneficiary totals
└── outputs/                                        # Generated CSV tables & 300-DPI figures
```

---

## 2. Input Data Schema & Provenance

| Input File | Records | Key Fields & Description |
| :--- | :---: | :--- |
| `final_recovered_matched_up.geojson` | 1,555 polygons | Harmonized administrative boundaries in `EPSG:4326` (`District`, `Town_Block_Name`, `Area_Type`, `geometry`). Built by reconciling statutory Urban Local Bodies (*Nagar Nigam*, *Nagar Palika Parishad*, *Nagar Panchayat*) and rural *Development Blocks* against the UP PDS directory, repairing polygon geometries, and resolving transliteration and district-renaming variants. |
| `UP_Census2011_Town_Population.csv` | 915 towns | Official Census of India 2011 Primary Census Abstract (`TOT_P`) population totals (`District`, `Town_Name`, `Census_2011_Pop`) and statutory municipal status (`M Corp.`, `NPP`, `NP`). |
| `FPS_Deduplicated_LocationDetails.csv` | 73,910 outlets | Active Fair Price Shop retail delivery points (`To_ID`, `To_Lat`, `To_Long`). |
| `Godowns_Deduplicated_LocationDetails.csv` | 75 depots | Deduplicated primary FCI and state storage godown locations (`From_ID`, `From_Lat`, `From_Long`). |
| `Beneficiaries_LocationDetails.csv` | 147.13M beneficiaries | Monthly PDS beneficiary counts (`District`, `Town_Block_Name`, `Area_Type`, `Total_Beneficiary`). |

---

## 3. Methodology & Mathematical Formulations

### 3.1 Three-Tier Settlement Stratification
All vector layers are projected from geographic coordinates (`EPSG:4326`) to planar meters (`EPSG:32644`, WGS 84 / UTM Zone 44N). Each active FPS outlet $i$ is assigned to its parent polygon via point-in-polygon intersection (with a $5\text{ km}$ nearest-polygon fallback for boundary-edge coordinates). Monthly beneficiary totals are split evenly across active shops within matching district, block/town, and baseline sector units ($B_i$), yielding monthly physical grain volume:

$$Q_i = e \cdot B_i \quad (\text{MT}), \qquad e = 0.005\text{ MT/beneficiary (5 kg/month)}$$

Let $P_m^{\text{Census}}$ denote the official 2011 Census population of statutory town $m$. Across demographic cutoffs $\tau \in \{50\text{k}, 75\text{k}, 100\text{k}, 150\text{k}, 200\text{k}\}$—benchmarked at the official Census Class-I / RBI threshold $\tau = 100{,}000$—every jurisdiction and retail delivery stop is partitioned into three mutually exclusive tiers:
1. **Urban (Class-I Cities, $P_m^{\text{Census}} \ge \tau$):** Major municipal corporations hosting primary storage depots and high-volume retail shops.
2. **Semi-Urban (Statutory Towns, $P_m^{\text{Census}} < \tau$):** Smaller municipalities and notified town areas (including post-2011 *Nagar Panchayats*) relying on longer inter-town runs from district hubs.
3. **Rural Sector:** Rural development blocks and village panchayats, held invariant across all sensitivity cutoffs $\tau$.

### 3.2 Contractor Operating Cost Metrics
Using two-dimensional $k$-d Trees (`scipy.spatial.cKDTree`) in `EPSG:32644`, let $d_i$ denote the Euclidean distance (km) from FPS $i$ to its nearest statewide godown, and let $s_i = \min_{j \neq i} \Vert{}x_i - x_j\Vert{}$ denote the distance (km) to its nearest neighboring FPS outlet. Across tier $k \in \{\text{Urban}, \text{Semi-Urban}, \text{Rural}\}$ with $N_k$ shops, we evaluate:

1. **Average One-Way Trip Distance ($\bar{D}_k$):**
   $$\bar{D}_k = \frac{1}{N_k} \sum_{i \in k} d_i \quad (\text{km})$$

2. **Round-Trip Truck-Kilometers per 10 MT ($\text{TKM}_{10, k}$):**
   Standard PDS trucks carry $C = 10\text{ MT}$ ($100\text{ quintals}$) and return empty to the godown, requiring $\lceil Q_i / 10 \rceil$ round trips of length $2 d_i$:
   $$\text{TKM}_{10, k} = \frac{\sum_{i \in k} \lceil Q_i / 10 \rceil \cdot 2 d_i}{\sum_{i \in k} (Q_i / 10)} \quad (\text{round-trip truck-km per 10 MT})$$

3. **Long-Haul Trip Share ($L_{15, k}$) and Adjacent Shop Spacing ($S_k$):**
   $$L_{15, k} = \frac{100}{N_k} \sum_{i \in k} \mathbb{I}(d_i > 15\text{ km}) \quad (\%), \qquad S_k = \frac{1}{N_k} \sum_{i \in k} s_i \quad (\text{km})$$

4. **Tonnage-Weighted Haul Distance ($\text{TII}_k$) and Haul Multiplier ($\text{HM}_k$):**
   $$\text{TII}_k = \frac{\sum_{i \in k} Q_i d_i}{\sum_{i \in k} Q_i} = \frac{\sum_{i \in k} B_i d_i}{\sum_{i \in k} B_i} \quad (\text{ton-km per MT}), \qquad \text{HM}_k = \frac{\text{TII}_k}{\text{TII}_{\text{Urban}}}$$

---

## 4. Formal Algorithms

### Algorithm 1: Three-Tier Settlement Stratification & Spatial Linkage
```text
ALGORITHM 1: Generation of Urban, Semi-Urban, and Rural Operational Territories
INPUT:  GeoJSON_Bounds (District, Town_Block_Name, Area_Type, geometry),
        Census2011_Towns (District, Town_Name, Census_2011_Pop),
        FPS_Locations (To_Lat, To_Long), Beneficiaries_CSV (Total_Beneficiary),
        Population_Threshold tau (Census Class-I Baseline = 100,000)
OUTPUT: Three-Tier Classified Polygons & Tagged FPS Nodes {Urban, Semi-Urban, Rural}

BEGIN
  1. Harmonize Spatial Layers & Link Exogenous Census 2011 Town Populations:
     - Normalize legacy 'Semi-Urban' tags in GeoJSON_Bounds to binary 'Urban' vs. 'Rural'.
     - Strip municipal suffixes (M Corp., NPP, NP, CB, OG) and match Urban polygons to
       Census2011_Towns by (District, Town_Name) with district-constrained fuzzy matching
       to obtain P_m^Census (assigning 0 to post-2011 newly notified small towns).
     - Project GeoJSON_Bounds and FPS_Locations from EPSG:4326 to planar meters (EPSG:32644).

  2. Spatial Tagging of Retail Delivery Points:
     - Tag each FPS node i with (District, Town_Block_Name, Base_Area_Type) via point-in-polygon
       join against GeoJSON_Bounds (with a 5 km nearest-polygon fallback for edge coordinates).

  3. Sector-Isolated PDS Beneficiary & Grain Load Allocation (B_i, Q_i):
     - Group Beneficiaries_CSV and tagged FPS nodes by (District, Town_Block_Name, Base_Area_Type).
     - Compute per-shop beneficiary load B_i = Total_Beneficiary / Active_FPS_Count and
       monthly grain volume Q_i = 0.005 * B_i (in MT).

  4. Partition into Three Institutional Operational Tiers:
     FOR EACH administrative polygon & FPS node i DO:
         IF Base_Area_Type == "Rural" THEN:
             Assign Sector <- "Rural"                       // Invariant Rural Domain
         ELSE IF P_m^Census >= tau THEN:
             Assign Sector <- "Urban"                       // Class-I Urban Cities
         ELSE:
             Assign Sector <- "Semi-Urban"                  // Smaller Statutory Towns
         END IF
     END FOR

  5. RETURN Classified Zonal Polygons & Three-Tier Tagged FPS Dataset
END
```

### Algorithm 2: Contractor Cost-Metric Evaluation & Metro EV Duty-Cycle Profiling
```text
ALGORITHM 2: Evaluation of Statewide Metrics, Pooled Metro Cohorts & EV Duty Cycles
INPUT:  Three-Tier Tagged FPS Dataset, Godowns_CSV, Cutoffs = [50k, 75k, 100k, 150k, 200k]
OUTPUT: Structured CSV Summary Tables (Tables 1-4) and 300-DPI Figures (Figures 1-5)

BEGIN
  1. Build 2D k-d Trees over Godowns and FPS nodes (EPSG:32644) to compute nearest-godown
     distance d_i (km) and nearest-neighbor FPS spacing s_i (km) for every FPS i.

  2. FOR EACH threshold tau IN Cutoffs DO:
       Partition FPS nodes via Algorithm 1 into {Urban, Semi-Urban, Rural}.
       Compute Mean_Dist[k], TruckKM_10MT[k], LongHaul_15km[k], TII[k], and FPS_Spacing[k].
       Compute Haul_Multiplier[k] <- TII[k] / TII["Urban"].
     END FOR

  3. Sub-State Electrification Corridors, Statutory Robustness & EV Range Envelopes (tau = 100k):
     - Identify the 5-District High-Urbanization Cohort (Urban FPS >= 100 and Share >= 20%)
       and the Top-10 Class-I Urban Districts Cohort, plus Statutory Governance Tiers (M Corp).
     - Evaluate all contractor metrics across cohorts and compute the Top-10 Metro
       Haul-Radius & EV Duty-Cycle Distribution (Table 4).

  4. RETURN CSV Tables (1-4), FPS Audit Ledger, and 300-DPI Figures (1-5).
END
```

---

## 5. Quickstart & Reproduction

1. **Clone the repository and install dependencies:**
   ```bash
   git clone [https://github.com/YOUR-GITHUB-USERNAME/up-pds-spatial-analysis.git](https://github.com/YOUR-GITHUB-USERNAME/up-pds-spatial-analysis.git)
   cd up-pds-spatial-analysis
   pip install -r requirements.txt
   ```

2. **Execute the pipeline:**
   ```bash
   python main.py
   ```

3. **Verify outputs in `./outputs/`:**
   - `table1_statewide_sensitivity_50k_to_200k.csv`: Statewide contractor metrics across $\tau = 50\text{k}\text{--}200\text{k}$.
   - `table2_statewide_haul_radius_buckets_100k.csv`: Statewide stop and load shares by haul-distance tier ($\tau = 100\text{k}$).
   - `table3_cohorts_and_governance_robustness.csv`: Pooled electrification corridors and statutory municipal governance robustness.
   - `table4_top10_metro_ev_duty_cycles.csv`: Top-10 urbanized districts haul-radius and EV duty-cycle feasibility matrix.
   - `fps_detailed_mapping_census2011_100k.csv`: Shop-level audit ledger across all $73,910$ FPS outlets.
   - `Figure1_Distance_Variation_By_Area_Type.png` through `Figure5_Metro_EV_Coverage_Distribution.png`: 300-DPI figures.

---

## 6. Reference Benchmark Results ($\tau = 100\text{k}$ Class-I Benchmark)

Reviewers running `python main.py` will observe exact agreement with the following benchmarks:

| Settlement Tier | FPS Stops | Mean One-Way Dist ($\bar{D}_k$) | Round-Trip Truck-km / 10 MT ($\text{TKM}_{10,k}$) | Long-Haul Share ($>15\text{ km}$) | Tonnage Haul ($\text{TII}_k$) | Haul Multiplier ($\text{HM}_k$) | Adjacent FPS Spacing ($S_k$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Urban (Class-I Cities, $\ge 100\text{k}$)** | 5,028 | 6.27 km | 18.34 km | 8.39% | 6.94 km | $1.00\times$ | 0.24 km |
| **Semi-Urban (Statutory Towns, $<100\text{k}$)** | 5,591 | 16.94 km | 46.51 km | 53.26% | 16.46 km | $2.37\times$ | 0.43 km |
| **Rural Sector (Development Blocks)** | 63,291 | 17.91 km | 51.61 km | 56.46% | 18.13 km | $2.61\times$ | 0.94 km |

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
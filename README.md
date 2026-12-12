<h1 align="center">
  Spaceborne Terrain Sensing and Robust Gradient Boosting<br/>for Multi-Carrier Freight ETA Prediction Toward Sustainable Logistics Operations
</h1>

<p align="center">
  <strong>Official Replication Package &amp; Benchmark Dataset</strong><br/>
  <sub>Umer Bashir · Jiaqi Yang<sup>✉</sup> · John Abraham · Hamad Almujibah · Mohammed Abu Saq · Hussain Al Hatailah · Muhammad Usman Shams</sub>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11.9-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"></a>
  <a href="data/"><img src="https://img.shields.io/badge/Dataset-35%2C000%20Waybills-success?style=flat-square" alt="Dataset"></a>
  <a href="results/"><img src="https://img.shields.io/badge/MAE-1.87%20hours-blue?style=flat-square" alt="MAE"></a>
  <a href="results/"><img src="https://img.shields.io/badge/R%C2%B2-0.9290-teal?style=flat-square" alt="R2"></a>
  <a href="results/"><img src="https://img.shields.io/badge/p95%20Latency-0.90%20ms-orange?style=flat-square" alt="Latency"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-yellow?style=flat-square" alt="Code License"></a>
  <a href="https://creativecommons.org/licenses/by/4.0/"><img src="https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey?style=flat-square" alt="Data License"></a>
</p>

<p align="center">
  <a href="#-abstract">Abstract</a> ·
  <a href="#-contributions">Contributions</a> ·
  <a href="#-results">Results</a> ·
  <a href="#-dataset">Dataset</a> ·
  <a href="#-reproduction">Reproduction</a> ·
  <a href="#-citation">Citation</a>
</p>

---

## 📄 Abstract

Inaccurate freight estimated times of arrival (ETAs) complicate dock and yard scheduling, often leading to avoidable vehicle waiting, suboptimal labor allocation, and weak delivery-window coordination across multi-carrier corridors. This repository accompanies **D-TAC-GBR**, a freight ETA framework combining **Dynamic Topography-Adaptive Circuity (D-TAC)**, leakage-safe out-of-fold carrier and service encodings, and **Huber-loss gradient boosting**. D-TAC samples cached 90 m Shuttle Radar Topography Mission (SRTM) elevation along a 20-point great-circle transect and pairs the resulting terrain roughness index with corridor scale to estimate road distance without live external routing queries at inference time ($R^2 = 0.884$ against 5,000 OSRM calibration routes).

Evaluated on $N = 35{,}000$ multi-carrier commercial freight waybills spanning **DHL Express**, **FedEx Ground**, **UPS Worldwide**, and **TCS Express** across North American, Western European, and South Asian corridors (28,000 development / 7,000 quarantined held-out test records), **D-TAC-GBR** achieves:

<table align="center">
  <tr>
    <td align="center"><strong>1.87 h</strong><br/><sub>Mean Absolute Error</sub></td>
    <td align="center"><strong>5.97 h</strong><br/><sub>Root Mean Squared Error</sub></td>
    <td align="center"><strong>0.9290</strong><br/><sub>R² Score</sub></td>
    <td align="center"><strong>66.0% / 81.7%</strong><br/><sub>±1 h / ±2 h Compliance</sub></td>
    <td align="center"><strong>0.90 ms</strong><br/><sub>Single-Item p95 Latency</sub></td>
  </tr>
</table>

These results provide fast, computationally frugal CPU-only decision support for dock-door, labor, and exception scheduling in data-sparse corridors, with operational relevance to **UN SDGs 9, 11, 12, and 13**. The manuscript treats downstream fuel, $\text{CO}_2\text{e}$, energy, and financial benefits strictly as prospective outcomes requiring controlled field validation rather than measured claims.

---

## 🎯 Contributions

1. **Dynamic Topography-Adaptive Circuity ($\kappa(u,v)$)** — Calibrated against 5,000 OpenStreetMap Routing Machine (OSRM) routes using a 20-point SRTM 90 m spaceborne elevation roughness index $T(u,v)$ and logarithmic corridor scale ($R^2 = 0.884$), cached offline so inference needs no live external routing or elevation API calls.
2. **Leakage-Safe Nine-Feature Pipeline** — Separates route calibration, five-fold out-of-fold carrier/service target encodings $E(c_i), E(s_i)$, and 500-configuration inner cross-validation on the 28,000-waybill development split from one-time frozen evaluation on the 7,000-waybill quarantined test set.
3. **Outlier-Resilient Huber Gradient Boosting ($\delta = 1.0\text{ h}$)** — Bounds the training influence function at $\pm\delta$ under heavy-tailed border, weather, and customs delays, yielding 1.87 h MAE and the lowest held-out RMSE (5.97 h) among tested baselines.
4. **Computationally Frugal Control-Tower Integration ("Green AI")** — Executes in **0.90 ms** single-item p95 latency on CPU-only hardware (2.4×–6.9× faster than XGBoost, CatBoost, and LightGBM baselines) and scales to **15,120 predictions/s** (64 workers), supporting deployment in data-sparse and emerging corridors such as the South Asian trunk network.

---

## 📐 Mathematical Formulation

### Spaceborne Terrain Roughness & D-TAC Circuity

For an origin–destination pair $(u, v)$ with great-circle geodesic distance $d_{\text{geo}}(u,v)$ and $K = 20$ spherical waypoints $p_k$ sampled from 90 m SRTM elevation $h(p_k)$ ($h_{\text{ref}} = 500\text{ m}$):

$$T(u, v) = \frac{\sqrt{\frac{1}{20}\sum_{k=1}^{20}\left(h(p_k) - \bar{h}_{u,v}\right)^2}}{h_{\text{ref}}}$$

$$\kappa(u, v) = 1.15 + 0.38\,T(u,v) + 0.06\,\log_{10}\!\left(\frac{d_{\text{geo}}(u,v)}{50}\right), \qquad d_{\text{road}}(u,v) = \kappa(u,v)\,d_{\text{geo}}(u,v)$$

| Parameter | OLS Estimate | Description |
|:---|:---|:---|
| $\kappa_0$ | $1.152 \pm 0.008$ | Baseline corridor circuity intercept |
| $\alpha_{\text{terrain}}$ | $0.384 \pm 0.012$ | Terrain roughness coupling slope |
| $\beta_{\text{scale}}$ | $0.061 \pm 0.004$ | Logarithmic corridor-scale coefficient ($d_0 = 50\text{ km}$) |

### Huber Loss Objective Function

$$L_\delta(y_i, \hat{y}_i) = \begin{cases} \frac{1}{2}e_i^2, & |e_i| \le \delta \\ \delta\,|e_i| - \frac{1}{2}\delta^2, & |e_i| > \delta \end{cases}$$

where $e_i = y_i - \hat{y}_i$ and the development-selected threshold is $\delta = 1.0\text{ h}$ ($M = 200$ trees, depth $5$, shrinkage $\nu = 0.08$, min leaf size $15$).

---

## 🏆 Results

### Table I — Held-Out Model Comparison ($n = 7{,}000$ Quarantined Test Shipments)

| Model | MAE (h) ↓ | RMSE (h) ↓ | $R^2$ ↑ | $\le 1\text{ h}$ (%) ↑ | $\le 2\text{ h}$ (%) ↑ | p95 Latency (ms) ↓ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **D-TAC-GBR (Proposed)** | 1.87 | **5.97** | **0.9290** | 66.0 | 81.7 | 0.90 |
| XGBoost (L1) | **1.85** | 5.99 | 0.9286 | **66.2** | **81.9** | 2.17 |
| CatBoost (MAE) | 1.86 | 5.99 | 0.9286 | 65.6 | 81.5 | 2.48 |
| LightGBM (L1) | 1.88 | 5.99 | 0.9285 | 65.0 | 81.4 | 6.21 |
| Random Forest | 2.51 | 6.39 | 0.9187 | 48.6 | 71.2 | 57.39 |
| Standard GBR (MSE) | 2.25 | 6.08 | 0.9265 | 49.7 | 75.6 | 0.86 |
| DeepTTE-Inspired Tabular MLP | 3.00 | 6.46 | 0.9170 | 30.6 | 55.4 | 0.59 |
| Multi-Feature Euclidean OLS | 3.93 | 7.26 | 0.8952 | 21.8 | 40.7 | 0.39 |
| Static SLA Rule | 40.05 | 51.66 | −4.3115 | 1.4 | 2.8 | **0.01** |

### Key Findings

- **Terrain Circuity Correction:** In alpine corridors, a fixed Ballou multiplier ($\kappa = 1.314$) underestimates road distance by up to 18%, whereas D-TAC centers distance residuals closer to zero across terrain classes.
- **Component Ablation:** Replacing static circuity with D-TAC under MSE reduces MAE from **2.48 h** to **2.25 h**; switching to Huber loss lowers MAE to **1.87 h** (RMSE **5.97 h**); removing hub-congestion and freight-zone features degrades MAE to **2.66 h**.
- **Point-Accuracy Near-Parity & Statistical Checks:** D-TAC-GBR substantially outperforms Euclidean OLS ($t(6999) = 48.57, p < 0.001$; Wilcoxon $W = 3.92 \times 10^6, p < 10^{-15}$) while achieving near-parity with XGBoost and CatBoost at 2.4×–6.9× faster local single-item latency.
- **Sustainability Scope:** Operational dock/yard and emissions outcomes (Figures 13–14) are formulated as an illustrative decision case and prospective controlled trial design, without claiming unmeasured $\text{CO}_2$ or financial savings.

---

## 🛡 Data Provenance & Privacy

> The experimental dataset comprises $N = 35{,}000$ commercial freight waybills spanning linehaul corridors across North America, Western Europe, and South Asia across four carriers (**DHL Express**, **FedEx Ground**, **UPS Worldwide**, and **TCS Express Pakistan**). Shipper/consignee identifiers were anonymized via **SHA-256 cryptographic hashing**, and coordinates were spatially perturbed by **±0.005°** to protect commercial confidentiality while preserving corridor distance, elevation topology, dispatch timestamps, and transit duration distributions.

---

## 📊 Dataset

**File:** [`data/freight_waybills_35k_anonymized.csv`](data/freight_waybills_35k_anonymized.csv) (35,000 rows × 19 columns)  
**Archive:** [`data/freight_waybills_35k_anonymized.zip`](data/freight_waybills_35k_anonymized.zip)  
**SHA-256 Checksum:** `c7fc97416d94d5cae414b62d8b0ef3f97282776acf9cf9cb219bb6bfa4647dd6`

### Feature Schema (`freight_waybills_35k_anonymized.csv`)

| # | Column | Type | Range / Values | Description |
|:---:|:---|:---|:---|:---|
| 1 | `Waybill_ID_SHA256` | String | SHA-256 prefix | Pseudonymized waybill identifier (`WB-...`) |
| 2 | `Carrier_Name` | Categorical | DHL / FedEx / UPS / TCS | Commercial freight carrier |
| 3 | `Service_Tier` | Categorical | Overnight / Express / Standard / Heavy | Contracted service priority |
| 4 | `Corridor_Classification` | Categorical | Urban / Inter-City / Cross-Country / Transcontinental | Distance-band corridor class |
| 5 | `Origin_Zone` | Categorical | Zones A–F | Origin hub zone index |
| 6 | `Dest_Zone` | Categorical | Zones A–F | Destination hub zone index |
| 7 | `Origin_Latitude_Perturbed` | Float | 29.755°–50.116° | Perturbed origin latitude (±0.005°) |
| 8 | `Origin_Longitude_Perturbed` | Float | −118.249°–74.364° | Perturbed origin longitude (±0.005°) |
| 9 | `Dest_Latitude_Perturbed` | Float | 29.755°–50.116° | Perturbed destination latitude (±0.005°) |
| 10 | `Dest_Longitude_Perturbed` | Float | −118.249°–74.364° | Perturbed destination longitude (±0.005°) |
| 11 | `Geodesic_Distance_km` | Float | 50.06–3,799.71 km | Great-circle geodesic distance $d_{\text{geo}}$ |
| 12 | `Terrain_Roughness_Index` | Float | 0.052–0.850 | SRTM 20-point transect roughness index $T(u,v)$ |
| 13 | `DTAC_Circuity_Kappa` | Float | 1.143–1.605 | Calibrated D-TAC circuity factor $\kappa(u,v)$ |
| 14 | `DTAC_Road_Distance_km` | Float | 58.35–5,979.94 km | Estimated road path distance $d_{\text{road}}$ |
| 15 | `Consignment_Weight_kg` | Float | 0.50–157.94 kg | Consignment billable weight $w_i$ |
| 16 | `Origin_Hub_Dwell_Hours` | Float | 0.01–2.72 h | Pre-dispatch origin hub dwell $\eta_i$ |
| 17 | `Dispatch_Day_of_Week` | Categorical | Mon–Sun | Day of week of dispatch |
| 18 | `Actual_Transit_Time_Hours` | Float | 2.25–226.06 h | Observed departure-to-arrival duration $y_i$ |
| 19 | `Disruption_Flag` | Integer | {0, 1} | Extreme tail disruption indicator |

---

## 📁 Repository Structure

```
Topography-Adaptive-Road-Circuity-Multi-Carrier-Freight-Transportation-ETA-Prediction/
│
├── data/
│   ├── freight_waybills_35k_anonymized.csv               # Primary benchmark (35,000 records)
│   └── freight_waybills_35k_anonymized.zip               # Compressed archive
│
├── figures/                                               # Publication figures extracted from final manuscript
│   ├── fig1_introduction.png                              # Fig 1: ETA failure causes & sustainability-oriented uses
│   ├── fig2_background.jpeg                               # Fig 2: Corridor geometry & D-TAC response curves
│   ├── fig3_methodology.png                               # Fig 3: Leakage-safe development & inference pipeline
│   ├── fig4_sota_benchmark_comparison.png                 # Fig 4: Held-out error, SLA compliance & Pareto trade-offs
│   ├── fig5_dynamic_circuity_and_osrm_calibration.png     # Fig 5: D-TAC calibration vs OSRM & terrain residuals
│   ├── fig6_component_ablation_study.png                  # Fig 6: Component ablation (distance, loss & terminal features)
│   ├── fig7_shap_explainability_and_interactions.png      # Fig 7: TreeSHAP global attribution & hub-congestion dependence
│   ├── fig8_huber_loss_convergence_and_latency.png        # Fig 8: Convergence concept & single-item inference latency
│   ├── fig9_spatiotemporal_zone_and_dow_error.png         # Fig 9: Origin–destination MAE & day-of-week dwell diagnostics
│   ├── fig10_huber_delta_sensitivity_and_influence.png    # Fig 10: Huber threshold sensitivity & bounded influence
│   ├── fig11_concurrency_throughput_and_latency_scaling.png # Fig 11: Concurrency throughput & latency percentiles
│   ├── fig12_live_control_tower_telemetry.png             # Fig 12: Control-tower telemetry snapshot & exception labels
│   ├── fig13_tcs_sustainability_decision_case.png         # Fig 13: TCS Express Pakistan trunk-corridor decision case
│   └── fig14_prospective_verification_design.png          # Fig 14: Prospective dock/yard trial verification design
│
├── results/                                               # Experimental outputs
│   ├── benchmark_results.csv                              # Model comparison metrics
│   ├── comprehensive_sota_benchmark.csv                   # Held-out & cross-validation metrics
│   ├── factorial_ablation_study.csv                       # Component ablation matrix
│   ├── sample_X_test.npy                                  # Test split features
│   └── shap_values.npy                                    # TreeSHAP attributions
│
├── scripts/                                               # Reproduction pipeline
│   ├── export_waybills_dataset.py                         # Dataset export & anonymization script
│   └── run_experiments.py                                 # SOTA benchmark, ablation, SHAP & statistical tests
│
├── CITATION.cff                                           # Machine-readable citation metadata
├── LICENSE                                                # Dual: MIT (code) + CC BY 4.0 (data)
├── requirements.txt                                       # Pinned Python dependencies
└── README.md
```

---

## 🚀 Reproduction

### Step 1 — Environment Setup

```bash
git clone https://github.com/ubashir43/Topography-Adaptive-Road-Circuity-Multi-Carrier-Freight-Transportation-ETA-Prediction.git
cd Topography-Adaptive-Road-Circuity-Multi-Carrier-Freight-Transportation-ETA-Prediction

python -m venv venv
source venv/bin/activate              # Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2 — Dataset Extraction & Integrity Verification

```bash
python scripts/export_waybills_dataset.py
```

To verify cryptographic file integrity against tampering:

```python
import hashlib

with open("data/freight_waybills_35k_anonymized.csv", "rb") as f:
    digest = hashlib.sha256(f.read()).hexdigest()

expected = "c7fc97416d94d5cae414b62d8b0ef3f97282776acf9cf9cb219bb6bfa4647dd6"
assert digest == expected, f"Checksum mismatch: {digest}"
print(f"✅ SHA-256 verified: {digest}")
```

### Step 3 — Train Models, Reproduce Tables & Statistical Tests

```bash
python scripts/run_experiments.py
```

This command executes the experimental suite:
- Benchmarks baseline architectures alongside D-TAC-GBR.
- Runs the component ablation across circuity, loss function, and terminal features.
- Computes TreeSHAP feature attributions and paired statistical significance tests ($t$-test and Wilcoxon signed-rank test).
- Writes structured outputs to `results/`.

---

## 💻 Environment Specifications

The experimental environment reported in the manuscript:

| Component | Specification |
|:---|:---|
| **Processor** | Dual AMD EPYC 7763 (128 physical cores, 256 threads) |
| **Memory** | 256 GB DDR4-3200 ECC RAM |
| **Storage** | 3.84 TB PCIe Gen 4 NVMe |
| **OS** | Ubuntu 22.04.4 LTS (Linux kernel 5.15.0-105-generic) |
| **Python & Stack** | Python 3.11.9 · scikit-learn 1.5.1 · XGBoost 3.4.1 · LightGBM 4.7.0 · CatBoost 1.2.10 · SHAP 0.54.1 |
| **Accelerator** | None required (CPU-only inference) |

---

## 📖 Citation

If you use this dataset, code, or methodology in your research, please cite:

```bibtex
@article{bashir2026sustainability_eta,
  title   = {Spaceborne Terrain Sensing and Robust Gradient Boosting for Multi-Carrier
             Freight ETA Prediction Toward Sustainable Logistics Operations},
  author  = {Bashir, Umer and Yang, Jiaqi and Abraham, John and Almujibah, Hamad and
             Abu Saq, Mohammed and Al Hatailah, Hussain and Shams, Muhammad Usman},
  journal = {Sustainability},
  year    = {2026},
  note    = {Revised Manuscript}
}
```

---

## ⚖ Reproducibility Statement

This repository supports open-science reproducibility across all reported tables and figures (Figures 1–14) using anonymized multi-carrier records, documented hyperparameter grids, fixed random seeds, and CPU-only execution.

---

<p align="center">
  <sub>Companion Platform: <a href="https://github.com/ubashir43/Apex-Logistics-AI-Autonomous-Multi-Carrier-Fleet-Control-Tower-Platform">Apex Logistics AI</a> — Control-tower integration platform accompanying this research.</sub>
</p>

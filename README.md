# 🧬 Obesity Level Prediction — Probability & Statistics Project

> A data science project using **Python**, **Multiple Linear Regression**, and **Random Forest** to predict **body weight** from lifestyle and physiological factors. Dataset: 2,111 observations · 17 variables · sourced from Kaggle.

---



---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Dependent & Independent Variables](#dependent--independent-variables)
- [Dataset](#dataset)
- [Tasks Summary](#tasks-summary)
- [Models & Results](#models--results)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Key Findings](#key-findings)
- [Tools & Libraries](#tools--libraries)

---

## Project Overview

This project investigates the **determinants of body weight** (obesity) using statistical and machine learning methods. The analysis follows a structured pipeline:

1. Data collection and encoding from a Kaggle obesity dataset
2. Descriptive statistics for all 17 variables
3. Visual diagnostics — box plots and scatter plots
4. Model estimation — MLR and Random Forest Regressor
5. Model comparison using MSE, RMSE, and R²

---

## Dependent & Independent Variables

**Dependent Variable:** `Weight` (body weight in kg)

After OLS significance testing at α = 0.05, **13 independent variables** were retained (insignificant predictors dropped):

| Variable | Description | Encoding |
|---|---|---|
| `Gender` | Biological sex | Female = 0, Male = 1 |
| `Age` | Age in years | Continuous |
| `Height` | Height in metres | Continuous |
| `family_history_with_overweight` | Family obesity history | no = 0, yes = 1 |
| `FAVC` | Frequent consumption of high-calorie food | no = 0, yes = 1 |
| `FCVC` | Frequency of vegetable consumption | Continuous (1–3) |
| `NCP` | Number of main meals per day | Continuous |
| `CAEC` | Eating between meals | no=0, Sometimes=1, Frequently=2, Always=3 |
| `CH2O` | Daily water intake (litres) | Continuous |
| `SCC` | Monitors calorie consumption | no = 0, yes = 1 |
| `FAF` | Physical activity frequency | Continuous (0–3) |
| `TUE` | Time using technology devices (hours) | Continuous (0–2) |
| `MTRANS` | Mode of transportation | Walking=0, Bike=1, Motorbike=2, Public=3, Auto=4 |

> `SMOKE` and `CALC` were dropped (p > 0.05).  
> `NObeyesdad` (obesity category label) was excluded to prevent **data leakage**.

---

## Dataset

| Property | Value |
|---|---|
| **Source** | Kaggle — Obesity Levels Dataset |
| **File** | `obesity.csv` |
| **Observations** | 2,111 rows |
| **Variables** | 17 columns (16 features + 1 DV) |
| **Missing Values** | None (after `dropna()`) |
| **Countries** | Mexico, Peru, Colombia (Latin America) |

---

## Tasks Summary

### Task 1 — Data Collection & Encoding
- Loaded `obesity.csv` from Kaggle
- Applied binary, ordinal, and numeric encoding to categorical variables
- Ran full OLS to identify statistically significant predictors (α = 0.05)
- Final model: **13 independent variables**, 2,111 observations

### Task 2 — Summary Statistics
All 17 variables described with: Mean, Median, Mode, Std Dev, Min, Q1, Q2, Q3, Max, IQR

Key highlights:
- **Weight**: Mean = 86.59 kg, Median = 83.0 kg, range 39–173 kg
- **Age**: Mean = 24.3 years, Median = 23.0, range 14–61
- **Height**: Mean = 1.70 m, relatively symmetric
- **SMOKE**: Mean = 0.02 — only 2% of sample are smokers

> 📄 Full output: `task2_summary_stats.csv`

### Task 3 — Box & Whisker Plots
- One diagram with all 13 significant IVs, each in a distinct color
- Outliers identified in: `Age`, `Weight`, `NCP`, `CH2O`, `FAF`, `TUE`

> 📊 Output: `task3_boxplots.png`

### Task 4 — Scatter Plot Grid
- 4×4 grid of scatter plots: each independent variable vs. `Weight`
- Positive correlations: `Height`, `Age`, `FAVC`, `family_history_with_overweight`
- Negative correlations: `FAF` (physical activity), `SCC` (calorie monitoring)

> 📊 Output: `task4_scatter.png`

### Task 5 — Model Estimation & Comparison
Two models trained on 80/20 train-test split (`random_state=42`):
- **Multiple Linear Regression** (statsmodels OLS + sklearn)
- **Random Forest Regressor** (sklearn, 100 estimators)

---

## Models & Results

### Performance Comparison

| Metric | Multiple Linear Regression | Random Forest |
|---|---|---|
| **MSE** | 325.93 | 72.87 |
| **RMSE (kg)** | 18.05 kg | 8.54 kg |
| **R²** | 0.5378 (53.78%) | **0.8966 (89.66%)** |

### MLR Equation (simplified)

```
Weight = β₀ + β₁·Gender + β₂·Age + β₃·Height + β₄·family_history
       + β₅·FAVC + β₆·FCVC + β₇·NCP + β₈·CAEC + β₉·CH2O
       + β₁₀·SCC + β₁₁·FAF + β₁₂·TUE + β₁₃·MTRANS + ε
```

### Conclusion
The **Random Forest model significantly outperforms MLR** — its R² of 89.66% vs 53.78% and an RMSE nearly half that of MLR (8.54 vs 18.05 kg) confirm that body weight is driven by **non-linear interactions** among lifestyle factors that linear regression cannot fully capture.

> 📊 Visual comparisons: `task5_actual_vs_predicted.png`, `task5_scatter_predicted_actual.png`,  
> `task5_residuals.png`, `task5_feature_importance.png`, `task5_metrics_bar.png`

---

## Project Structure

```
i240623_i240717_i240584/
│
├── obesity.csv                        # Raw dataset (2,111 × 17)
├── analysis.py                        # Full Python analysis script (all 5 tasks)
│
├── task2_summary_stats.csv            # Summary statistics output (17 variables)
│
├── task3_boxplots.png                 # Box & Whisker plots (13 IVs, color-coded)
├── task4_scatter.png                  # Scatter plot grid (each IV vs Weight)
│
├── task5_correlation_heatmap.png      # Correlation matrix — 13 IVs + Weight
├── task5_actual_vs_predicted.png      # MLR & RF: actual vs predicted weight
├── task5_scatter_predicted_actual.png # Scatter: predicted vs actual (both models)
├── task5_residuals.png                # Residual plots
├── task5_feature_importance.png       # Random Forest feature importances
├── task5_metrics_bar.png              # MSE / RMSE / R² bar chart comparison
├── task5_comparison.csv               # Numeric metrics table (MLR vs RF)
│
├── Latex.zip                          # LaTeX source files for the report
└── Report.pdf                         # Final compiled project report (PDF)
```

---

## How to Run

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn statsmodels scikit-learn scipy
```

### Run the full analysis

```bash
# Make sure obesity.csv is in the same directory as analysis.py
python analysis.py
```

This will:
1. Load and encode the dataset
2. Print OLS significance tests and select final predictors
3. Print summary statistics for all 17 variables
4. Generate and save all plots (`task3_*`, `task4_*`, `task5_*`)
5. Train MLR and Random Forest models and print evaluation metrics
6. Save `task2_summary_stats.csv` and `task5_comparison.csv`

---

## Key Findings

- **Height** is the strongest single predictor of weight (highest RF feature importance)
- **Family history of overweight** significantly increases predicted weight
- **Physical activity frequency (FAF)** has a meaningful negative effect — more exercise → lower weight
- **SMOKE and CALC** were statistically insignificant (p > 0.05) and excluded from the final model
- The dataset shows **outliers** in Age, Weight, and activity-related variables
- Random Forest captures non-linear relationships and interaction effects that MLR misses

---

## Tools & Libraries

| Tool | Purpose |
|---|---|
| `pandas` | Data loading, cleaning, encoding |
| `numpy` | Numerical operations |
| `matplotlib` / `seaborn` | All visualizations |
| `statsmodels` | OLS regression, VIF, Breusch-Pagan, Durbin-Watson, Jarque-Bera |
| `scikit-learn` | MLR (sklearn), Random Forest, train-test split, cross-validation |
| `scipy` | Statistical tests |
| LaTeX | Final report typesetting |

---

## References

- Dataset: [Kaggle — Estimation of Obesity Levels Based on Eating Habits and Physical Condition](https://www.kaggle.com/datasets/estimation-of-obesity-levels-based-on-eating-habits)
- Palechor, F.M. & de la Hoz Manotas, A. (2019). *Dataset for estimation of obesity levels based on eating habits and physical condition in individuals from Colombia, Peru and Mexico.* Data in Brief, 25.

---

*Submitted for Probability & Statistics Course — Spring 2026*

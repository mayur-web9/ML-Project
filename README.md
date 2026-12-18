<div align="center">

# Cryptocurrency Volatility Forecasting

### End-to-end machine learning for seven-day market risk estimation

A time-series regression project that transforms historical cryptocurrency market data into forward-looking volatility estimates, with interpretable risk categories and a local Streamlit inference dashboard.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

**53 cryptocurrencies · 68,365 model-ready observations · 16 features · 7-day forecast horizon**

[Overview](#overview) · [Pipeline](#machine-learning-pipeline) · [Results](#model-performance) · [Visualizations](#exploratory-data-analysis) · [Reproduce](#reproduce-locally) · [Documentation](#technical-documentation)

</div>

---

## Overview

Cryptocurrency markets exhibit substantial price variation, and anticipating periods of elevated volatility can support risk analysis. This project estimates the realized volatility of daily logarithmic returns over the next seven observations using information available at the forecast date.

The primary task is **regression**, not cryptocurrency price prediction. A secondary Low/Medium/High volatility classification is derived from the same regression output to make the results easier to interpret.

| Dataset & scope | Recorded value |
| --- | ---: |
| Historical period | 2013–2022 |
| Original cryptocurrency count | 56 |
| Retained cryptocurrencies | 53 |
| Cleaned observations | 72,781 |
| Feature-engineered observations | 68,365 |
| Model input features | 16 |
| Forecast window | 7 daily observations |

## Machine learning pipeline

```mermaid
flowchart LR
    A[Historical OHLCV and market cap] --> B[Cleaning and validation]
    B --> C[Time-series feature engineering]
    C --> D[Exploratory data analysis]
    C --> E[Chronological per-coin split]
    E --> F[Training-only scaling]
    F --> G[Model comparison and tuning]
    G --> H[Evaluation and artifacts]
    H --> I[Streamlit inference]
```

1. **Preprocessing:** Sort observations per cryptocurrency, forward-fill missing numeric values within each coin, remove invalid prices and duplicate dates, and retain coins with sufficient history.
2. **Feature engineering:** Compute historical returns, rolling statistics, momentum, technical indicators and liquidity-related features. Construct the future seven-day volatility target separately.
3. **Modeling:** Compare Linear Regression, Random Forest and Gradient Boosting. Use an 80/20 chronological split per coin, fit the scaler on training data, and tune Random Forest with randomized search and grouped cross-validation.
4. **Evaluation:** Report RMSE, MAE, R², feature importance and classification-style metrics. Serialize the model and preprocessing artifacts for local inference.

### Feature engineering

| Feature group | Inputs |
| --- | --- |
| Return & volatility | Log return; rolling return means and standard deviations over 7, 14 and 30 days |
| Trend | Price-to-moving-average ratios over 7, 14 and 30 days |
| Range | 14-day average true range (ATR); 20-day Bollinger Band width |
| Liquidity | Volume change; volume-to-market-cap ratio and its 7-day average |
| Market capitalization | Market-cap rate of change |

The target is the standard deviation of the **following seven daily log returns**. Features use historical/current observations. The inference interface maps predictions to Low, Medium or High regimes using training-derived tertile thresholds.

## Model performance

The following metrics are recorded in the repository's original evaluation reports; they have not been independently recomputed for this README.

| Model | RMSE ↓ | MAE ↓ | R² ↑ |
| --- | ---: | ---: | ---: |
| Linear Regression | 0.08658 | 0.02705 | -0.09621 |
| Random Forest | 0.07854 | 0.02427 | 0.09800 |
| Gradient Boosting | 0.07855 | 0.02425 | 0.09768 |
| **Tuned Random Forest** | **0.07842** | **0.02401** | **0.10066** |

| Additional result | Recorded value |
| --- | ---: |
| RMSE reduction versus linear baseline | 9.42% |
| Derived classification accuracy | 59.25% |
| Macro-F1 | 0.5915 |

The tuned Random Forest has the lowest recorded RMSE. Recent rolling volatility is the most important feature group. The modest R² and classification results demonstrate limited predictive signal rather than high-confidence market forecasting.

[Model comparison CSV](submission/submission/Documentation/supporting_metrics/model_comparison.csv) · [Classification report](submission/submission/Documentation/supporting_metrics/classification_report.txt) · [Feature importance](submission/submission/Documentation/supporting_metrics/feature_importance.csv)

## Exploratory data analysis

<table>
  <tr>
    <td width="50%"><strong>Volatility across cryptocurrencies</strong><br/><img src="submission/submission/Documentation/plots/volatility_by_coin.png" alt="Volatility by cryptocurrency" width="100%" /></td>
    <td width="50%"><strong>Forecast target distribution</strong><br/><img src="submission/submission/Documentation/plots/target_distribution.png" alt="Future volatility target distribution" width="100%" /></td>
  </tr>
  <tr>
    <td><strong>Feature correlation</strong><br/><img src="submission/submission/Documentation/plots/correlation_heatmap.png" alt="Feature correlation heatmap" width="100%" /></td>
    <td><strong>Liquidity vs. volatility</strong><br/><img src="submission/submission/Documentation/plots/liquidity_vs_volatility.png" alt="Liquidity and realized volatility" width="100%" /></td>
  </tr>
</table>

[Full EDA report](submission/submission/Documentation/EDA_Report.md) · [Bitcoin price trend](submission/submission/Documentation/plots/bitcoin_price_trend.png)

## Streamlit inference dashboard

The local demo supports two modes:

- **Historical exploration:** Select a cryptocurrency and date to compare the predicted seven-day volatility with its observed value.
- **Manual feature input:** Enter market-derived features and generate an estimated volatility value and risk category.

The interface loads the serialized estimator, scaler, feature ordering and class thresholds. It is a local demonstration; a public inference endpoint is not provided in this repository.

[Streamlit source](submission/submission/Source_Code/app/streamlit_app.py)

## Technology stack

| Layer | Tools |
| --- | --- |
| Language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn: Linear Regression, Random Forest, Gradient Boosting, RandomizedSearchCV, GroupKFold |
| Visualization | Matplotlib, Seaborn |
| Model persistence | Joblib, JSON |
| Inference interface | Streamlit |
| Documentation | Markdown, EDA reports, architecture and evaluation artifacts |

## Repository structure

```text
ML-Project/
└── submission/submission/
    ├── Source_Code/
    │   ├── src/
    │   │   ├── preprocessing.py
    │   │   ├── feature_engineering.py
    │   │   ├── eda.py
    │   │   └── train_model.py
    │   ├── app/streamlit_app.py
    │   ├── requirements.txt
    │   └── README.md
    └── Documentation/
        ├── EDA_Report.md
        ├── Final_Report.md
        ├── HLD.md
        ├── LLD.md
        ├── Pipeline_Architecture.md
        ├── plots/
        └── supporting_metrics/
```

## Reproduce locally

### Prerequisites

- Python 3 with `venv` and pip
- Access to the original or compatible historical dataset
- Required CSV columns: `crypto_name`, `date`, `open`, `high`, `low`, `close`, `volume`, `marketCap`

### 1. Install dependencies

```bash
git clone https://github.com/mayur-web9/ML-Project.git
cd ML-Project/submission/submission/Source_Code
python -m venv .venv
```

Activate the virtual environment:

```bash
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure data and output paths

**The raw dataset and trained model artifacts are not included in the current repository tree.** Obtain the source dataset separately; its download URL is not recorded in the available project files.

The current scripts contain absolute paths under `/home/claude/`. Before running them on your own machine, update the path constants to reference your local dataset and a consistent project directory. In `Source_Code`, use the following layout:

```text
Source_Code/
├── data/dataset.csv
├── data/clean_dataset.csv      # generated by preprocessing
├── data/featured_dataset.csv   # generated by feature engineering
├── models/                     # generated by training
├── reports/                    # generated metrics
└── plots/                      # generated EDA figures
```

Update `RAW_PATH`, `CLEAN_PATH`, `FEATURED_PATH`, `MODELS_DIR`, `REPORTS_DIR`, `PLOTS_DIR` and the EDA report output path as applicable. Keep the generated `data/` and `models/` directories under `Source_Code` because the Streamlit application resolves them relative to its own location.

### 3. Run the pipeline

From `Source_Code/`, after completing the path configuration:

```bash
# Create output directories if needed before EDA.
python -c "from pathlib import Path; [Path(p).mkdir(exist_ok=True) for p in ('data','models','reports','plots')]"
python src/preprocessing.py
python src/feature_engineering.py
python src/eda.py
python src/train_model.py
streamlit run app/streamlit_app.py
```

The saved metrics in `Documentation/supporting_metrics/` can be examined without running the training pipeline. Reproducing the reported scores requires the same dataset, preprocessing and compatible dependencies.

## Limitations & next steps

- Seven-day forward labels may overlap the train/test boundary; a purged walk-forward split is a planned validation improvement.
- Model-family selection currently consults the test RMSE. A separate validation set and untouched final test set would provide a stronger evaluation.
- GroupKFold by coin does not replace time-aware validation. Compare against a persistence baseline and evaluate across market regimes.
- Market history alone omits sentiment, macroeconomic, order-book and on-chain factors.
- Portable paths, dataset provenance, pinned dependencies, automated tests and experiment tracking would improve reproducibility.

This project is a research and learning implementation, not an investment recommendation or production trading system.

## Technical documentation

| Document | Coverage |
| --- | --- |
| [Final report](submission/submission/Documentation/Final_Report.md) | Objective, methodology, evaluation and interpretation |
| [EDA report](submission/submission/Documentation/EDA_Report.md) | Data exploration and findings |
| [High-level design](submission/submission/Documentation/HLD.md) | System architecture |
| [Low-level design](submission/submission/Documentation/LLD.md) | Component-level implementation |
| [Pipeline architecture](submission/submission/Documentation/Pipeline_Architecture.md) | Data and ML execution flow |
| [Source code](submission/submission/Source_Code) | Implementation and dependency list |

## Author

**Mayur Patil** · Full-Stack Software Engineering · Applied Machine Learning & AI Integration

[GitHub](https://github.com/mayur-web9) · [LinkedIn](https://www.linkedin.com/in/mayurpatil-ac)

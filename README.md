# Credit Risk Scorecard & Expected Loss Policy Engine

An end-to-end, industry-grade **retail credit risk scorecard** built on the *Give Me Some Credit* dataset (150,000 borrowers, ~6.64% default rate). Designed to mirror internal banking modeling standards—combining **monotonic Weight of Evidence (WoE) binning**, **Logistic Regression**, **PDO score scaling**, and an **Expected Loss–driven approval policy**.

🚀 **[Live Interactive Demo (Streamlit)](https://YOUR-STREAMLIT-APP-LINK.streamlit.app)** *(update after deploying)*

---

## 📊 Key Results & Validation

![Scorecard Validation Charts](outputs/scorecard_validation_charts.png)

| Metric | Value | Benchmark / Interpretation |
| :--- | :--- | :--- |
| **Train Gini (AUC)** | `0.3453` (`0.6726`) | Baseline discriminatory power |
| **Test Gini (AUC)** | `0.3620` (`0.6810`) | Out-of-sample ranking power (no overfitting) |
| **Test KS Statistic** | `0.2705` | Max separation between good/bad cumulative distributions |
| **PSI (Train vs. Test)** | `0.0004` | `< 0.10` confirms high score distribution stability |

### Risk Grade Segmentation & Expected Loss (Test Set — 45,000 Borrowers)
*Assumptions: Loss Given Default (LGD) = 45%, Average Exposure at Default (EAD) = ₹1,00,000*

| Risk Grade | Borrowers | Score Range | Decision Policy | Default Rate (%) | Avg Expected Loss (₹) |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **Grade A** | `11,110` | `582.1 – 620.1` | **Approve** | `2.28%` | `₹1,147` |
| **Grade B** | `11,389` | `566.6 – 582.0` | **Approve** | `4.49%` | `₹2,161` |
| **Grade C** | `11,250` | `554.6 – 566.6` | **Manual Review** | `7.41%` | `₹3,287` |
| **Grade D** | `11,251` | `507.9 – 554.6` | **Reject** | `12.53%` | `₹5,455` |

*Model achieves a **5.5x risk separation** between Grade A (2.28%) and Grade D (12.53%), reducing expected credit loss per approved loan by **₹4,308** compared to the highest-risk tier.*

---

## 🛠️ Methodology

1. **Data Hygiene & Leakage Prevention (`src/data_prep.py`)**
   - Removed impossible entries (`age < 18`) and capped extreme outliers (`RevolvingUtilizationOfUnsecuredLines`, `DebtRatio` at `5.0`).
   - Preserved missing values in `MonthlyIncome` and `NumberOfDependents` so they are binned separately rather than masked with median imputation.
   - Performed a **stratified 70/30 train/test split** *prior* to any binning or fitting.

2. **Monotonic WoE/IV Binning & Multicollinearity Check (`src/model_pipeline.py`)**
   - Used `optbinning`'s `BinningProcess` to enforce **monotonic WoE trends** and filter features by Information Value ($0.02 \le \text{IV} \le 0.50$).
   - Verified post-WoE multicollinearity using **Variance Inflation Factor (VIF)** and coefficient sign checks.

3. **PDO Scorecard Scaling**
   - Converted Logistic Regression log-odds into an additive integer points table using the standard banking convention (**600 points at 50:1 good-to-bad odds**, **PDO = 20**):
     $$\text{Factor} = \frac{20}{\ln(2)} \approx 28.85, \quad \text{Offset} = 600 - \text{Factor} \times \ln(50) \approx 487.12$$
     $$\text{Score} = \text{Offset} - \text{Factor} \times \ln(\text{odds of default})$$
   - Exported the full lookup table to `outputs/scorecard_points.csv`.

4. **Validation & Economic Framing (`src/validation.py`)**
   - Evaluated using **Gini**, **KS**, and **PSI** rather than accuracy due to severe class imbalance (~6.64% default rate).
   - Quantified credit risk in monetary terms via $\text{EL} = \text{PD} \times \text{LGD} \times \text{EAD}$ across Grades A–D.

---

## 📈 Exploratory Data Analysis Highlights
* **Class Imbalance:** 93.36% repaid (`116,810`) vs. 6.64% defaulted (`8,303`).
* **Correlation:** The three past-due delinquency features (`30–59`, `60–89`, `90+` days) showed 0.98–0.99 correlation, validating the need for IV-based selection and VIF checks.

---

## 📂 Repository Structure

```text
credit-risk-scorecard/
├── data/                  # cs-training.csv (gitignored)
├── notebooks/
│   └── 01_eda.ipynb       # Exploratory analysis & binning justification
├── src/
│   ├── data_prep.py       # Cleaning & stratified train/test split
│   ├── model_pipeline.py  # OptBinning WoE/IV, VIF check, Logistic Regression & PDO scaling
│   ├── validation.py      # Gini, KS, PSI, Grade A–D & Expected Loss simulation
│   └── app.py             # Interactive Streamlit demo
├── outputs/               # Saved model (.pkl), scorecard table (.csv), validation charts (.png)
├── requirements.txt
└── README.md

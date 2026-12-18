# Credit Risk Scorecard & Expected Loss Policy Engine

An end-to-end, industry-grade **retail credit risk scorecard** built on the *Give Me Some Credit* dataset (150,000 borrowers, ~6.7% default rate). Designed to mirror internal banking modeling standards—combining **monotonic Weight of Evidence (WoE) binning**, **Logistic Regression**, **PDO score scaling**, and an **Expected Loss–driven approval policy**.

🚀 **[Live Interactive Demo (Streamlit)](https://YOUR-STREAMLIT-APP-LINK.streamlit.app)** *(update after deploying)*

---

## 📊 Key Results & Validation

![Scorecard Validation Charts](outputs/scorecard_validation_charts.png)

| Metric | Value | Benchmark / Interpretation |
| :--- | :--- | :--- |
| **Test Gini Coefficient** | `0.XX` | Strong discriminatory power ($2 \times \text{AUC} - 1$) |
| **Test ROC-AUC** | `0.XX` | Out-of-sample ranking accuracy |
| **KS Statistic** | `0.XX` | Maximum separation between good/bad cumulative distributions |
| **PSI (Train vs. Test)** | `0.00XX` | `< 0.10` confirms score distribution stability |

### Risk Grade Segmentation & Expected Loss (Test Set)
*Assumptions: Loss Given Default (LGD) = 45%, Average Exposure at Default (EAD) = ₹1,00,000*

| Risk Grade | Score Range | Decision Policy | Default Rate (%) | Avg Expected Loss (₹) |
| :--- | :--- | :--- | :--- | :--- |
| **Grade A** | `XXX+` | **Approve** | `X.X%` | `₹X,XXX` |
| **Grade B** | `XXX – XXX` | **Approve** | `X.X%` | `₹X,XXX` |
| **Grade C** | `XXX – XXX` | **Manual Review** | `X.X%` | `₹X,XXX` |
| **Grade D** | `< XXX` | **Reject** | `X.X%` | `₹X,XXX` |

---

## 🛠️ Methodology

1. **Data Hygiene & Leakage Prevention (`src/data_prep.py`)**
   - Removed impossible entries (`age < 18`) and capped extreme outliers (`RevolvingUtilizationOfUnsecuredLines`, `DebtRatio` at `5.0`).
   - Preserved missing values in `MonthlyIncome` and `NumberOfDependents` so they are binned separately rather than masked with median imputation.
   - Performed a **stratified 70/30 train/test split** *prior* to any binning or fitting.

2. **Monotonic WoE/IV Binning & Multicollinearity Check (`src/model_pipeline.py`)**
   - Used `optbinning`'s `BinningProcess` to enforce **monotonic WoE trends** (ensuring risk increases/decreases intuitively across bins) and filter features by Information Value ($0.02 \le \text{IV} \le 0.50$).
   - Verified post-WoE multicollinearity using **Variance Inflation Factor (VIF)** and coefficient sign checks.

3. **PDO Scorecard Scaling**
   - Converted Logistic Regression log-odds into an additive integer points table using the standard banking convention (**600 points at 50:1 good-to-bad odds**, **PDO = 20**):
     $$\text{Factor} = \frac{20}{\ln(2)} \approx 28.85, \quad \text{Offset} = 600 - \text{Factor} \times \ln(50) \approx 487.12$$
     $$\text{Score} = \text{Offset} - \text{Factor} \times \ln(\text{odds of default})$$
   - Exported the full lookup table to `outputs/scorecard_points.csv`.

4. **Validation & Economic Framing (`src/validation.py`)**
   - Evaluated using **Gini**, **KS**, and **PSI** rather than accuracy due to severe class imbalance (~6.7% default rate).
   - Quantified credit risk in monetary terms via $\text{EL} = \text{PD} \times \text{LGD} \times \text{EAD}$ across Grades A–D.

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

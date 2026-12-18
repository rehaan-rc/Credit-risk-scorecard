from optbinning import BinningProcess, Scorecard
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.outliers_influence import variance_inflation_factor
import pickle

variable_names = list(X_train.columns)

# 1. Configure selection criteria (IV between 0.02 and 0.50)
selection_criteria = {
    "iv": {"min": 0.02, "max": 0.50}
}

# 2. Enforce monotonic WoE binning (required by banking regulators)
binning_fit_params = {
    col: {"monotonic_trend": "auto_asc_desc"} for col in variable_names
}

binning_process = BinningProcess(
    variable_names=variable_names,
    selection_criteria=selection_criteria,
    binning_fit_params=binning_fit_params
)

# 3. Fit Logistic Regression inside OptBinning Scorecard
estimator = LogisticRegression(solver="lbfgs", max_iter=1000)

scorecard = Scorecard(
    binning_process=binning_process,
    estimator=estimator,
    scaling_method="pdo_odds",
    scaling_method_params={
        "pdo": 20,          # Points to Double the Odds
        "odds": 50,         # Base odds (50:1 good:bad)
        "scorecard_points": 600
    }
)

scorecard.fit(X_train, y_train, show_digits=4)

# 4. Print selected features & check WoE coefficients / VIF
selected_vars = binning_process.get_support(names=True)
print(f"\nSelected features ({len(selected_vars)}):", selected_vars)

X_train_woe = binning_process.transform(X_train, metric="woe")
vif_data = pd.DataFrame({
    "Feature": X_train_woe.columns,
    "VIF": [variance_inflation_factor(X_train_woe.values, i) for i in range(X_train_woe.shape[1])]
})
print("\n--- Multicollinearity Check (VIF < 5 is ideal) ---")
print(vif_data.to_string(index=False))

# 5. Export the final Scorecard Points Table
sc_table = scorecard.table(style="summary")
sc_table.to_csv("scorecard_points.csv", index=False)
print("\n--- Scorecard Points Table (Preview) ---")
print(sc_table.head(15).to_string(index=False))

# Save model for Streamlit app later
with open("credit_scorecard.pkl", "wb") as f:
    pickle.dump(scorecard, f)

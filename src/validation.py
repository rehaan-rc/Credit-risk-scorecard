import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score
from scipy.stats import ks_2samp

# Score both Train and Test sets
train_scores = scorecard.score(X_train)
test_scores = scorecard.score(X_test)
test_probs = scorecard.predict_proba(X_test)[:, 1]

# 1. Gini Coefficient
auc_train = roc_auc_score(y_train, scorecard.predict_proba(X_train)[:, 1])
auc_test = roc_auc_score(y_test, test_probs)
gini_train = 2 * auc_train - 1
gini_test = 2 * auc_test - 1

# 2. KS Statistic
ks_stat = ks_2samp(test_probs[y_test == 0], test_probs[y_test == 1]).statistic

# 3. PSI (Population Stability Index)
def calculate_psi(expected, actual, buckets=10):
    breakpoints = np.quantile(expected, np.linspace(0, 1, buckets + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    
    expected_pct = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_pct = np.histogram(actual, bins=breakpoints)[0] / len(actual)
    
    # Avoid division by zero / log(0)
    expected_pct = np.where(expected_pct == 0, 1e-4, expected_pct)
    actual_pct = np.where(actual_pct == 0, 1e-4, actual_pct)
    
    return np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))

psi = calculate_psi(train_scores, test_scores)

print(f"Train Gini: {gini_train:.4f} (AUC: {auc_train:.4f})")
print(f"Test  Gini: {gini_test:.4f} (AUC: {auc_test:.4f})")
print(f"Test  KS:   {ks_stat:.4f}")
print(f"Train vs Test PSI: {psi:.4f} (< 0.10 = Stable)")

# 4. Segment into Risk Grades A–D & Expected Loss
results = pd.DataFrame({
    "score": test_scores,
    "default": y_test.values,
    "pd": test_probs
})

# Assign Grades based on score quartiles (D = lowest scores / highest risk)
results["grade"] = pd.qcut(
    results["score"], q=4, labels=["D (Reject)", "C (Review)", "B (Approve)", "A (Approve)"]
)

# Economics assumption: LGD = 45%, Average loan EAD = 100,000 INR
LGD = 0.45
EAD = 100_000
results["expected_loss_inr"] = results["pd"] * LGD * EAD

grade_summary = results.groupby("grade", observed=False).agg(
    borrowers=("score", "count"),
    min_score=("score", "min"),
    max_score=("score", "max"),
    default_rate_pct=("default", lambda x: x.mean() * 100),
    avg_expected_loss_inr=("expected_loss_inr", "mean")
).sort_index(ascending=False)

print("\n--- Risk Grade & Expected Loss Summary ---")
print(grade_summary.to_string())

# 5. Plot the 2 charts from your guide
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Chart A: Score distribution (Repaid vs Defaulted)
sns.histplot(
    data=results, x="score", hue="default", bins=40, stat="density",
    common_norm=False, palette={0: "#2e8b57", 1: "#d9534f"}, alpha=0.55, ax=axes[0]
)
axes[0].set_title("A. Score Separates Good and Bad Borrowers")
axes[0].set_xlabel("Credit Score (points)")
axes[0].legend(labels=["Defaulted", "Repaid"])

# Chart B: Default Rate by Grade
order = ["A (Approve)", "B (Approve)", "C (Review)", "D (Reject)"]
colors = ["#2e8b57", "#7ab648", "#f0ad4e", "#d9534f"]
plot_data = grade_summary.reindex(order)

bars = axes[1].bar(plot_data.index, plot_data["default_rate_pct"], color=colors)
axes[1].set_title("B. Default Rate by Risk Grade")
axes[1].set_ylabel("Default Rate (%)")
for bar in bars:
    h = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2, h + 0.3, f"{h:.1f}%", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig("scorecard_validation_charts.png", dpi=300)
plt.show()

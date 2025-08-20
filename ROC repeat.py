from sklearn.metrics import roc_curve, auc
import numpy as np

# Simulated ROC curve data with across datasets
np.random.seed(42)
plt.figure(figsize=(10, 6))

datasets = [
    "PestInfestation", "EastKazakh_CropHealth", "AgricultureVision_Anomalies",
    "Altum_Blueberry", "RedEdge_Palm", "Soybean_Variations", "Pumpkin_Counting"
]

for dataset in datasets:
    fpr = np.linspace(0, 1, 100)
    # Add small random variation to the true positive rate
    tpr = np.sqrt(fpr) + np.random.normal(0, 0.015, size=100)
    tpr = np.clip(tpr, 0, 1)  # Ensure values remain valid
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f"{dataset} (AUC = {roc_auc:.2f})")

# Plot baseline
plt.plot([0, 1], [0, 1], 'k--', lw=1)

# Plot settings
plt.title("ROC Curves with Fluctuations Across Agricultural Datasets")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.show()
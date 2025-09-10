import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import cm
from matplotlib.colors import rgb_to_hsv
import os

# -----------------------------
# مسیر فایل‌ها
# -----------------------------
input_file = "/home/am/Documents/AI/anaconda3/envs/ML/img/results/output_rgb1.xlsx"
out_folder = "/home/am/Documents/AI/anaconda3/envs/ML/img/results/knn_roc_thresholds"
os.makedirs(out_folder, exist_ok=True)

# -----------------------------
# بارگذاری داده‌ها
# -----------------------------
df = pd.read_excel(input_file)
rcol, gcol, bcol = "R", "G", "B"
R = df[rcol].values
G = df[gcol].values
B = df[bcol].values

# -----------------------------
# برچسب موقت heuristic
# -----------------------------
def heuristic_label(R, G, B):
    R = np.array(R)
    G = np.array(G)
    B = np.array(B)
    rule1 = (R > 120) & ((R - G) > 35) & ((R - B) > 35)
    rgb_norm = np.stack([R, G, B], axis=1)/255.0
    hsv = rgb_to_hsv(rgb_norm)
    h, s, v = hsv[:,0], hsv[:,1], hsv[:,2]
    rule2 = ((h < 0.06) | (h > 0.92)) & (s > 0.35) & (v > 0.15)
    return (rule1 | rule2).astype(int)

y = heuristic_label(R, G, B)
df["label_red"] = y

# -----------------------------
# آموزش KNN روی ویژگی R
# -----------------------------
X = R.reshape(-1,1).astype(float)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

k = 5
clf = KNeighborsClassifier(n_neighbors=k)
clf.fit(X_scaled, y)
y_pred = clf.predict(X_scaled)
y_proba = clf.predict_proba(X_scaled)[:,1]

df["knn_pred"] = y_pred
df["knn_proba"] = y_proba

# -----------------------------
# ذخیره پیش‌بینی و معیارها
# -----------------------------
df.to_excel(os.path.join(out_folder, "predictions.xlsx"), index=False)
print("✅ فایل پیش‌بینی ذخیره شد")

cmatrix = confusion_matrix(y, y_pred)
report = classification_report(y, y_pred, target_names=["NotRed","Red"], output_dict=True)
metrics_df = pd.DataFrame(report).transpose()
metrics_df.to_excel(os.path.join(out_folder, "metrics.xlsx"))
print("✅ ماتریس و معیارها ذخیره شد")

# -----------------------------
# نمودار Scatter R vs predicted probability
# -----------------------------
plt.figure(figsize=(8,4))
colors = np.array(["blue","red"])[y_pred]
plt.scatter(R, y_proba, c=colors, s=10, alpha=0.6)
plt.xlabel("R value")
plt.ylabel("Predicted probability (KNN)")
plt.title("Red Pixel Detection with KNN")
plt.tight_layout()
plt.savefig(os.path.join(out_folder, "scatter_R_prob.png"), dpi=150)
plt.show()

# -----------------------------
# ROC Curve با رنگ‌بندی Threshold
# -----------------------------
fpr, tpr, thresholds = roc_curve(y, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,6))
for i in range(0, len(thresholds), max(1,len(thresholds)//20)):
    plt.plot(fpr[i], tpr[i], marker='o', color=cm.viridis(thresholds[i]), markersize=5)
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC={roc_auc:.2f})')
plt.plot([0,1], [0,1], color='gray', lw=1, linestyle='--')
sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=0, vmax=1))
cbar = plt.colorbar(sm)
cbar.set_label("Threshold")
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve with Thresholds (KNN)')
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(out_folder, "roc_curve_thresholds.png"), dpi=150)
plt.show()

print("✅ همه نمودارها ذخیره شد در فولدر:", out_folder)

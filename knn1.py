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
from mpl_toolkits.mplot3d import Axes3D  # برای 3D plot

# -----------------------------
# مسیر فایل‌ها
# -----------------------------
input_file = "/home/am/Documents/AI/anaconda3/envs/ML/img/results/output_rgb4.xlsx"
out_folder = "/home/am/Documents/AI/anaconda3/envs/ML/img/results/knn_roc_thresholds4"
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
# ROC Curve با رنگ‌بندی Threshold اصلاح شده
# -----------------------------
fpr, tpr, thresholds = roc_curve(y, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,6))
# رسم نقاط ROC با scatter و رنگ بر اساس threshold
sc = plt.scatter(fpr, tpr, c=thresholds, cmap='viridis', s=30, label='Threshold points')
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC={roc_auc:.2f})')
plt.plot([0,1], [0,1], color='gray', lw=1, linestyle='--')
cbar = plt.colorbar(sc)
cbar.set_label("Threshold")
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve with Thresholds (KNN)')
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(out_folder, "roc_curve_thresholds.png"), dpi=150)
plt.show()

# -----------------------------
# نمودار 3D RGB Scatter بر اساس کلاس پیش‌بینی KNN
# -----------------------------
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')
colors_3d = np.array(["blue","red"])[y_pred]
ax.scatter(R, G, B, c=colors_3d, s=15, alpha=0.7)
ax.set_xlabel("R")
ax.set_ylabel("G")
ax.set_zlabel("B")
ax.set_title("3D RGB Scatter colored by KNN prediction")
plt.tight_layout()
plt.savefig(os.path.join(out_folder, "RGB_3D_scatter.png"), dpi=150)
plt.show()
print("✅ نمودار 3D RGB ذخیره شد:", os.path.join(out_folder, "RGB_3D_scatter.png"))

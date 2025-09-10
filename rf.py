import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import rgb_to_hsv
import os
from mpl_toolkits.mplot3d import Axes3D  # برای 3D plot

# -----------------------------
# مسیر فایل‌ها
# -----------------------------
input_file = "/home/am/Documents/AI/anaconda3/envs/ML/img/results/output_rgb1.xlsx"
out_folder = "/home/am/Documents/AI/anaconda3/envs/ML/img/results/rf_results1"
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
# آموزش Random Forest روی ویژگی‌های R,G,B
# -----------------------------
X = np.stack([R, G, B], axis=1).astype(float)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

rf = RandomForestClassifier(
    n_estimators=200,   # تعداد درخت‌ها
    max_depth=None,     # عمق درخت‌ها (None یعنی تا جای ممکن)
    random_state=42,
    n_jobs=-1           # استفاده از تمام هسته‌های CPU
)
rf.fit(X_scaled, y)

y_pred = rf.predict(X_scaled)
y_proba = rf.predict_proba(X_scaled)[:,1]

df["rf_pred"] = y_pred
df["rf_proba"] = y_proba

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
plt.ylabel("Predicted probability (Random Forest)")
plt.title("Red Pixel Detection with Random Forest")
plt.tight_layout()
plt.savefig(os.path.join(out_folder, "scatter_R_prob.png"), dpi=150)
plt.show()

# -----------------------------
# رسم ROC Curve با colorbar
# -----------------------------
fpr, tpr, thresholds = roc_curve(y, y_proba)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(6,6))
sc = ax.scatter(fpr, tpr, c=thresholds, cmap='viridis', s=30,
                edgecolor='k', linewidth=0.2)

ax.plot(fpr, tpr, color='darkorange', lw=2,
        label=f'ROC curve (AUC={roc_auc:.2f})')
ax.plot([0,1], [0,1], color='gray', lw=1, linestyle='--')

cbar = fig.colorbar(sc, ax=ax)
cbar.set_label("Threshold")

ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve with Thresholds (Random Forest)')
ax.legend(loc="lower right")

plt.tight_layout()
fig.savefig(os.path.join(out_folder, "roc_curve_thresholds.png"), dpi=150)
plt.show()
plt.close(fig)

# -----------------------------
# نمودار 3D RGB Scatter بر اساس کلاس پیش‌بینی RF
# -----------------------------
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')
colors_3d = np.array(["blue","red"])[y_pred]
ax.scatter(R, G, B, c=colors_3d, s=15, alpha=0.7)
ax.set_xlabel("R")
ax.set_ylabel("G")
ax.set_zlabel("B")
ax.set_title("3D RGB Scatter colored by RF prediction")
plt.tight_layout()
plt.savefig(os.path.join(out_folder, "RGB_3D_scatter.png"), dpi=150)
plt.show()
print("✅ نمودار 3D RGB ذخیره شد:", os.path.join(out_folder, "RGB_3D_scatter.png"))

# -----------------------------
# Boxplot R, G, B بر اساس کلاس پیش‌بینی RF
# -----------------------------
plt.figure(figsize=(10,5))

df_melt = pd.DataFrame({
    "R": R,
    "G": G,
    "B": B,
    "Class": y_pred
})
df_melt = pd.melt(df_melt, id_vars=["Class"], value_vars=["R","G","B"],
                  var_name="Channel", value_name="Value")

sns.boxplot(x="Channel", y="Value", hue="Class",
            data=df_melt, palette=["blue","red"])
plt.xticks([0,1,2], ["R","G","B"])
plt.xlabel("Color Channel")
plt.ylabel("Pixel Value")
plt.title("Boxplot of RGB Channels by RF Predicted Class")
plt.legend(title="Predicted Class", labels=["NotRed","Red"])
plt.tight_layout()
plt.savefig(os.path.join(out_folder, "boxplot_RGB_RF.png"), dpi=150)
plt.show()
print("✅ Boxplot RGB ذخیره شد:", os.path.join(out_folder, "boxplot_RGB_RF.png"))

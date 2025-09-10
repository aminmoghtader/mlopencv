import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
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
input_file = "/home/am/Documents/AI/anaconda3/envs/ML/img/results/output_rgb3.xlsx"
out_folder = "/home/am/Documents/AI/anaconda3/envs/ML/img/results/mlp_results3"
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
# آموزش MLP روی ویژگی R (می‌توان R,G,B هم استفاده کرد)
# -----------------------------
X = np.stack([R, G, B], axis=1).astype(float)  # می‌توانید فقط R هم بگذارید: R.reshape(-1,1)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ساخت شبکه عصبی چند لایه
mlp = MLPClassifier(hidden_layer_sizes=(32,16), activation='relu', solver='adam', max_iter=500, random_state=42)
mlp.fit(X_scaled, y)

y_pred = mlp.predict(X_scaled)
y_proba = mlp.predict_proba(X_scaled)[:,1]

df["mlp_pred"] = y_pred
df["mlp_proba"] = y_proba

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
plt.ylabel("Predicted probability (MLP)")
plt.title("Red Pixel Detection with MLP")
plt.tight_layout()
plt.savefig(os.path.join(out_folder, "scatter_R_prob.png"), dpi=150)
plt.show()

# -----------------------------
# رسم ROC Curve با colorbar صحیح و علامت‌گذاری بهترین threshold (Youden)
# -----------------------------
from sklearn.metrics import roc_curve, auc

fpr, tpr, thresholds = roc_curve(y, y_proba)
roc_auc = auc(fpr, tpr)

# محاسبه شاخص Youden برای یافتن بهترین threshold
youden_idx = np.argmax(tpr - fpr)
best_thr = thresholds[youden_idx]
best_fpr = fpr[youden_idx]
best_tpr = tpr[youden_idx]

fig, ax = plt.subplots(figsize=(6,6))
# scatter نقاط ROC با رنگ بر اساس threshold — این شیء قابل map است
sc = ax.scatter(fpr, tpr, c=thresholds, cmap='viridis', s=30, edgecolor='k', linewidth=0.2)

# رسم خط ROC اصلی (برای دید پیوسته)
ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC={roc_auc:.2f})')

# خط مرجع تصادفی
ax.plot([0,1], [0,1], color='gray', lw=1, linestyle='--')

# colorbar را از fig بگیر و محور را مشخص کن
cbar = fig.colorbar(sc, ax=ax)
cbar.set_label("Threshold")

# علامت‌گذاری بهترین نقطه (Youden)
ax.plot(best_fpr, best_tpr, marker='o', markersize=8, markeredgecolor='black', markerfacecolor='red', label=f'Best thr={best_thr:.3f}')
ax.annotate(f"thr={best_thr:.3f}", xy=(best_fpr, best_tpr), xytext=(best_fpr+0.05, best_tpr-0.05),
            arrowprops=dict(arrowstyle="->", color="black"), fontsize=9)

ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve with Thresholds (MLP)')
ax.legend(loc="lower right")

plt.tight_layout()
fig.savefig(os.path.join(out_folder, "roc_curve_thresholds.png"), dpi=150)
plt.show()
plt.close(fig)


# -----------------------------
# نمودار 3D RGB Scatter بر اساس کلاس پیش‌بینی MLP
# -----------------------------
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')
colors_3d = np.array(["blue","red"])[y_pred]
ax.scatter(R, G, B, c=colors_3d, s=15, alpha=0.7)
ax.set_xlabel("R")
ax.set_ylabel("G")
ax.set_zlabel("B")
ax.set_title("3D RGB Scatter colored by MLP prediction")
plt.tight_layout()
plt.savefig(os.path.join(out_folder, "RGB_3D_scatter.png"), dpi=150)
plt.show()
print("✅ نمودار 3D RGB ذخیره شد:", os.path.join(out_folder, "RGB_3D_scatter.png"))

# -----------------------------
# Boxplot R, G, B بر اساس کلاس پیش‌بینی MLP
# -----------------------------
plt.figure(figsize=(10,5))

# آماده‌سازی داده‌ها
df_melt = pd.DataFrame({
    "R": R,
    "G": G,
    "B": B,
    "Class": y_pred
})
df_melt = pd.melt(df_melt, id_vars=["Class"], value_vars=["R","G","B"], var_name="Channel", value_name="Value")

# رسم Boxplot
sns.boxplot(x="Channel", y="Value", hue="Class", data=df_melt, palette=["blue","red"])
plt.xticks([0,1,2], ["R","G","B"])
plt.xlabel("Color Channel")
plt.ylabel("Pixel Value")
plt.title("Boxplot of RGB Channels by MLP Predicted Class")
plt.legend(title="Predicted Class", labels=["NotRed","Red"])
plt.tight_layout()
plt.savefig(os.path.join(out_folder, "boxplot_RGB_MLP.png"), dpi=150)
plt.show()
print("✅ Boxplot RGB ذخیره شد:", os.path.join(out_folder, "boxplot_RGB_MLP.png"))

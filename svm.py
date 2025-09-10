import pandas as pd
import numpy as np
from sklearn.svm import SVC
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
input_file = "/home/am/Documents/AI/anaconda3/envs/ML/img/results/output_rgb4.xlsx"      # فایل اکسل ورودی
out_folder = "/home/am/Documents/AI/anaconda3/envs/ML/img/results/svm_full_results4"   # فولدر خروجی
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
# برچسب موقت heuristic (1=red, 0=not red)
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
# آموزش SVM روی ویژگی R
# -----------------------------
X = R.reshape(-1,1).astype(float)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
clf = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)
clf.fit(X_scaled, y)
y_pred = clf.predict(X_scaled)
y_proba = clf.predict_proba(X_scaled)[:,1]

df["svm_pred"] = y_pred
df["svm_proba"] = y_proba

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
# نمودار ۱: Scatter R vs predicted probability
# -----------------------------
plt.figure(figsize=(8,4))
colors = np.array(["blue","red"])[y_pred]  # کلاس 0=blue, 1=red
plt.scatter(R, y_proba, c=colors, s=10, alpha=0.6)
plt.xlabel("R value")
plt.ylabel("Predicted probability (SVM)")
plt.title("Red Pixel Detection with SVM (simple)")
plt.tight_layout()
plt.savefig(os.path.join(out_folder, "scatter_R_prob.png"), dpi=150)
plt.show()

# -----------------------------
# نمودار ۲: هیستوگرام R
# -----------------------------
plt.figure(figsize=(10,4))
plt.hist([R[y==0], R[y==1]], bins=30, color=['blue','red'], label=['NotRed','Red'], alpha=0.6)
plt.xlabel("R value")
plt.ylabel("Count")
plt.title("Histogram of R for Red vs NotRed pixels")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(out_folder, "hist_R.png"), dpi=150)
plt.show()

# -----------------------------
# نمودار ۳: Boxplot R
# -----------------------------
plt.figure(figsize=(6,4))
sns.boxplot(x=y, y=R, palette=["blue","red"])
plt.xticks([0,1], ["NotRed","Red"])
plt.xlabel("Class")
plt.ylabel("R value")
plt.title("Boxplot of R values per class")
plt.tight_layout()
plt.savefig(os.path.join(out_folder, "boxplot_R.png"), dpi=150)
plt.show()

# -----------------------------
# نمودار ۴: Scatter R vs G
# -----------------------------
plt.figure(figsize=(6,5))
plt.scatter(R, G, c=colors, s=10, alpha=0.6)
plt.xlabel("R value")
plt.ylabel("G value")
plt.title("Scatter plot R vs G colored by predicted class")
plt.tight_layout()
plt.savefig(os.path.join(out_folder, "scatter_RG.png"), dpi=150)
plt.show()

# -----------------------------
# نمودار ۵: ROC Curve
# -----------------------------
fpr, tpr, _ = roc_curve(y, y_proba)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(5,5))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC={roc_auc:.2f})')
plt.plot([0,1], [0,1], color='gray', lw=1, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(out_folder, "roc_curve.png"), dpi=150)
plt.show()

print("✅ همه نمودارها ذخیره شد در فولدر:", out_folder)

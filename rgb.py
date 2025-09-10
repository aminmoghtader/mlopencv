import numpy as np
from PIL import Image
import pandas as pd

def save_rgb_to_excel(image_path, excel_path="rgb_values.xlsx"):
    # 1. بارگذاری تصویر
    img = Image.open(image_path).convert("RGB")
    rgb_array = np.array(img)

    # 2. استخراج مقادیر RGB
    H, W, _ = rgb_array.shape
    pixels = rgb_array.reshape(-1, 3)  # به شکل (N, 3)

    # 3. ساخت DataFrame
    df = pd.DataFrame(pixels, columns=["R", "G", "B"])

    # 4. ذخیره در اکسل
    df.to_excel(excel_path, index=False)

    print(f"✅ مقادیر RGB در فایل '{excel_path}' ذخیره شد.")
    print("تعداد پیکسل‌ها:", len(df))

# --- اجرا ---
if __name__ == "__main__":
    save_rgb_to_excel("/home/am/Documents/AI/anaconda3/envs/ML/img/image/a4.jpg",
                       "/home/am/Documents/AI/anaconda3/envs/ML/img/results/output_rgb4.xlsx")

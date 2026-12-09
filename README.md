<p align="center">
  <img src="https://img.shields.io/badge/version-v1.0.0-blue?style=for-the-badge" alt="Version">
  <img src="https://img.shields.io/badge/F1_Score-83.4%25-green?style=for-the-badge" alt="F1">
  <img src="https://img.shields.io/badge/Python-3.11+-yellow?style=for-the-badge&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/License-MIT-red?style=for-the-badge" alt="License">
</p>



سیستم تشخیص عیوب جوش
Weld Defect Detection System



نسخه v6 | دسامبر 2026 | F1 Score: 83.4%
________________________________________________________________________________


📋 درباره پروژه
سیستم هوشمند تشخیص عیوب جوش با استفاده از یادگیری عمیق (CNN) و OpenCV. این پروژه برای اهداف آموزشی و صنعتی طراحی شده و شامل رابط کاربری کامل با توضیحات مفاهیم هوش مصنوعی است.
🎯 اهداف پروژه
•	تشخیص خودکار عیوب در تصاویر جوش صنعتی
•	ارائه ابزار آموزشی برای یادگیری مفاهیم Machine Learning
•	مقایسه روشهای CNN و OpenCV در تشخیص عیوب
•	توسعه رابط کاربری تعاملی با قابلیت
                                                                             Threshold Tuning
																		   
✨ ویژگیها
🧠 مدل CNN (ResNet-18): آموزشدیده روی 4 دیتاست صنعتی با 9,648 تصویر

🔬 الگوریتم OpenCV: Canny Edge Detection + HoughLinesP
🤝 Ensemble Method: ترکیب هوشمند CNN و OpenCV برای دقت بالاتر
🎚️ Threshold Tuning: تنظیم آستانه تصمیمگیری با نمایش زنده معیارها
🎓 رابط کاربری آموزشی: توضیحات کامل مفاهیم AI به زبان فارسی
📊 Confusion Matrix: نمایش بصری عملکرد مدل
🖼️ پشتیبانی از فرمتها: JPG, PNG, BMP
📊 عملکرد مدل
معیار	مقدار	توضیح
F1 Score	83.4%	تعادل بین Precision و Recall
Defect Recall	93.9%	درصد عیوب پیدا شده
Defect Precision	75.0%	درست بودن پیشبینیهای defect
Accuracy	82.9%	دقت کلی مدل
تعداد تصاویر تست	1,926	از 4 دیتاست مختلف

🗂️ دیتاستهای استفادهشده
مدل v6 با ترکیب 4 دیتاست صنعتی آموزش دیده است:
دیتاست	تعداد تصاویر	نوع
NEU-DET	1,800	عیوب سطح فولاد
DAGM 2007	2,600	عیوب صنعتی عمومی
Welding Defect	198	تصاویر واقعی جوش
MVTec Anomaly	5,354	15 دسته صنعتی
مجموع	9,952

-
🚀 نصب و راهاندازی
پیشنیازها
Python 3.11 یا بالاتر
مرحله 1: کلون کردن پروژه
git clone https://github.com/rezaanalytics-byte/weld-defect-detection.git
cd weld-defect-detection
مرحله 2: ساخت محیط مجازی
python -m venv venv
venv\Scripts\activate  # در ویندوز
مرحله 3: نصب وابستگیها
pip install -r requirements.txt
مرحله 4: دانلود مدل
مدل آموزشدیده (42.7 MB) را از لینک زیر دانلود کنید

📥 دانلود weld_model_v6.pth
https://github.com/rezaanalytics-byte/weld-defect-detection/releases/download/v1.0.0/weld_model_v6.pth

مرحله 5: اجرای GUI
python gui.py
🎓 مفاهیم آموزشی
Threshold (آستانه تصمیمگیری) چیست؟
مدل CNN یک احتمال بین 0 و 1 خروجی میدهد که نشاندهنده احتمال وجود عیب است. Threshold مرزی است که تصمیمگیری بر اساس آن انجام میشود:
Threshold	Recall	Precision	کاربرد
0.10-0.30	بالا	پایین	صنایع حساس (هوافضا، هستهای)

0.40-0.60	متعادل	متعادل	اکثر کاربردها
0.70-0.90	پایین	بالا	بازرسی سریع
معیارهای ارزیابی

Confusion Matrix
Confusion Matrix جدولی است که عملکرد مدل را نشان میدهد:
	پیشبینی: defect
پیشبینی: no_defect


واقعیت: defect	TP ✅ (826)	FN ❌ (54)
واقعیت: no_defect	FP ⚠️ (275)	TN ✅ (771)
فرمولها
1.	Accuracy = (TP + TN) / کل تصاویر
2.	Precision = TP / (TP + FP)
3.	Recall = TP / (TP + FN)
4.	F1 Score = 2 × (Precision × Recall) / (Precision + Recall)

   
🎯 کاربردها
•	بازرسی جوش در صنایع نفت و گاز
•	کنترل کیفیت در خطوط تولید
•	بازرسی سازههای فلزی
•	صنایع هوافضا
•	خودروسازی
•	آموزش مفاهیم یادگیری ماشین
🔧 تکنولوژیها
بخش	تکنولوژی
زبان برنامهنویسی


Python 3.11+
یادگیری عمیق	PyTorch 2.x
رابط کاربری	PyQt6
بینایی ماشین	OpenCV
نمودارها	Matplotlib, Seaborn
معیارها	Scikit-learn
پردازش تصویر	Pillow, NumPy


📁 ساختار پروژه
weld-defect-detection/
•	├── gui.py              # رابط کاربری گرافیکی (PyQt6)
•	├── requirements.txt    # وابستگیهای پروژه
•	├── README.md          # مستندات پروژه
•	├── .gitignore         # فایلهای نادیدهگرفتهشده
•	└── weld_model_v6.pth  # مدل آموزشدیده (از Releases دانلود شود)


👨💻 توسعهدهنده
مهندس رضا 
GitHub: github.com/rezaanalytics-byte


📚 منابع و مراجع
6.	NEU-DET Dataset: Surface Defect Detection of NEU-DET
7.	DAGM 2007: DAGM 2007 Industrial Defect Detection
8.	MVTec AD: MVTec Anomaly Detection Dataset
9.	ResNet: Deep Residual Learning for Image Recognition (He et al., 2016)
10.	YOLO: You Only Look Once (Redmon et al., 2016)

## 📥 دانلود مدل

مدل آموزش‌دیده (42.7 MB):

[دانلود weld_model_v6.pth](https://github.com/rezaanalytics-byte/weld-defect-detection/releases/download/v1.0.0/weld_model_v6.pth)





<img width="1585" height="817" alt="image" src="https://github.com/user-attachments/assets/764a7aa4-167c-4e01-befe-5621d205f665" />


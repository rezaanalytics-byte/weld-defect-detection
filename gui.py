# ✅ gui.py - نسخه بهینه با اسکرول دوبعدی
import sys
import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QPushButton, QSlider, QFileDialog,
                             QTabWidget, QGroupBox, QTextEdit, QScrollArea, QComboBox,
                             QSizePolicy)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QPixmap, QImage
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import seaborn as sns

# ===== استایل =====
STYLE = """
QMainWindow { background-color: #E8F5E9; }
QWidget { background-color: #E8F5E9; font-family: 'Tahoma', 'Arial'; }
QLabel { color: #1565C0; font-size: 16px; }
QLabel.title { color: #0D47A1; font-size: 28px; font-weight: bold; padding: 10px; }
QLabel.subtitle { color: #1976D2; font-size: 18px; padding: 5px; }
QPushButton {
    background-color: #1976D2; color: white; border: none;
    padding: 10px 20px; border-radius: 8px; font-size: 15px; font-weight: bold;
}
QPushButton:hover { background-color: #1565C0; }
QPushButton:pressed { background-color: #0D47A1; }
QGroupBox {
    background-color: #C8E6C9; border: 2px solid #1976D2;
    border-radius: 10px; margin-top: 10px; padding-top: 15px;
    font-weight: bold; color: #0D47A1; font-size: 18px;
}
QGroupBox::title { subcontrol-origin: margin; left: 15px; padding: 0 8px; }
QSlider::groove:horizontal {
    border: 1px solid #1976D2; height: 8px;
    background: #C8E6C9; margin: 2px 0; border-radius: 4px;
}
QSlider::handle:horizontal {
    background: #1976D2; border: 1px solid #0D47A1;
    width: 20px; height: 20px; margin: -6px 0; border-radius: 10px;
}
QTabWidget::pane { border: 2px solid #1976D2; background-color: #E8F5E9; border-radius: 5px; }
QTabBar::tab {
    background-color: #C8E6C9; color: #0D47A1;
    padding: 12px 24px; margin-right: 5px;
    border-top-left-radius: 8px; border-top-right-radius: 8px;
    font-weight: bold; font-size: 15px;
}
QTabBar::tab:selected { background-color: #1976D2; color: white; }
QTextEdit {
    background-color: white; border: 1px solid #1976D2;
    border-radius: 5px; padding: 10px; font-size: 14px; color: #212121;
}
QComboBox {
    background-color: white; border: 2px solid #1976D2;
    border-radius: 5px; padding: 8px; font-size: 15px; color: #0D47A1;
}
QScrollArea {
    border: none;
    background-color: #E8F5E9;
}
"""

# ===== مدل =====
class WeldDefectModel(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet18(weights=None)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
        self.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512, 2)
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

# ===== ویجت نمودار =====
class MetricsPlotWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(8, 5), facecolor='#E8F5E9')
        self.canvas = FigureCanvas(self.figure)
        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas)
        self.setLayout(layout)
    
    def update_plot(self, thresholds, recalls, precisions, f1s, best_threshold):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor('#E8F5E9')
        
        ax.plot(thresholds, recalls, 'b-', linewidth=2.5, label='Recall', marker='o', markersize=7)
        ax.plot(thresholds, precisions, 'g-', linewidth=2.5, label='Precision', marker='s', markersize=7)
        ax.plot(thresholds, f1s, 'r-', linewidth=2.5, label='F1 Score', marker='^', markersize=7)
        ax.axvline(x=best_threshold, color='orange', linestyle='--', linewidth=2, 
                   label=f'Best: {best_threshold:.2f}')
        
        ax.set_xlabel('Threshold', fontsize=14, color='#0D47A1', fontweight='bold')
        ax.set_ylabel('Score', fontsize=14, color='#0D47A1', fontweight='bold')
        ax.set_title('معیارهای عملکرد در مقابل Threshold', fontsize=16, 
                     color='#0D47A1', fontweight='bold')
        ax.legend(fontsize=12, loc='best')
        ax.grid(alpha=0.4)
        ax.set_xlim(0.1, 0.9)
        ax.set_ylim(0.5, 1.0)
        
        self.figure.subplots_adjust(left=0.15, right=0.95, top=0.90, bottom=0.15)
        self.canvas.draw()

# ===== ویجت Confusion Matrix =====
class ConfusionMatrixWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(6, 5), facecolor='#E8F5E9')
        self.canvas = FigureCanvas(self.figure)
        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas)
        self.setLayout(layout)
    
    def update_cm(self, tp, fp, fn, tn, threshold):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor('#E8F5E9')
        
        cm = np.array([[tp, fn], [fp, tn]])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['defect', 'no_defect'],
                    yticklabels=['defect', 'no_defect'],
                    annot_kws={'size': 14, 'color': 'white', 'fontweight': 'bold'})
        
        ax.set_title(f'Confusion Matrix - Threshold {threshold:.2f}', 
                     fontsize=14, color='#0D47A1', fontweight='bold')
        ax.set_xlabel('Predicted', fontsize=12, color='#0D47A1')
        ax.set_ylabel('Actual', fontsize=12, color='#0D47A1')
        
        self.figure.subplots_adjust(left=0.15, right=0.95, top=0.90, bottom=0.15)
        self.canvas.draw()

# ===== الگوریتم OpenCV =====
def detect_opencv(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(blurred, 100, 200)
    
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, 
                            minLineLength=80, maxLineGap=10)
    
    crack_count = 0
    result_img = img.copy()
    
    if lines is not None:
        h, w = gray.shape
        for line in lines:
            if line.ndim == 1:
                x1, y1, x2, y2 = line
            else:
                x1, y1, x2, y2 = line[0]
            
            cx, cy = (x1+x2)//2, (y1+y2)//2
            margin = 50
            if cx < margin or cx > w-margin or cy < margin or cy > h-margin:
                continue
            if x2 != x1:
                angle_deg = np.degrees(np.arctan2(abs(y2-y1), abs(x2-x1)))
            else:
                angle_deg = 90
            if 15 <= angle_deg <= 75:
                crack_count += 1
                cv2.line(result_img, (x1, y1), (x2, y2), (0, 0, 255), 3)
    
    is_defect = crack_count > 3
    return is_defect, crack_count, result_img

# ===== پنجره اصلی =====
class WeldDefectGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('🔍 سیستم تشخیص عیوب جوش - نسخه آموزشی')
        
        # ✅ اندازه بهینه پنجره
        self.resize(1200, 800)
        self.setMinimumSize(1000, 700)
        
        self.model = None
        self.threshold = 0.50
        self.current_image = None
        self.test_data = None
        self.threshold_metrics = {}
        
        self.load_model()
        self.load_test_data()
        self.init_ui()
    
    def init_ui(self):
        # ✅ ویجت مرکزی با ScrollArea
        central = QWidget()
        self.setCentralWidget(central)
        
        # Layout اصلی
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)
        
        # عنوان
        title = QLabel('🔍 سیستم تشخیص عیوب جوش')
        title.setProperty('class', 'title')
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(title)
        
        subtitle = QLabel('نسخه v6 - مدل CNN با 4 دیتاست صنعتی | F1 Score: 83.4%')
        subtitle.setProperty('class', 'subtitle')
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(subtitle)
        
        # ✅ Tabs با ScrollArea داخلی
        self.tabs = QTabWidget()
        self.tabs.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        main_layout.addWidget(self.tabs)
        
        # تب‌ها
        self.tabs.addTab(self.create_detect_tab(), '🖼️ تشخیص تصویر')
        self.tabs.addTab(self.create_threshold_tab(), '🎚️ تنظیم Threshold')
        self.tabs.addTab(self.create_learn_tab(), '🎓 آموزش AI')
        self.tabs.addTab(self.create_about_tab(), 'ℹ️ درباره پروژه')
    
    def create_scrollable_widget(self, content_widget):
        """کمک‌کننده برای ساخت ویجت اسکرول‌دار"""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content_widget)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        return scroll
    
    def create_detect_tab(self):
        # محتوای تب
        content = QWidget()
        layout = QHBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(15)
        
        # پنل چپ
        left_panel = QVBoxLayout()
        left_panel.setSpacing(10)
        
        # نمایش تصویر
        self.image_label = QLabel('تصویری انتخاب نشده')
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumHeight(350)
        self.image_label.setStyleSheet("""
            QLabel {
                background-color: white; border: 3px dashed #1976D2;
                border-radius: 10px;
                color: #1976D2; font-size: 16px;
            }
        """)
        left_panel.addWidget(self.image_label)
        
        # روش تشخیص
        method_group = QGroupBox('🔧 روش تشخیص')
        method_layout = QVBoxLayout(method_group)
        
        self.method_combo = QComboBox()
        self.method_combo.addItems([
            '🧠 CNN (مدل v6 - پیشنهادی)',
            '🔬 OpenCV (Canny + Hough)',
            '🤝 Ensemble (CNN + OpenCV)'
        ])
        method_layout.addWidget(self.method_combo)
        
        method_info = QLabel('CNN: دقیق‌تر | OpenCV: سریع‌تر | Ensemble: هر دو مزیت')
        method_info.setStyleSheet("font-size: 13px; color: #1976D2;")
        method_layout.addWidget(method_info)
        
        left_panel.addWidget(method_group)
        
        # دکمه‌ها
        btn_layout = QHBoxLayout()
        self.btn_load = QPushButton('📁 انتخاب تصویر')
        self.btn_load.clicked.connect(self.load_image)
        btn_layout.addWidget(self.btn_load)
        
        self.btn_predict = QPushButton('🔍 تشخیص عیب')
        self.btn_predict.clicked.connect(self.predict_image)
        self.btn_predict.setEnabled(False)
        btn_layout.addWidget(self.btn_predict)
        
        left_panel.addLayout(btn_layout)
        
        # نتایج
        self.result_label = QLabel('نتایج تشخیص اینجا نمایش داده می‌شود')
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setWordWrap(True)
        self.result_label.setStyleSheet("""
            QLabel {
                background-color: #C8E6C9; border: 2px solid #1976D2;
                border-radius: 8px; padding: 12px;
                font-size: 15px; font-weight: bold; color: #0D47A1;
            }
        """)
        left_panel.addWidget(self.result_label)
        
        layout.addLayout(left_panel, 1)
        
        # پنل راست
        right_panel = QVBoxLayout()
        right_panel.setSpacing(10)
        
        # اطلاعات مدل
        model_group = QGroupBox('📊 اطلاعات مدل')
        model_layout = QVBoxLayout(model_group)
        
        self.model_info = QTextEdit()
        self.model_info.setReadOnly(True)
        self.model_info.setMaximumHeight(200)
        self.model_info.setHtml("""
            <h3 style="color:#0D47A1; font-size: 16px;">مدل v6 - مشخصات:</h3>
            <ul style="font-size: 14px;">
                <li><b>معماری:</b> ResNet-18 (Fine-tuned)</li>
                <li><b>دیتاست:</b> 4 دیتاست صنعتی (NEU + DAGM + Weld + MVTec)</li>
                <li><b>تعداد تصاویر:</b> 9,648 تصویر</li>
                <li><b>دقت کلی:</b> 82.9%</li>
                <li><b>F1 Score:</b> 83.4%</li>
                <li><b>Defect Recall:</b> 93.9%</li>
                <li><b>Defect Precision:</b> 75.0%</li>
                <li><b>Threshold بهینه:</b> 0.50</li>
            </ul>
        """)
        model_layout.addWidget(self.model_info)
        right_panel.addWidget(model_group)
        
        # راهنما
        guide_group = QGroupBox('💡 راهنمای استفاده')
        guide_layout = QVBoxLayout(guide_group)
        
        guide_text = QTextEdit()
        guide_text.setReadOnly(True)
        guide_text.setMaximumHeight(150)
        guide_text.setHtml("""
            <ol style="font-size: 14px;">
                <li>روی دکمه <b>"انتخاب تصویر"</b> کلیک کنید</li>
                <li>یک تصویر جوش انتخاب کنید</li>
                <li>روش تشخیص را انتخاب کنید</li>
                <li>روی <b>"تشخیص عیب"</b> کلیک کنید</li>
            </ol>
        """)
        guide_layout.addWidget(guide_text)
        right_panel.addWidget(guide_group)
        
        layout.addLayout(right_panel, 1)
        
        # ✅ برگرداندن ویجت با اسکرول
        return self.create_scrollable_widget(content)
    
    def create_threshold_tab(self):
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(15)
        
        # Slider
        slider_group = QGroupBox('🎚️ تنظیم Threshold')
        slider_layout = QVBoxLayout(slider_group)
        
        self.threshold_label = QLabel('Threshold فعلی: 0.50')
        self.threshold_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.threshold_label.setStyleSheet("font-size: 22px; font-weight: bold; color: #0D47A1;")
        slider_layout.addWidget(self.threshold_label)
        
        self.threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_slider.setMinimum(10)
        self.threshold_slider.setMaximum(90)
        self.threshold_slider.setValue(50)
        self.threshold_slider.valueChanged.connect(self.on_threshold_changed)
        slider_layout.addWidget(self.threshold_slider)
        
        slider_labels = QHBoxLayout()
        slider_labels.addWidget(QLabel('0.10 (حساس)'))
        slider_labels.addStretch()
        slider_labels.addWidget(QLabel('0.50 (متعادل)'))
        slider_labels.addStretch()
        slider_labels.addWidget(QLabel('0.90 (دقیق)'))
        slider_layout.addLayout(slider_labels)
        
        layout.addWidget(slider_group)
        
        # معیارها
        metrics_group = QGroupBox('📊 معیارهای عملکرد (زنده)')
        metrics_layout = QHBoxLayout(metrics_group)
        
        self.metric_recall = self.create_metric_box('Recall', '93.9%', 'درصد عیوب پیدا شده')
        self.metric_precision = self.create_metric_box('Precision', '75.0%', 'درست بودن پیش‌بینی‌ها')
        self.metric_f1 = self.create_metric_box('F1 Score', '83.4%', 'تعادل P و R')
        self.metric_accuracy = self.create_metric_box('Accuracy', '82.9%', 'دقت کلی مدل')
        
        metrics_layout.addWidget(self.metric_recall)
        metrics_layout.addWidget(self.metric_precision)
        metrics_layout.addWidget(self.metric_f1)
        metrics_layout.addWidget(self.metric_accuracy)
        
        layout.addWidget(metrics_group)
        
        # نمودار
        plot_group = QGroupBox('📈 نمودار معیارها')
        plot_layout = QVBoxLayout(plot_group)
        self.metrics_plot = MetricsPlotWidget()
        self.metrics_plot.setMinimumHeight(300)
        plot_layout.addWidget(self.metrics_plot)
        layout.addWidget(plot_group)
        
        # Confusion Matrix
        cm_group = QGroupBox('🎯 Confusion Matrix')
        cm_layout = QVBoxLayout(cm_group)
        self.cm_widget = ConfusionMatrixWidget()
        self.cm_widget.setMinimumHeight(250)
        cm_layout.addWidget(self.cm_widget)
        layout.addWidget(cm_group)
        
        # توضیحات
        info_text = QTextEdit()
        info_text.setReadOnly(True)
        info_text.setMaximumHeight(120)
        info_text.setHtml("""
            <h3 style="color:#0D47A1; font-size: 15px;">📚 راهنمای Threshold:</h3>
            <p style="font-size: 13px;"><b>پایین (0.10-0.30):</b> Recall بالا → صنایع حساس</p>
            <p style="font-size: 13px;"><b>متعادل (0.40-0.60):</b> تعادل → اکثر کاربردها</p>
            <p style="font-size: 13px;"><b>بالا (0.70-0.90):</b> Precision بالا → بازرسی سریع</p>
        """)
        layout.addWidget(info_text)
        
        self.update_metrics_display()
        
        return self.create_scrollable_widget(content)
    
    def create_metric_box(self, title, value, description):
        box = QGroupBox(title)
        layout = QVBoxLayout(box)
        
        value_label = QLabel(value)
        value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        value_label.setStyleSheet("font-size: 32px; font-weight: bold; color: #0D47A1; padding: 8px;")
        if not hasattr(self, 'metric_labels'):
            self.metric_labels = {}
        self.metric_labels[title] = value_label
        layout.addWidget(value_label)
        
        desc_label = QLabel(description)
        desc_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        desc_label.setStyleSheet("font-size: 12px; color: #1976D2;")
        layout.addWidget(desc_label)
        
        return box
    
    def create_learn_tab(self):
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)
        
        sections = [
            ('🤖 یادگیری ماشین چیست؟', """
                <p style="font-size: 14px;"><b>یادگیری ماشین</b> به کامپیوتر اجازه می‌دهد 
                <b>بدون برنامه‌نویسی صریح</b>، از داده‌ها یاد بگیرد.</p>
                <p style="font-size: 14px;">در پروژه ما: مدل <b>ResNet-18</b> با <b>9,648 تصویر</b> از 4 دیتاست مختلف آموزش دید.</p>
            """),
            ('🧠 CNN چیست؟', """
                <p style="font-size: 14px;"><b>CNN</b> شبکه عصبی برای پردازش تصاویر است.</p>
                <ol style="font-size: 14px;">
                    <li><b>کانولوشن:</b> استخراج الگوها (لبه، رنگ)</li>
                    <li><b>Pooling:</b> کاهش ابعاد</li>
                    <li><b>Fully Connected:</b> تصمیم نهایی</li>
                </ol>
            """),
            ('🔬 OpenCV چیست؟', """
                <p style="font-size: 14px;"><b>OpenCV</b> از الگوریتم‌های کلاسیک استفاده می‌کند:</p>
                <ol style="font-size: 14px;">
                    <li><b>Canny:</b> تشخیص لبه</li>
                    <li><b>HoughLinesP:</b> تشخیص خطوط مستقیم</li>
                    <li><b>تحلیل زاویه:</b> خطوط 15-75° = ترک</li>
                </ol>
            """),
            ('🎚️ Threshold', """
                <p style="font-size: 14px; background:#C8E6C9; padding:10px; border-radius:5px;">
                P(defect) > Threshold → defect<br>
                P(defect) ≤ Threshold → no_defect
                </p>
            """),
            ('📊 معیارها', """
                <h4 style="color:#0D47A1; font-size: 15px;">Accuracy = (TP+TN)/کل</h4>
                <h4 style="color:#0D47A1; font-size: 15px;">Precision = TP/(TP+FP)</h4>
                <h4 style="color:#0D47A1; font-size: 15px;">Recall = TP/(TP+FN)</h4>
                <h4 style="color:#0D47A1; font-size: 15px;">F1 = 2×P×R/(P+R)</h4>
                <p style="font-size: 13px;"><b>TP:</b> عیب درست ✅ | <b>FP:</b> سالم→عیب ⚠️ | 
                <b>FN:</b> عیب→سالم ❌ | <b>TN:</b> سالم درست ✅</p>
            """),
        ]
        
        for title, html in sections:
            group = QGroupBox(title)
            g_layout = QVBoxLayout(group)
            text = QTextEdit()
            text.setReadOnly(True)
            text.setMaximumHeight(180)
            text.setHtml(html)
            g_layout.addWidget(text)
            layout.addWidget(group)
        
        return self.create_scrollable_widget(content)
    
    def create_about_tab(self):
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        
        about_text = QTextEdit()
        about_text.setReadOnly(True)
        about_text.setHtml("""
            <h2 style="color:#0D47A1; text-align:center; font-size: 22px;">🔍 سیستم تشخیص عیوب جوش</h2>
            <h3 style="color:#1976D2; font-size: 16px;">نسخه v6 - دسامبر 2026</h3>
            <h4 style="color:#0D47A1; font-size: 15px;">📊 مشخصات:</h4>
            <ul style="font-size: 14px;">
                <li><b>CNN:</b> ResNet-18 | <b>OpenCV:</b> Canny+Hough</li>
                <li><b>دیتاست:</b> NEU+DAGM+Weld+MVTec (9,648 تصویر)</li>
                <li><b>F1:</b> 83.4% | <b>Recall:</b> 93.9%</li>
            </ul>
            <h4 style="color:#0D47A1; font-size: 15px;">🔧 تکنولوژی‌ها:</h4>
            <ul style="font-size: 14px;">
                <li>Python, PyTorch, PyQt6, OpenCV</li>
                <li>Matplotlib, Seaborn, Scikit-learn</li>
            </ul>
        """)
        layout.addWidget(about_text)
        
        return self.create_scrollable_widget(content)
    
    def load_model(self):
        try:
            self.model = WeldDefectModel()
            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weld_model_v6.pth')
            if os.path.exists(model_path):
                self.model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
                self.model.eval()
                print(f"✅ مدل v6 بارگذاری شد")
            else:
                print(f"⚠️ مدل پیدا نشد: {model_path}")
        except Exception as e:
            print(f"❌ خطا در بارگذاری مدل: {e}")
    
    def load_test_data(self):
        self.test_data = {'tp': 826, 'fp': 275, 'fn': 54, 'tn': 771}
        
        self.threshold_metrics = {
            0.10: (1.000, 0.507, 0.673, 0.555),
            0.15: (0.998, 0.535, 0.696, 0.602),
            0.20: (0.995, 0.573, 0.727, 0.658),
            0.25: (0.994, 0.604, 0.752, 0.700),
            0.30: (0.990, 0.639, 0.777, 0.740),
            0.35: (0.985, 0.677, 0.803, 0.779),
            0.40: (0.974, 0.709, 0.821, 0.806),
            0.45: (0.965, 0.733, 0.833, 0.823),
            0.50: (0.939, 0.750, 0.834, 0.829),
            0.55: (0.639, 0.935, 0.759, 0.815),
            0.60: (0.610, 0.969, 0.749, 0.813),
            0.65: (0.592, 0.990, 0.741, 0.811),
            0.70: (0.574, 0.992, 0.727, 0.803),
            0.75: (0.559, 0.998, 0.717, 0.798),
            0.80: (0.551, 0.998, 0.710, 0.794),
            0.85: (0.542, 0.998, 0.703, 0.790),
        }
    
    def update_metrics_plot(self):
        if not hasattr(self, 'metrics_plot'):
            return
        thresholds = sorted(self.threshold_metrics.keys())
        recalls = [self.threshold_metrics[t][0] for t in thresholds]
        precisions = [self.threshold_metrics[t][1] for t in thresholds]
        f1s = [self.threshold_metrics[t][2] for t in thresholds]
        self.metrics_plot.update_plot(thresholds, recalls, precisions, f1s, self.threshold)
    
    def update_metrics_display(self):
        t = round(self.threshold, 2)
        if t in self.threshold_metrics:
            r, p, f1, acc = self.threshold_metrics[t]
            
            if hasattr(self, 'metric_labels'):
                if 'Recall' in self.metric_labels:
                    self.metric_labels['Recall'].setText(f'{r*100:.1f}%')
                if 'Precision' in self.metric_labels:
                    self.metric_labels['Precision'].setText(f'{p*100:.1f}%')
                if 'F1 Score' in self.metric_labels:
                    self.metric_labels['F1 Score'].setText(f'{f1*100:.1f}%')
                if 'Accuracy' in self.metric_labels:
                    self.metric_labels['Accuracy'].setText(f'{acc*100:.1f}%')
            
            tp = int(r * 880)
            fn = 880 - tp
            fp = int((1 - p) * (tp / p)) if p > 0 else 350
            tn = 1046 - fp
            
            if hasattr(self, 'cm_widget'):
                self.cm_widget.update_cm(tp, fp, fn, tn, self.threshold)
    
    def on_threshold_changed(self, value):
        self.threshold = value / 100.0
        self.threshold_label.setText(f'Threshold فعلی: {self.threshold:.2f}')
        self.update_metrics_display()
        self.update_metrics_plot()
    
    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, 'انتخاب تصویر', '', 'تصاویر (*.jpg *.jpeg *.png *.bmp)')
        if file_path:
            self.current_image = cv2.imread(file_path)
            if self.current_image is not None:
                self.display_image(self.current_image)
                self.btn_predict.setEnabled(True)
                self.result_label.setText('تصویر بارگذاری شد.')
    
    def display_image(self, img):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        qt_img = QImage(img_rgb.data, w, h, ch*w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)
        scaled = pixmap.scaled(500, 350, Qt.AspectRatioMode.KeepAspectRatio)
        self.image_label.setPixmap(scaled)
    
    def predict_image(self):
        if self.current_image is None:
            return
        method = self.method_combo.currentIndex()
        if method == 0:
            self.predict_cnn()
        elif method == 1:
            self.predict_opencv()
        else:
            self.predict_ensemble()
    
    def predict_cnn(self):
        if self.model is None:
            self.result_label.setText('❌ مدل بارگذاری نشده')
            return
        
        img_rgb = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        img_tensor = transform(img_pil).unsqueeze(0)
        
        with torch.no_grad():
            output = self.model(img_tensor)
            probabilities = F.softmax(output, dim=1).numpy()[0]
        
        prob_defect = probabilities[0]
        prob_good = probabilities[1]
        
        if prob_defect > self.threshold:
            color = '#D32F2F'
            pred_fa = 'عیب detected! ⚠️'
            prediction = 'defect'
        else:
            color = '#388E3C'
            pred_fa = 'سالم ✅'
            prediction = 'no_defect'
        
        result_html = f"""
            <h3 style="color:{color}; text-align:center; font-size: 18px;">🧠 CNN: {pred_fa}</h3>
            <p style="font-size: 15px;"><b>پیش‌بینی:</b> {prediction}</p>
            <p style="font-size: 15px;"><b>احتمال عیب:</b> {prob_defect*100:.2f}%</p>
            <p style="font-size: 15px;"><b>احتمال سالم:</b> {prob_good*100:.2f}%</p>
            <p style="font-size: 15px;"><b>Threshold:</b> {self.threshold:.2f}</p>
        """
        self.result_label.setStyleSheet(f"QLabel {{ background-color: white; border: 3px solid {color}; border-radius: 8px; padding: 12px; font-size: 15px; color: #212121; }}")
        self.result_label.setText(result_html)
    
    def predict_opencv(self):
        is_defect, crack_count, result_img = detect_opencv(self.current_image)
        self.display_image(result_img)
        
        color = '#D32F2F' if is_defect else '#388E3C'
        pred_fa = 'عیب detected! ⚠️' if is_defect else 'سالم ✅'
        
        result_html = f"""
            <h3 style="color:{color}; text-align:center; font-size: 18px;">🔬 OpenCV: {pred_fa}</h3>
            <p style="font-size: 15px;"><b>پیش‌بینی:</b> {'defect' if is_defect else 'no_defect'}</p>
            <p style="font-size: 15px;"><b>تعداد ترک:</b> {crack_count}</p>
            <p style="font-size: 13px; background:#FFF3CD; padding:8px; border-radius:5px;">
            خطوط قرمز = ترک‌های تشخیص داده شده
            </p>
        """
        self.result_label.setStyleSheet(f"QLabel {{ background-color: white; border: 3px solid {color}; border-radius: 8px; padding: 12px; font-size: 15px; color: #212121; }}")
        self.result_label.setText(result_html)
    
    def predict_ensemble(self):
        prob_defect = 0.5
        cnn_defect = False
        if self.model is not None:
            img_rgb = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            img_tensor = transform(img_pil).unsqueeze(0)
            with torch.no_grad():
                output = self.model(img_tensor)
                probabilities = F.softmax(output, dim=1).numpy()[0]
            prob_defect = probabilities[0]
            cnn_defect = prob_defect > self.threshold
        
        is_defect, crack_count, result_img = detect_opencv(self.current_image)
        self.display_image(result_img)
        
        final_defect = cnn_defect or is_defect
        reason = 'CNN تشخیص داد' if cnn_defect else ('OpenCV تشخیص داد' if is_defect else 'هیچکدام')
        
        color = '#D32F2F' if final_defect else '#388E3C'
        pred_fa = 'عیب detected! ⚠️' if final_defect else 'سالم ✅'
        
        result_html = f"""
            <h3 style="color:{color}; text-align:center; font-size: 18px;">🤝 Ensemble: {pred_fa}</h3>
            <p style="font-size: 15px;"><b>پیش‌بینی نهایی:</b> {'defect' if final_defect else 'no_defect'}</p>
            <p style="font-size: 15px;"><b>دلیل:</b> {reason}</p>
            <hr>
            <h4 style="color:#0D47A1; font-size: 15px;">🧠 CNN:</h4>
            <p style="font-size: 14px;">احتمال عیب: {prob_defect*100:.2f}% | {'defect' if cnn_defect else 'no_defect'}</p>
            <h4 style="color:#0D47A1; font-size: 15px;">🔬 OpenCV:</h4>
            <p style="font-size: 14px;">تعداد ترک: {crack_count} | {'defect' if is_defect else 'no_defect'}</p>
        """
        self.result_label.setStyleSheet(f"QLabel {{ background-color: white; border: 3px solid {color}; border-radius: 8px; padding: 12px; font-size: 15px; color: #212121; }}")
        self.result_label.setText(result_html)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    app.setFont(QFont('Tahoma', 13))
    
    window = WeldDefectGUI()
    window.show()
    
    sys.exit(app.exec())
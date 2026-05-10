"""
Image Processing Studio – Main GUI
====================================
Professional PyQt5 application integrating all CS303 lab operations.
Modern dark purple theme with sidebar navigation and before/after preview.
"""

import sys
import os
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QLabel, QPushButton, QSlider, QFileDialog, QScrollArea,
    QFrame, QSplitter, QStackedWidget, QGroupBox, QGridLayout,
    QComboBox, QDoubleSpinBox, QSpinBox, QMessageBox, QProgressBar,
    QTabWidget, QSizePolicy, QToolButton
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QPixmap, QImage, QFont, QIcon, QPalette, QColor

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.backends.backend_agg as agg
from io import BytesIO

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from operations.image_ops import *

# ─────────────────────────────────────────────
#  STYLESHEET – Dark Purple Futuristic Theme
# ─────────────────────────────────────────────
STYLE = """
QMainWindow, QWidget {
    background-color: #0d0d1a;
    color: #e0e0ff;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 13px;
}
QLabel#title_label {
    font-size: 22px;
    font-weight: bold;
    color: #c084fc;
    padding: 8px 0;
}
QLabel#section_label {
    font-size: 14px;
    font-weight: bold;
    color: #a855f7;
    padding: 4px 0;
}
QLabel#image_label {
    background-color: #111127;
    border: 2px solid #3b1f6e;
    border-radius: 10px;
    color: #6b7280;
    font-size: 13px;
}
/* Sidebar */
QFrame#sidebar {
    background-color: #0a0a18;
    border-right: 2px solid #2d1b69;
    min-width: 270px;
    max-width: 270px;
}
QPushButton#nav_btn {
    background-color: transparent;
    color: #c4b5fd;
    border: none;
    border-radius: 10px;
    padding: 13px 18px;
    text-align: left;
    font-size: 15px;
    font-weight: bold;
}
QPushButton#nav_btn:hover {
    background-color: #1e0f45;
    color: #e9d5ff;
}
QPushButton#nav_btn:checked {
    background-color: #5b21b6;
    color: #ffffff;
    border-left: 4px solid #c084fc;
}
/* Buttons */
QPushButton#action_btn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #5b21b6, stop:1 #7c3aed);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 13px 22px;
    font-weight: bold;
    font-size: 15px;
}
QPushButton#action_btn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #7c3aed, stop:1 #a855f7);
}
QPushButton#action_btn:pressed {
    background: #4c1d95;
}
QPushButton#upload_btn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #0f172a, stop:1 #1e1b4b);
    color: #c084fc;
    border: 2px solid #4c1d95;
    border-radius: 12px;
    padding: 16px 22px;
    font-size: 15px;
    font-weight: bold;
}
QPushButton#upload_btn:hover {
    background: #1e1b4b;
    border-color: #7c3aed;
    color: #e9d5ff;
}
QPushButton#save_btn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #064e3b, stop:1 #065f46);
    color: #6ee7b7;
    border: none;
    border-radius: 10px;
    padding: 13px 22px;
    font-weight: bold;
    font-size: 15px;
}
QPushButton#save_btn:hover {
    background: #065f46;
    color: #a7f3d0;
}
/* Sliders */
QSlider::groove:horizontal {
    border: 1px solid #3b1f6e;
    height: 6px;
    background: #1e0f45;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #7c3aed;
    border: 2px solid #c084fc;
    width: 18px;
    height: 18px;
    margin: -6px 0;
    border-radius: 9px;
}
QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #5b21b6, stop:1 #a855f7);
    border-radius: 3px;
}
/* GroupBox */
QGroupBox {
    border: 1px solid #3b1f6e;
    border-radius: 12px;
    margin-top: 16px;
    padding: 16px;
    color: #c084fc;
    font-weight: bold;
    font-size: 15px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 16px;
    padding: 0 8px;
    color: #c084fc;
}
/* ComboBox */
QComboBox {
    background-color: #1e0f45;
    color: #e0e0ff;
    border: 1px solid #4c1d95;
    border-radius: 8px;
    padding: 9px 12px;
    font-size: 14px;
}
QComboBox::drop-down {
    border: none;
    width: 24px;
}
QComboBox QAbstractItemView {
    background-color: #1e0f45;
    color: #e0e0ff;
    selection-background-color: #5b21b6;
    border: 1px solid #4c1d95;
}
/* SpinBox */
QSpinBox, QDoubleSpinBox {
    background-color: #1e0f45;
    color: #e0e0ff;
    border: 1px solid #4c1d95;
    border-radius: 6px;
    padding: 6px 8px;
}
/* ScrollArea */
QScrollArea {
    border: none;
    background-color: transparent;
}
QScrollBar:vertical {
    background: #0d0d1a;
    width: 8px;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #5b21b6;
    border-radius: 4px;
}
/* Status bar */
QLabel#status_bar {
    background-color: #0a0a18;
    color: #a855f7;
    padding: 4px 12px;
    font-size: 11px;
    border-top: 1px solid #2d1b69;
}
QTabWidget::pane {
    border: 1px solid #3b1f6e;
    border-radius: 8px;
    background: #0d0d1a;
}
QTabBar::tab {
    background: #1e0f45;
    color: #c4b5fd;
    padding: 8px 16px;
    border-radius: 6px 6px 0 0;
    margin-right: 2px;
    font-weight: bold;
}
QTabBar::tab:selected {
    background: #5b21b6;
    color: white;
}
QFrame#divider {
    background-color: #2d1b69;
    max-height: 1px;
}
"""

# ─────────────────────────────────────────────
#  HELPER – numpy array → QPixmap
# ─────────────────────────────────────────────
def array_to_pixmap(arr, max_w=400, max_h=340):
    if arr is None:
        return None
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if len(arr.shape) == 2:
        # grayscale → RGB for display
        arr = np.stack([arr]*3, axis=-1)
    h, w, ch = arr.shape
    bytes_per_line = ch * w
    qimg = QImage(arr.tobytes(), w, h, bytes_per_line, QImage.Format_RGB888)
    pixmap = QPixmap.fromImage(qimg)
    return pixmap.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def matplotlib_to_pixmap(fig, max_w=400, max_h=300):
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight',
                facecolor='#0d0d1a', edgecolor='none', dpi=90)
    buf.seek(0)
    pixmap = QPixmap()
    pixmap.loadFromData(buf.read())
    plt.close(fig)
    return pixmap.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def make_histogram_pixmap(image, max_w=380, max_h=240):
    hist = compute_histogram(image)
    fig, ax = plt.subplots(figsize=(4, 2.5))
    fig.patch.set_facecolor('#0d0d1a')
    ax.set_facecolor('#111127')
    ax.bar(range(256), hist, width=1.0, color='#7c3aed', alpha=0.85)
    ax.set_xlabel('Intensity', color='#c084fc', fontsize=9)
    ax.set_ylabel('Count', color='#c084fc', fontsize=9)
    ax.tick_params(colors='#c4b5fd', labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor('#3b1f6e')
    ax.set_title('Histogram', color='#e9d5ff', fontsize=10)
    return matplotlib_to_pixmap(fig, max_w, max_h)


# ─────────────────────────────────────────────
#  IMAGE DISPLAY PANEL
# ─────────────────────────────────────────────
class ImagePanel(QWidget):
    def __init__(self, label_text="Image", show_hist=False, parent=None):
        super().__init__(parent)
        self.show_hist = show_hist
        self._image_array = None
        self._preview_side = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)
        self.main_layout = layout

        title = QLabel(label_text)
        title.setObjectName("section_label")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        preview_row = QHBoxLayout()
        preview_row.setSpacing(8)
        preview_row.addStretch()
        self.preview_row = preview_row

        self.img_label = QLabel("No Image")
        self.img_label.setObjectName("image_label")
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setMinimumSize(260, 260)
        self.img_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.img_label.setScaledContents(False)
        preview_row.addWidget(self.img_label, stretch=1)

        if show_hist:
            self.hist_label = QLabel("Histogram")
            self.hist_label.setObjectName("image_label")
            self.hist_label.setAlignment(Qt.AlignCenter)
            self.hist_label.setMinimumSize(260, 260)
            self.hist_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            preview_row.addWidget(self.hist_label, stretch=1)

        preview_row.addStretch()
        layout.addLayout(preview_row, stretch=1)

        info_row = QHBoxLayout()
        self.info_label = QLabel("–")
        self.info_label.setStyleSheet("color:#6b7280; font-size:11px;")
        self.info_label.setAlignment(Qt.AlignCenter)
        info_row.addWidget(self.info_label)
        layout.addLayout(info_row)

    def set_image(self, arr):
        self._image_array = arr
        if arr is None:
            self.img_label.setText("No Image")
            self.img_label.setPixmap(QPixmap())
            if self.show_hist and hasattr(self, 'hist_label'):
                self.hist_label.setText("Histogram")
                self.hist_label.setPixmap(QPixmap())
            self.info_label.setText("–")
            return
        self._update_preview_sizes()
        self._refresh_previews()
        shape_str = f"{arr.shape[1]}×{arr.shape[0]}"
        dtype_str = str(arr.dtype)
        channels = arr.shape[2] if len(arr.shape) == 3 else 1
        self.info_label.setText(f"{shape_str} · {channels}ch · {dtype_str}")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_preview_sizes()

    def _update_preview_sizes(self):
        margins = self.main_layout.contentsMargins()
        available_w = self.width() - margins.left() - margins.right()
        available_h = (
            self.height()
            - margins.top()
            - margins.bottom()
            - self.main_layout.spacing() * 2
            - self.info_label.sizeHint().height()
            - 34
        )
        preview_count = 2 if self.show_hist else 1
        row_spacing = self.preview_row.spacing() * max(preview_count - 1, 0)
        side_from_w = (available_w - row_spacing) // preview_count
        side = max(260, min(side_from_w, available_h))

        if side != self._preview_side:
            self._preview_side = side
            self.img_label.setFixedSize(side, side)
            if self.show_hist and hasattr(self, 'hist_label'):
                self.hist_label.setFixedSize(side, side)
            self._refresh_previews()

    def _refresh_previews(self):
        if self._image_array is None:
            return
        side = max(1, self._preview_side or min(self.img_label.width(), self.img_label.height()))
        pixmap = array_to_pixmap(self._image_array, side - 12, side - 12)
        self.img_label.setPixmap(pixmap)
        if self.show_hist and hasattr(self, 'hist_label'):
            pix = make_histogram_pixmap(self._image_array, side - 12, side - 12)
            self.hist_label.setPixmap(pix)

    def get_image(self):
        return self._image_array


# ─────────────────────────────────────────────
#  SLIDER ROW HELPER
# ─────────────────────────────────────────────
class LabeledSlider(QWidget):
    valueChanged = pyqtSignal(int)

    def __init__(self, name, min_val, max_val, default, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 5, 0, 5)
        layout.setSpacing(10)
        lbl = QLabel(name)
        lbl.setFixedWidth(145)
        lbl.setStyleSheet("color:#c4b5fd; font-size:14px;")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(min_val)
        self.slider.setMaximum(max_val)
        self.slider.setValue(default)
        self.val_lbl = QLabel(str(default))
        self.val_lbl.setFixedWidth(48)
        self.val_lbl.setStyleSheet("color:#e9d5ff; font-size:14px; font-weight:bold;")
        self.val_lbl.setAlignment(Qt.AlignCenter)
        self.slider.valueChanged.connect(lambda v: self.val_lbl.setText(str(v)))
        self.slider.valueChanged.connect(self.valueChanged)
        layout.addWidget(lbl)
        layout.addWidget(self.slider)
        layout.addWidget(self.val_lbl)

    def value(self):
        return self.slider.value()


# ─────────────────────────────────────────────
#  BASE OPERATION PAGE
# ─────────────────────────────────────────────
class BasePage(QWidget):
    status_changed = pyqtSignal(str)

    def __init__(self, title, needs_two_images=False, show_histogram=False, parent=None):
        super().__init__(parent)
        self.needs_two_images = needs_two_images
        self.show_histogram = show_histogram
        self._img1 = None
        self._img2 = None
        self._result = None
        self._build_ui(title)

    def _build_ui(self, title):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(20, 16, 20, 16)
        main_layout.setSpacing(12)

        # Title
        title_lbl = QLabel(title)
        title_lbl.setObjectName("title_label")
        main_layout.addWidget(title_lbl)

        divider = QFrame()
        divider.setObjectName("divider")
        divider.setFrameShape(QFrame.HLine)
        main_layout.addWidget(divider)

        # Content area
        content = QHBoxLayout()
        content.setSpacing(12)

        # ── Left: images ──────────────────────
        img_area = QVBoxLayout()
        img_area.setSpacing(8)

        top_row = QHBoxLayout()
        top_row.setSpacing(12)
        self.panel_orig = ImagePanel("📷 Original", show_hist=self.show_histogram)
        top_row.addWidget(self.panel_orig, stretch=1)
        if self.needs_two_images:
            self.panel_img2 = ImagePanel("📷 Image 2", show_hist=False)
            top_row.addWidget(self.panel_img2, stretch=1)
        img_area.addLayout(top_row)

        self.panel_result = ImagePanel("✨ Result", show_hist=self.show_histogram)
        img_area.addWidget(self.panel_result, stretch=1)

        content.addLayout(img_area, stretch=4)

        # ── Right: controls ───────────────────
        ctrl_scroll = QScrollArea()
        ctrl_scroll.setWidgetResizable(True)
        ctrl_scroll.setFrameShape(QFrame.NoFrame)
        ctrl_widget = QWidget()
        self.ctrl_layout = QVBoxLayout(ctrl_widget)
        self.ctrl_layout.setSpacing(14)
        self.ctrl_layout.setContentsMargins(8, 6, 8, 8)
        self._build_controls()
        self.ctrl_layout.addStretch()
        ctrl_scroll.setWidget(ctrl_widget)
        ctrl_scroll.setMinimumWidth(430)
        ctrl_scroll.setMaximumWidth(540)
        content.addWidget(ctrl_scroll, stretch=1)

        main_layout.addLayout(content, stretch=1)

        # Status
        self.status_lbl = QLabel("Ready")
        self.status_lbl.setObjectName("status_bar")
        main_layout.addWidget(self.status_lbl)

    def _build_controls(self):
        # Upload group
        upload_grp = QGroupBox("📂 Load Images")
        upload_grp.setMinimumHeight(190 if self.needs_two_images else 135)
        upload_lay = QVBoxLayout(upload_grp)
        upload_lay.setSpacing(14)
        btn1 = QPushButton("⬆  Upload Image 1")
        btn1.setObjectName("upload_btn")
        btn1.setMinimumHeight(68)
        btn1.clicked.connect(self._upload_img1)
        upload_lay.addWidget(btn1)
        if self.needs_two_images:
            btn2 = QPushButton("⬆  Upload Image 2")
            btn2.setObjectName("upload_btn")
            btn2.setMinimumHeight(68)
            btn2.clicked.connect(self._upload_img2)
            upload_lay.addWidget(btn2)
        self.ctrl_layout.addWidget(upload_grp)

        # Operation controls (subclass fills this)
        self.op_grp = QGroupBox("⚙  Parameters")
        self.op_lay = QVBoxLayout(self.op_grp)
        self.op_lay.setSpacing(12)
        self.ctrl_layout.addWidget(self.op_grp)

        # Run & Save
        action_grp = QGroupBox("▶  Actions")
        action_lay = QVBoxLayout(action_grp)
        action_lay.setSpacing(12)
        self.run_btn = QPushButton("▶  Apply")
        self.run_btn.setObjectName("action_btn")
        self.run_btn.setMinimumHeight(48)
        self.run_btn.clicked.connect(self._run)
        action_lay.addWidget(self.run_btn)
        save_btn = QPushButton("💾  Save Result")
        save_btn.setObjectName("save_btn")
        save_btn.setMinimumHeight(48)
        save_btn.clicked.connect(self._save_result)
        action_lay.addWidget(save_btn)
        self.ctrl_layout.addWidget(action_grp)

    def _upload_img1(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image 1", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if path:
            from skimage import io as skio
            img = skio.imread(path)
            if img.dtype != np.uint8:
                img = (img * 255).clip(0, 255).astype(np.uint8)
            self._img1 = img
            self.panel_orig.set_image(img)
            self.status_lbl.setText(f"✔ Loaded: {os.path.basename(path)}")

    def _upload_img2(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image 2", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if path:
            from skimage import io as skio
            img = skio.imread(path)
            if img.dtype != np.uint8:
                img = (img * 255).clip(0, 255).astype(np.uint8)
            self._img2 = img
            self.panel_img2.set_image(img)
            self.status_lbl.setText(f"✔ Loaded Image 2: {os.path.basename(path)}")

    def _run(self):
        pass

    def _save_result(self):
        if self._result is None:
            QMessageBox.warning(self, "No Result", "Run an operation first!")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Image", "result.png",
            "PNG (*.png);;JPEG (*.jpg);;BMP (*.bmp)")
        if path:
            from skimage import io as skio
            skio.imsave(path, self._result)
            self.status_lbl.setText(f"✔ Saved: {os.path.basename(path)}")

    def _show_result(self, result_arr, msg="Done"):
        self._result = result_arr
        self.panel_result.set_image(result_arr)
        self.status_lbl.setText(f"✅ {msg}")

    def _need_img1(self):
        if self._img1 is None:
            QMessageBox.warning(self, "No Image", "Please upload Image 1 first!")
            return False
        return True

    def _need_img2(self):
        if self._img2 is None:
            QMessageBox.warning(self, "No Image", "Please upload Image 2 first!")
            return False
        return True

    def _ensure_gray(self, img):
        if len(img.shape) == 3:
            return rgb_to_gray_numpy(img)
        return img


# ─────────────────────────────────────────────
#  PAGE: GRAYSCALE CONVERSION
# ─────────────────────────────────────────────
class GrayscalePage(BasePage):
    def __init__(self):
        super().__init__("🎨 Grayscale Conversion", show_histogram=True)

    def _build_controls(self):
        super()._build_controls()
        self.method_combo = QComboBox()
        self.method_combo.addItems([
            "Channel Average (Loop)",
            "NumPy Mean (Vectorized)",
            "Weighted (0.3R+0.59G+0.11B)"
        ])
        self.op_lay.addWidget(QLabel("Method:"))
        self.op_lay.addWidget(self.method_combo)
        # Channel extraction
        self.channel_combo = QComboBox()
        self.channel_combo.addItems(["Full Conversion", "Red Channel", "Green Channel", "Blue Channel"])
        self.op_lay.addWidget(QLabel("Channel Extract:"))
        self.op_lay.addWidget(self.channel_combo)

    def _run(self):
        if not self._need_img1(): return
        img = self._img1
        ch = self.channel_combo.currentIndex()
        if ch > 0 and len(img.shape) == 3:
            result = extract_channel(img, ch - 1)
            self._show_result(result, f"Channel {['R','G','B'][ch-1]} extracted")
            return
        m = self.method_combo.currentIndex()
        if m == 0:
            result = rgb_to_gray_loop(img) if len(img.shape)==3 else img
            msg = "Grayscale via loop average"
        elif m == 1:
            result = rgb_to_gray_numpy(img) if len(img.shape)==3 else img
            msg = "Grayscale via NumPy mean"
        else:
            result = rgb_to_gray_weighted(img) if len(img.shape)==3 else img
            msg = "Grayscale via weighted average"
        self._show_result(result, msg)


# ─────────────────────────────────────────────
#  PAGE: ARITHMETIC POINT OPERATIONS
# ─────────────────────────────────────────────
class ArithmeticPage(BasePage):
    def __init__(self):
        super().__init__("➕ Arithmetic Point Operations")

    def _build_controls(self):
        super()._build_controls()
        self.op_combo = QComboBox()
        self.op_combo.addItems([
            "Add Constant (Brighten)",
            "Subtract Constant (Darken)",
            "Multiply (Brighten)",
            "Divide (Darken)",
            "Complement (Negative)",
            "Solarize Dark Pixels",
            "Solarize Bright Pixels"
        ])
        self.op_lay.addWidget(QLabel("Operation:"))
        self.op_lay.addWidget(self.op_combo)
        self.const_slider = LabeledSlider("Value / Constant", 1, 255, 80)
        self.op_lay.addWidget(self.const_slider)
        self.thresh_slider = LabeledSlider("Threshold", 0, 255, 100)
        self.op_lay.addWidget(self.thresh_slider)

    def _run(self):
        if not self._need_img1(): return
        img = self._ensure_gray(self._img1)
        op = self.op_combo.currentIndex()
        c = self.const_slider.value()
        t = self.thresh_slider.value()
        ops = [
            (brighten_image, [img, c], "Brightened (+{})".format(c)),
            (darken_image,   [img, c], "Darkened (-{})".format(c)),
            (multiply_image, [img, c], "Multiplied (×{})".format(c)),
            (divide_image,   [img, max(1,c)], "Divided (÷{})".format(c)),
            (complement_image,[img],   "Complement (negative)"),
            (solarize_dark,  [img, t], "Solarize dark (T={})".format(t)),
            (solarize_bright,[img, t], "Solarize bright (T={})".format(t)),
        ]
        fn, args, msg = ops[op]
        result = fn(*args)
        self._show_result(result, msg)


# ─────────────────────────────────────────────
#  PAGE: HISTOGRAM
# ─────────────────────────────────────────────
class HistogramPage(BasePage):
    def __init__(self):
        super().__init__("📊 Histogram & Stretching", show_histogram=True)

    def _build_controls(self):
        super()._build_controls()
        self.op_combo = QComboBox()
        self.op_combo.addItems(["Show Histogram Only", "Histogram Stretching", "Histogram Equalization"])
        self.op_lay.addWidget(QLabel("Operation:"))
        self.op_lay.addWidget(self.op_combo)

    def _run(self):
        if not self._need_img1(): return
        op = self.op_combo.currentIndex()
        img = self._img1
        if op == 0:
            gray = self._ensure_gray(img)
            self.panel_orig.set_image(gray)
            self._show_result(gray, "Histogram displayed below")
        elif op == 1:
            gray = self._ensure_gray(img)
            result = histogram_stretching(gray)
            self._show_result(result, "Histogram Stretched")
        else:
            gray = self._ensure_gray(img)
            result = histogram_equalization(gray)
            self._show_result(result, "Histogram Equalized (Bonus)")


# ─────────────────────────────────────────────
#  PAGE: BLENDING & SUBTRACTION
# ─────────────────────────────────────────────
class BlendPage(BasePage):
    def __init__(self):
        super().__init__("🔀 Image Blending & Subtraction", needs_two_images=True, show_histogram=False)

    def _build_controls(self):
        super()._build_controls()
        self.op_combo = QComboBox()
        self.op_combo.addItems([
            "Simple Blend (Add)",
            "Weighted Blend",
            "Show Difference Object",
        ])
        self.op_lay.addWidget(QLabel("Operation:"))
        self.op_lay.addWidget(self.op_combo)
        self.alpha_slider = LabeledSlider("Alpha (img1)", 1, 99, 60)
        self.op_lay.addWidget(self.alpha_slider)

    def _run(self):
        if not self._need_img1(): return
        if not self._need_img2(): return
        img1 = self._img1
        img2 = self._img2
        if len(img1.shape) == 2:
            img1 = np.stack([img1]*3, axis=-1)
        if len(img2.shape) == 2:
            img2 = np.stack([img2]*3, axis=-1)
        op = self.op_combo.currentIndex()
        alpha = self.alpha_slider.value() / 100.0
        if op == 0:
            result = blend_images(img1, img2)
            msg = "Simple Blend"
        elif op == 1:
            result = weighted_blend(img1, img2, alpha)
            msg = f"Weighted Blend α={alpha:.2f}"
        else:
            result = subtract_images(img1, img2)
            msg = "Difference object from Image 2"
        self._show_result(result, msg)


# ─────────────────────────────────────────────
#  PAGE: NEIGHBOURHOOD FILTERS
# ─────────────────────────────────────────────
class FilterPage(BasePage):
    def __init__(self):
        super().__init__("🔲 Neighbourhood Filters")

    def _build_controls(self):
        super()._build_controls()
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["Mean Filter", "Median Filter", "Min Filter", "Max Filter"])
        self.op_lay.addWidget(QLabel("Filter:"))
        self.op_lay.addWidget(self.filter_combo)
        self.padding_combo = QComboBox()
        self.padding_combo.addItems(["Zero Padding (same size)", "No Padding (smaller output)"])
        self.op_lay.addWidget(QLabel("Padding:"))
        self.op_lay.addWidget(self.padding_combo)
        self.noise_btn = QPushButton("Add Salt & Pepper Noise")
        self.noise_btn.setObjectName("action_btn")
        self.noise_btn.clicked.connect(self._add_noise)
        self.op_lay.addWidget(self.noise_btn)
        self.noise_slider = LabeledSlider("Noise Ratio %", 1, 50, 20)
        self.op_lay.addWidget(self.noise_slider)

    def _add_noise(self):
        if not self._need_img1(): return
        ratio = self.noise_slider.value() / 100.0
        noisy = add_salt_pepper_noise(self._img1, ratio)
        self._img1 = noisy
        self.panel_orig.set_image(noisy)
        self.status_lbl.setText(f"✔ Added S&P noise ({ratio*100:.0f}%)")

    def _run(self):
        if not self._need_img1(): return
        padding = (self.padding_combo.currentIndex() == 0)
        img = self._ensure_gray(self._img1)
        op = self.filter_combo.currentIndex()
        fns = [mean_filter, median_filter, min_filter, max_filter]
        names = ["Mean", "Median", "Min", "Max"]
        result = fns[op](img, zero_padding=padding)
        snr = compute_snr(img[:result.shape[0], :result.shape[1]], result)
        self._show_result(result, f"{names[op]} Filter · SNR={snr:.2f} dB")


# ─────────────────────────────────────────────
#  PAGE: SPATIAL / CONVOLUTION FILTERS
# ─────────────────────────────────────────────
class ConvolutionPage(BasePage):
    def __init__(self):
        super().__init__("🌀 Spatial Convolution Filters")

    def _build_controls(self):
        super()._build_controls()
        self.filter_combo = QComboBox()
        self.filter_combo.addItems([
            "Average Smoothing 3×3",
            "Average Smoothing 7×7",
            "Average Smoothing 15×15",
            "Gaussian 3×3",
            "Gaussian 7×7",
            "Gaussian Custom",
        ])
        self.op_lay.addWidget(QLabel("Filter:"))
        self.op_lay.addWidget(self.filter_combo)
        self.ksize_slider = LabeledSlider("Kernel Size", 3, 31, 5)
        self.op_lay.addWidget(self.ksize_slider)
        self.sigma_slider = LabeledSlider("Sigma (×10)", 1, 50, 10)
        self.op_lay.addWidget(self.sigma_slider)

    def _run(self):
        if not self._need_img1(): return
        img = self._img1
        op = self.filter_combo.currentIndex()
        ks = self.ksize_slider.value()
        if ks % 2 == 0: ks += 1
        sigma = self.sigma_slider.value() / 10.0
        if op == 0:
            result = apply_average_smooth(img, 3)
            msg = "Average 3×3"
        elif op == 1:
            result = apply_average_smooth(img, 7)
            msg = "Average 7×7"
        elif op == 2:
            result = apply_average_smooth(img, 15)
            msg = "Average 15×15"
        elif op == 3:
            result = apply_gaussian_smooth(img, 3, 1.0)
            msg = "Gaussian 3×3"
        elif op == 4:
            result = apply_gaussian_smooth(img, 7, 2.0)
            msg = "Gaussian 7×7"
        else:
            result = apply_gaussian_smooth(img, ks, sigma)
            msg = f"Gaussian {ks}×{ks} σ={sigma}"
        self._show_result(result, msg)


# ─────────────────────────────────────────────
#  PAGE: MORPHOLOGICAL OPERATIONS
# ─────────────────────────────────────────────
class MorphologyPage(BasePage):
    def __init__(self):
        super().__init__("🔷 Morphological Operations")

    def _build_controls(self):
        super()._build_controls()
        self.op_combo = QComboBox()
        self.op_combo.addItems(["Dilation", "Erosion", "Opening", "Closing"])
        self.op_lay.addWidget(QLabel("Operation:"))
        self.op_lay.addWidget(self.op_combo)
        self.se_slider = LabeledSlider("SE Size", 1, 21, 5)
        self.op_lay.addWidget(self.se_slider)

    def _run(self):
        if not self._need_img1(): return
        img = self._img1
        se = self.se_slider.value()
        if se % 2 == 0: se += 1
        op = self.op_combo.currentIndex()
        fns = [morphological_dilation, morphological_erosion,
               morphological_opening, morphological_closing]
        names = ["Dilation", "Erosion", "Opening", "Closing"]
        result = fns[op](img, se)
        self._show_result(result, f"{names[op]} (SE={se}×{se})")


# ─────────────────────────────────────────────
#  PAGE: SEGMENTATION
# ─────────────────────────────────────────────
class SegmentationPage(BasePage):
    def __init__(self):
        super().__init__("🔍 Segmentation & Thresholding", show_histogram=True)

    def _build_controls(self):
        super()._build_controls()
        self.op_combo = QComboBox()
        self.op_combo.addItems(["Otsu Automatic", "Manual Threshold", "Adaptive Threshold"])
        self.op_lay.addWidget(QLabel("Method:"))
        self.op_lay.addWidget(self.op_combo)
        self.thresh_slider = LabeledSlider("Manual Threshold", 0, 255, 128)
        self.op_lay.addWidget(self.thresh_slider)

    def _run(self):
        if not self._need_img1(): return
        op = self.op_combo.currentIndex()
        img = self._img1
        if op == 0:
            result, T = otsu_threshold(img)
            self._show_result(result, f"Otsu Threshold T={T:.0f}")
        elif op == 1:
            t = self.thresh_slider.value()
            result = manual_threshold(img, t)
            self._show_result(result, f"Manual Threshold T={t}")
        else:
            result = adaptive_threshold(img)
            self._show_result(result, "Adaptive Threshold (Gaussian)")


# ─────────────────────────────────────────────
#  PAGE: EDGE DETECTION (BONUS)
# ─────────────────────────────────────────────
class EdgePage(BasePage):
    def __init__(self):
        super().__init__("⚡ Edge Detection (Bonus)")

    def _build_controls(self):
        super()._build_controls()
        self.method_combo = QComboBox()
        self.method_combo.addItems(["Sobel", "Canny", "Laplacian"])
        self.op_lay.addWidget(QLabel("Method:"))
        self.op_lay.addWidget(self.method_combo)
        self.low_slider = LabeledSlider("Canny Low", 0, 255, 50)
        self.op_lay.addWidget(self.low_slider)
        self.high_slider = LabeledSlider("Canny High", 0, 255, 150)
        self.op_lay.addWidget(self.high_slider)

    def _run(self):
        if not self._need_img1(): return
        img = self._img1
        m = self.method_combo.currentIndex()
        if m == 0:
            result = edge_detection_sobel(img)
            msg = "Sobel Edge Detection"
        elif m == 1:
            low = self.low_slider.value()
            high = self.high_slider.value()
            result = edge_detection_canny(img, low, high)
            msg = f"Canny ({low}, {high})"
        else:
            result = laplacian_edge(img)
            msg = "Laplacian Edge Detection"
        self._show_result(result, msg)


# ─────────────────────────────────────────────
#  PAGE: SHARPENING (BONUS)
# ─────────────────────────────────────────────
class SharpenPage(BasePage):
    def __init__(self):
        super().__init__("✨ Image Sharpening (Bonus)")

    def _build_controls(self):
        super()._build_controls()
        self.strength_slider = LabeledSlider("Strength (×10)", 1, 50, 10)
        self.op_lay.addWidget(self.strength_slider)

    def _run(self):
        if not self._need_img1(): return
        strength = self.strength_slider.value() / 10.0
        result = sharpen_image(self._img1, strength)
        self._show_result(result, f"Sharpened (strength={strength:.1f})")


# ─────────────────────────────────────────────
#  PAGE: NOISE & RESTORATION
# ─────────────────────────────────────────────
class NoisePage(BasePage):
    def __init__(self):
        super().__init__("📡 Noise & Image Restoration")
        self._noisy = None

    def _build_controls(self):
        super()._build_controls()
        self.noise_slider = LabeledSlider("Noise Ratio %", 1, 60, 20)
        self.op_lay.addWidget(self.noise_slider)
        add_btn = QPushButton("1. Add Salt & Pepper Noise")
        add_btn.setObjectName("action_btn")
        add_btn.clicked.connect(self._add_noise)
        self.op_lay.addWidget(add_btn)
        self.restore_combo = QComboBox()
        self.restore_combo.addItems(["Median Filter", "Mean Filter"])
        self.op_lay.addWidget(QLabel("Restore With:"))
        self.op_lay.addWidget(self.restore_combo)

    def _add_noise(self):
        if not self._need_img1(): return
        ratio = self.noise_slider.value() / 100.0
        noisy = add_salt_pepper_noise(self._img1, ratio)
        self._noisy = noisy
        self.panel_orig.set_image(noisy)
        self.status_lbl.setText(f"✔ Noise added ({ratio*100:.0f}%)")

    def _run(self):
        if self._noisy is None:
            if not self._need_img1(): return
            ratio = self.noise_slider.value() / 100.0
            self._noisy = add_salt_pepper_noise(self._img1, ratio)
            self.panel_orig.set_image(self._noisy)
        noisy_gray = self._ensure_gray(self._noisy)
        if self.restore_combo.currentIndex() == 0:
            result = median_filter(noisy_gray, True)
            method = "Median"
        else:
            result = mean_filter(noisy_gray, True)
            method = "Mean"
        orig_gray = self._ensure_gray(self._img1)
        snr = compute_snr(orig_gray, result)
        self._show_result(result, f"Restored with {method} · SNR={snr:.2f} dB")

# ─────────────────────────────────────────────
#  MAIN WINDOW
# ─────────────────────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🔬 Image Processing Studio")
        self.setMinimumSize(1200, 780)
        self.setStyleSheet(STYLE)
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Sidebar ────────────────────────────
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sb_lay = QVBoxLayout(sidebar)
        sb_lay.setContentsMargins(14, 18, 14, 18)
        sb_lay.setSpacing(8)

        logo = QLabel("🔬 IP Studio")
        logo.setAlignment(Qt.AlignCenter)
        logo.setStyleSheet("""
            font-size: 22px; font-weight: bold; color: #c084fc;
            padding: 12px 0 18px 0; letter-spacing: 1px;
        """)
        sb_lay.addWidget(logo)

        divider = QFrame(); divider.setObjectName("divider")
        divider.setFrameShape(QFrame.HLine); sb_lay.addWidget(divider)
        sb_lay.addSpacing(8)

        nav_items = [
            ("🎨", "Grayscale & Channels"),
            ("➕", "Arithmetic Ops"),
            ("📊", "Histogram"),
            ("🔀", "Blending & Subtract"),
            ("🔲", "Neighbourhood Filters"),
            ("🌀", "Convolution Filters"),
            ("🔷", "Morphological Ops"),
            ("🔍", "Segmentation"),
            ("⚡", "Edge Detection ★"),
            ("✨", "Image Sharpening ★"),
            ("📡", "Noise & Restoration"),
        ]

        self.nav_btns = []
        for icon, name in nav_items:
            btn = QPushButton(f"  {icon}  {name}")
            btn.setObjectName("nav_btn")
            btn.setCheckable(True)
            btn.setFixedHeight(50)
            btn.clicked.connect(lambda checked, b=btn: self._nav_click(b))
            self.nav_btns.append(btn)
            sb_lay.addWidget(btn)

        sb_lay.addStretch()
        divider2 = QFrame(); divider2.setObjectName("divider")
        root.addWidget(sidebar)

        # ── Page stack ─────────────────────────
        self.stack = QStackedWidget()
        pages = [
            GrayscalePage(),
            ArithmeticPage(),
            HistogramPage(),
            BlendPage(),
            FilterPage(),
            ConvolutionPage(),
            MorphologyPage(),
            SegmentationPage(),
            EdgePage(),
            SharpenPage(),
            NoisePage(),
        ]
        for p in pages:
            self.stack.addWidget(p)
        root.addWidget(self.stack, stretch=1)

        # Activate first page
        self.nav_btns[0].setChecked(True)
        self.stack.setCurrentIndex(0)

    def _nav_click(self, clicked_btn):
        for i, btn in enumerate(self.nav_btns):
            btn.setChecked(btn is clicked_btn)
            if btn is clicked_btn:
                self.stack.setCurrentIndex(i)


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
def launch():
    app = QApplication(sys.argv)
    app.setApplicationName("Image Processing Studio")
    app.setStyle("Fusion")
    # Dark palette base
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#0d0d1a"))
    palette.setColor(QPalette.WindowText, QColor("#e0e0ff"))
    palette.setColor(QPalette.Base, QColor("#111127"))
    palette.setColor(QPalette.AlternateBase, QColor("#1e0f45"))
    palette.setColor(QPalette.ToolTipBase, QColor("#1e0f45"))
    palette.setColor(QPalette.ToolTipText, QColor("#e0e0ff"))
    palette.setColor(QPalette.Text, QColor("#e0e0ff"))
    palette.setColor(QPalette.Button, QColor("#1e0f45"))
    palette.setColor(QPalette.ButtonText, QColor("#e0e0ff"))
    palette.setColor(QPalette.BrightText, QColor("#c084fc"))
    palette.setColor(QPalette.Highlight, QColor("#5b21b6"))
    palette.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    app.setPalette(palette)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    launch()

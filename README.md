# 🔬 Image Processing Studio 

A **professional, modern GUI** application integrating all lab image processing operations.

## 🚀 How to Run

```bash
cd image_processing_app
python main.py
```

## 📦 Requirements

```bash
pip install PyQt5 scikit-image matplotlib numpy opencv-python
```

## 🗂 Project Structure

```
image_processing_app/
├── main.py                  # Entry point
├── gui/
│   └── main_window.py       # Full GUI (sidebar, pages, dark theme)
├── operations/
│   └── image_ops.py         # ALL lab algorithms (unchanged)
└── utils/
    └── helpers.py           # I/O helpers
```

## ✅ Operations Included (All Lab Code)

### Image Types
- Grayscale image creation
- RGB color image creation

### Grayscale Conversion
- Channel Average (loop implementation)
- NumPy Mean (vectorized)
- Weighted Average (0.3R + 0.59G + 0.11B)
- RGB Channel Extraction (R/G/B)

### Arithmetic Point Operations
- Addition / Subtraction (brighten/darken)
- Multiplication / Division
- Complement (negative)
- Solarization (dark/bright pixels)

### Histogram
- Manual histogram computation
- Histogram stretching
- Histogram equalization (bonus)

### Blending & Subtraction
- Simple image blending
- Weighted blending (alpha control)
- Background/image subtraction

### Neighbourhood Filters
- Mean filter (zero-padding / no-padding)
- Median filter
- Min filter (removes salt noise)
- Max filter (removes pepper noise)
- Salt & Pepper noise generation
- SNR measurement

### Convolution / Spatial Filters
- Average smoothing (3×3, 7×7, 15×15)
- Gaussian smoothing (3×3, 7×7, custom)

### Morphological Operations
- Dilation
- Erosion
- Opening
- Closing

### Segmentation
- Otsu automatic thresholding
- Manual thresholding
- Adaptive thresholding (bonus)

### ⭐ Bonus Advanced Algorithms
- Sobel edge detection
- Canny edge detection
- Laplacian edge detection
- Image sharpening (unsharp mask)
- Histogram equalization

## 🎨 GUI Features
- Modern dark purple futuristic theme
- Sidebar navigation with 12 sections
- Before/After image preview
- Interactive sliders for all parameters
- Single/dual image upload per operation
- Save result to disk
- Histogram display
- SNR feedback

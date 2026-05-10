"""
Image Processing Operations Module
===================================
Contains ALL lab-original algorithms integrated into callable functions.
Every algorithm is preserved exactly as implemented in the lab sessions.
"""

import numpy as np
from skimage import io, data, filters, morphology
from skimage.transform import resize
import cv2


def _as_rgb_uint8(image):
    """Return a 3-channel uint8 RGB image for color operations."""
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if len(image.shape) == 2:
        return np.stack([image] * 3, axis=-1)
    if image.shape[2] == 4:
        return image[:, :, :3]
    if image.shape[2] == 1:
        return np.repeat(image, 3, axis=2)
    return image[:, :, :3]


def _resize_like_rgb(img2, img1):
    resized = resize(img2, img1.shape, preserve_range=True, anti_aliasing=True)
    return np.clip(resized, 0, 255).astype(np.uint8)



# ─────────────────────────────────────────────
#  SECTION 1 – GRAYSCALE CONVERSION
# ─────────────────────────────────────────────

def rgb_to_gray_loop(rgb_image):
    """Lab: RGB to Grayscale using a for loop (channel averaging)."""
    height, width, _ = rgb_image.shape
    gray_image = np.zeros((height, width), dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            r, g, b = map(int, rgb_image[i, j])
            gray_image[i, j] = int((r + g + b) / 3)
    return gray_image


def rgb_to_gray_numpy(rgb_image):
    """Lab: RGB to Grayscale using numpy mean (vectorized)."""
    gray_image = np.mean(rgb_image, axis=2).astype(np.uint8)
    return gray_image


def rgb_to_gray_weighted(rgb_image):
    """Lab: RGB to Grayscale using weighted average (broadcasting)."""
    gray_image = (
        0.3 * rgb_image[..., 0] +
        0.59 * rgb_image[..., 1] +
        0.11 * rgb_image[..., 2]
    ).astype(np.uint8)
    return gray_image


def extract_channel(rgb_image, channel):
    """Lab: Extract a single R, G, or B channel from an RGB image."""
    result = np.zeros_like(rgb_image)
    result[:, :, channel] = rgb_image[:, :, channel]
    return result


# ─────────────────────────────────────────────
#  SECTION 2 – POINT OPERATIONS (ARITHMETIC)
# ─────────────────────────────────────────────

def brighten_image(image, constant=100):
    """Lab: Addition – brightens image by adding a constant."""
    height, width = image.shape
    bright_dog = np.zeros_like(image)
    for i in range(height):
        for j in range(width):
            pixel = int(image[i, j])
            bright_value = pixel + constant
            bright_dog[i, j] = min(bright_value, 255)
    return bright_dog


def darken_image(image, constant=50):
    """Lab: Subtraction – darkens image by subtracting a constant."""
    height, width = image.shape
    dark_dog = np.zeros_like(image)
    for i in range(height):
        for j in range(width):
            pixel = int(image[i, j])
            dark_value = pixel - constant
            dark_dog[i, j] = max(dark_value, 0)
    return dark_dog


def multiply_image(image, constant=2):
    """Lab: Multiplication – brightens image by multiplying by a constant."""
    height, width = image.shape
    bright_dog = np.zeros_like(image)
    for i in range(height):
        for j in range(width):
            pixel = int(image[i, j])
            bright_value = pixel * constant
            bright_dog[i, j] = min(bright_value, 255)
    return bright_dog


def divide_image(image, constant=2):
    """Lab: Division – darkens image by dividing by a constant."""
    height, width = image.shape
    dark_dog = np.zeros_like(image)
    for i in range(height):
        for j in range(width):
            pixel = int(image[i, j])
            dark_value = pixel / constant
            dark_dog[i, j] = int(max(dark_value, 0))
    return dark_dog


def complement_image(image):
    """Lab: Complementary – photographic negative (y = 255 - x)."""
    height, width = image.shape
    complement_dog = np.zeros_like(image)
    for i in range(height):
        for j in range(width):
            pixel = int(image[i, j])
            complement_dog[i, j] = 255 - pixel
    return complement_dog


def solarize_dark(image, threshold=100):
    """Lab: Solarization – complement only dark pixels (pixel < threshold)."""
    height, width = image.shape
    result = np.zeros_like(image)
    for i in range(height):
        for j in range(width):
            pixel = int(image[i, j])
            if pixel < threshold:
                result[i, j] = 255 - pixel
            else:
                result[i, j] = pixel
    return result


def solarize_bright(image, threshold=100):
    """Lab: Solarization – complement only bright pixels (pixel > threshold)."""
    height, width = image.shape
    result = np.zeros_like(image)
    for i in range(height):
        for j in range(width):
            pixel = int(image[i, j])
            if pixel > threshold:
                result[i, j] = 255 - pixel
            else:
                result[i, j] = pixel
    return result


# ─────────────────────────────────────────────
#  SECTION 3 – HISTOGRAM
# ─────────────────────────────────────────────

def compute_histogram(image):
    """Lab: Compute grayscale histogram manually."""
    histogram = np.zeros(256, dtype=int)
    if len(image.shape) == 3:
        image = rgb_to_gray_numpy(image)
    height, width = image.shape
    for i in range(height):
        for j in range(width):
            intensity = image[i, j]
            histogram[intensity] += 1
    return histogram


def histogram_stretching(image):
    """Lab: Histogram stretching – improves contrast."""
    if len(image.shape) == 3:
        image = rgb_to_gray_numpy(image)
    height, width = image.shape
    I_min = 255
    I_max = 0
    for i in range(height):
        for j in range(width):
            pixel = image[i][j]
            if pixel < I_min:
                I_min = pixel
            if pixel > I_max:
                I_max = pixel
    stretched = np.zeros((height, width), dtype=np.uint8)
    if I_max == I_min:
        return image.copy()
    for i in range(height):
        for j in range(width):
            pixel = image[i][j]
            new_pixel = int((int(pixel) - int(I_min)) * 255 / (int(I_max) - int(I_min)))
            stretched[i][j] = min(max(new_pixel, 0), 255)
    return stretched


# ─────────────────────────────────────────────
#  SECTION 4 – BLENDING & SUBTRACTION
# ─────────────────────────────────────────────

def blend_images(img1, img2):
    """Lab: Simple image blending (addition, clipped at 255)."""
    img1 = _as_rgb_uint8(img1)
    img2 = _as_rgb_uint8(img2)
    img2_resized = _resize_like_rgb(img2, img1)
    added_img = np.zeros_like(img1)
    height, width, channels = img1.shape
    for i in range(height):
        for j in range(width):
            for c in range(3):
                summed = int(img1[i][j][c]) + int(img2_resized[i][j][c])
                added_img[i][j][c] = min(summed, 255)
    return added_img


def weighted_blend(img1, img2, alpha=0.6):
    """Lab: Weighted image blending (alpha * img1 + (1-alpha) * img2)."""
    img1 = _as_rgb_uint8(img1)
    img2 = _as_rgb_uint8(img2)
    beta = 1.0 - alpha
    img2_resized = _resize_like_rgb(img2, img1)
    added_img = np.zeros_like(img1)
    height, width, channels = img1.shape
    for i in range(height):
        for j in range(width):
            for c in range(3):
                summed = alpha * int(img1[i][j][c]) + beta * int(img2_resized[i][j][c])
                added_img[i][j][c] = min(summed, 255)
    return added_img


def subtract_images(img1, img2):
    """Show changed objects from image 2 against image 1."""
    img1 = _as_rgb_uint8(img1)
    img2 = _as_rgb_uint8(img2)
    img2_resized = _resize_like_rgb(img2, img1)

    gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(img2_resized, cv2.COLOR_RGB2GRAY)
    gray1 = cv2.GaussianBlur(gray1, (5, 5), 0)
    gray2 = cv2.GaussianBlur(gray2, (5, 5), 0)

    diff = cv2.absdiff(gray1, gray2)
    _, mask = cv2.threshold(diff, 38, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    result = np.zeros_like(img2_resized)
    result[mask > 0] = img2_resized[mask > 0]
    return result


# ─────────────────────────────────────────────
#  SECTION 5 – NEIGHBOURHOOD FILTERS
# ─────────────────────────────────────────────

def mean_filter(image, zero_padding=True):
    """Lab: Mean filter – set pixel to average of 3x3 neighbourhood."""
    if len(image.shape) == 3:
        image = rgb_to_gray_numpy(image)
    height, width = image.shape
    if zero_padding:
        padded_img = np.zeros((height + 2, width + 2), dtype=np.uint8)
        padded_img[1:-1, 1:-1] = image
        unfiltered_img = padded_img
        filtered_img = np.zeros((height, width), dtype=np.uint8)
        rows, cols = height + 1, width + 1
    else:
        unfiltered_img = image
        filtered_img = np.zeros((height - 2, width - 2), dtype=np.uint8)
        rows, cols = height - 1, width - 1
    for i in range(1, rows):
        for j in range(1, cols):
            neighbor = [
                unfiltered_img[i-1, j-1], unfiltered_img[i-1, j], unfiltered_img[i-1, j+1],
                unfiltered_img[i,   j-1], unfiltered_img[i,   j], unfiltered_img[i,   j+1],
                unfiltered_img[i+1, j-1], unfiltered_img[i+1, j], unfiltered_img[i+1, j+1]
            ]
            avg = sum(map(int, neighbor)) // 9
            filtered_img[i - 1, j - 1] = avg
    return filtered_img


def median_filter(image, zero_padding=True):
    """Lab: Median filter – set pixel to median of 3x3 neighbourhood."""
    if len(image.shape) == 3:
        image = rgb_to_gray_numpy(image)
    height, width = image.shape
    if zero_padding:
        padded_img = np.zeros((height + 2, width + 2), dtype=np.uint8)
        padded_img[1:-1, 1:-1] = image
        unfiltered_img = padded_img
        filtered_img = np.zeros((height, width), dtype=np.uint8)
        rows, cols = height + 1, width + 1
    else:
        unfiltered_img = image
        filtered_img = np.zeros((height - 2, width - 2), dtype=np.uint8)
        rows, cols = height - 1, width - 1
    for i in range(1, rows):
        for j in range(1, cols):
            neighbor = [
                unfiltered_img[i-1, j-1], unfiltered_img[i-1, j], unfiltered_img[i-1, j+1],
                unfiltered_img[i,   j-1], unfiltered_img[i,   j], unfiltered_img[i,   j+1],
                unfiltered_img[i+1, j-1], unfiltered_img[i+1, j], unfiltered_img[i+1, j+1]
            ]
            neighbor.sort()
            filtered_img[i - 1, j - 1] = neighbor[4]
    return filtered_img


def min_filter(image, zero_padding=True):
    """Lab: Min filter – useful for removing salt (bright) noise."""
    if len(image.shape) == 3:
        image = rgb_to_gray_numpy(image)
    height, width = image.shape
    if zero_padding:
        padded_img = np.zeros((height + 2, width + 2), dtype=np.uint8)
        padded_img[1:-1, 1:-1] = image
        unfiltered_img = padded_img
        filtered_img = np.zeros((height, width), dtype=np.uint8)
        rows, cols = height + 1, width + 1
    else:
        unfiltered_img = image
        filtered_img = np.zeros((height - 2, width - 2), dtype=np.uint8)
        rows, cols = height - 1, width - 1
    for i in range(1, rows):
        for j in range(1, cols):
            neighbor = [
                unfiltered_img[i-1, j-1], unfiltered_img[i-1, j], unfiltered_img[i-1, j+1],
                unfiltered_img[i,   j-1], unfiltered_img[i,   j], unfiltered_img[i,   j+1],
                unfiltered_img[i+1, j-1], unfiltered_img[i+1, j], unfiltered_img[i+1, j+1]
            ]
            filtered_img[i - 1, j - 1] = min(neighbor)
    return filtered_img


def max_filter(image, zero_padding=True):
    """Lab: Max filter – useful for removing pepper (dark) noise."""
    if len(image.shape) == 3:
        image = rgb_to_gray_numpy(image)
    height, width = image.shape
    if zero_padding:
        padded_img = np.zeros((height + 2, width + 2), dtype=np.uint8)
        padded_img[1:-1, 1:-1] = image
        unfiltered_img = padded_img
        filtered_img = np.zeros((height, width), dtype=np.uint8)
        rows, cols = height + 1, width + 1
    else:
        unfiltered_img = image
        filtered_img = np.zeros((height - 2, width - 2), dtype=np.uint8)
        rows, cols = height - 1, width - 1
    for i in range(1, rows):
        for j in range(1, cols):
            neighbor = [
                unfiltered_img[i-1, j-1], unfiltered_img[i-1, j], unfiltered_img[i-1, j+1],
                unfiltered_img[i,   j-1], unfiltered_img[i,   j], unfiltered_img[i,   j+1],
                unfiltered_img[i+1, j-1], unfiltered_img[i+1, j], unfiltered_img[i+1, j+1]
            ]
            filtered_img[i - 1, j - 1] = max(neighbor)
    return filtered_img


# ─────────────────────────────────────────────
#  SECTION 6 – SPATIAL / CONVOLUTION FILTERS
# ─────────────────────────────────────────────

def convolve(image, kernel):
    """Lab: General convolution function."""
    if len(image.shape) == 3:
        image = rgb_to_gray_numpy(image)
    image = image.astype(np.float32)
    h, w = image.shape
    filter_size = kernel.shape[0]
    pad = filter_size // 2
    padded_img = np.zeros((h + 2*pad, w + 2*pad), dtype=np.float32)
    padded_img[pad:pad+h, pad:pad+w] = image
    filtered_img = np.zeros((h, w), dtype=np.float32)
    for i in range(h):
        for j in range(w):
            n = padded_img[i:i+filter_size, j:j+filter_size]
            conv = np.sum(n * kernel)
            filtered_img[i, j] = conv
    return np.clip(filtered_img, 0, 255).astype(np.uint8)


def average_filter_kernel(filter_size=3):
    """Lab: Create an average smoothing kernel."""
    mask = np.ones((filter_size, filter_size), dtype=float)
    mask /= (filter_size * filter_size)
    return mask


def gaussian_filter_kernel(filter_size=3, sigma=1.0):
    """Lab: Create a Gaussian smoothing kernel."""
    gauss_filter = np.zeros((filter_size, filter_size), np.float32)
    m = filter_size // 2
    n = filter_size // 2
    for x in range(-m, m+1):
        for y in range(-n, n+1):
            x1 = 2 * np.pi * (sigma**2)
            x2 = np.exp(-(x**2 + y**2) / (2 * sigma**2))
            gauss_filter[x+m, y+n] = (1/x1) * x2
    return gauss_filter


def apply_average_smooth(image, filter_size=3):
    """Lab: Apply average smoothing filter via convolution."""
    kernel = average_filter_kernel(filter_size)
    return convolve(image, kernel)


def apply_gaussian_smooth(image, filter_size=3, sigma=1.0):
    """Lab: Apply Gaussian smoothing filter via convolution."""
    if filter_size == 3:
        kernel = np.array([[1,2,1],[2,4,2],[1,2,1]], dtype=float)
        kernel /= kernel.sum()
    else:
        kernel = gaussian_filter_kernel(filter_size, sigma)
    return convolve(image, kernel)


# ─────────────────────────────────────────────
#  SECTION 7 – MORPHOLOGICAL OPERATIONS
# ─────────────────────────────────────────────

def morphological_dilation(image, se_size=5):
    """Lab: Dilation – expand shapes using structuring element."""
    if len(image.shape) == 3:
        image = rgb_to_gray_numpy(image)
    stru_element = np.ones((se_size, se_size), dtype=np.uint8)
    return morphology.dilation(image, stru_element)


def morphological_erosion(image, se_size=5):
    """Lab: Erosion – shrink shapes using structuring element."""
    if len(image.shape) == 3:
        image = rgb_to_gray_numpy(image)
    stru_element = np.ones((se_size, se_size), dtype=np.uint8)
    return morphology.erosion(image, stru_element)


def morphological_opening(image, se_size=5):
    """Lab: Opening – erosion then dilation (removes small bright spots)."""
    if len(image.shape) == 3:
        image = rgb_to_gray_numpy(image)
    stru_element = np.ones((se_size, se_size), dtype=np.uint8)
    return morphology.opening(image, stru_element)


def morphological_closing(image, se_size=5):
    """Lab: Closing – dilation then erosion (fills small black holes)."""
    if len(image.shape) == 3:
        image = rgb_to_gray_numpy(image)
    stru_element = np.ones((se_size, se_size), dtype=np.uint8)
    return morphology.closing(image, stru_element)


# ─────────────────────────────────────────────
#  SECTION 8 – SEGMENTATION
# ─────────────────────────────────────────────

def otsu_threshold(image):
    """Lab: Otsu automatic thresholding for segmentation."""
    if len(image.shape) == 3:
        image = rgb_to_gray_numpy(image)
    T = filters.threshold_otsu(image)
    binary = (image >= T).astype(np.uint8) * 255
    return binary, T


def manual_threshold(image, threshold=128):
    """Apply manual threshold to convert grayscale to binary."""
    if len(image.shape) == 3:
        image = rgb_to_gray_numpy(image)
    binary = (image >= threshold).astype(np.uint8) * 255
    return binary


# ─────────────────────────────────────────────
#  SECTION 9 – NOISE
# ─────────────────────────────────────────────

def add_salt_pepper_noise(image, noise_ratio=0.2):
    """Lab: Add Salt & Pepper noise to an image."""
    noisy_image = image.copy()
    total_pixels = image.size
    num_noisy_pixels = int(noise_ratio * total_pixels)
    # Salt noise (white = 255)
    salt_positions = np.random.randint(0, total_pixels, num_noisy_pixels)
    noisy_image.flat[salt_positions] = 255
    # Pepper noise (black = 0)
    pepper_positions = np.random.randint(0, total_pixels, num_noisy_pixels)
    noisy_image.flat[pepper_positions] = 0
    return noisy_image


def compute_snr(original, restored):
    """Lab: Compute Signal-to-Noise Ratio between original and restored image."""
    orig = original.astype(np.float32)
    rest = restored.astype(np.float32)
    num = np.sum(orig * orig)
    den = np.sum((orig - rest) ** 2)
    if den == 0:
        return float('inf')
    snr_value = 10 * np.log10(num / den)
    return snr_value


# ─────────────────────────────────────────────
#  SECTION 10 – BONUS ADVANCED ALGORITHMS
# ─────────────────────────────────────────────

def edge_detection_sobel(image):
    """Bonus: Sobel edge detection using OpenCV."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    magnitude = np.clip(magnitude, 0, 255).astype(np.uint8)
    return magnitude


def edge_detection_canny(image, low=50, high=150):
    """Bonus: Canny edge detection using OpenCV."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    edges = cv2.Canny(gray, low, high)
    return edges


def sharpen_image(image, strength=1.0):
    """Bonus: Image sharpening using an unsharp mask kernel."""
    if len(image.shape) == 3:
        gray = rgb_to_gray_numpy(image)
    else:
        gray = image.copy()
    kernel = np.array([
        [ 0, -1,  0],
        [-1,  4 + (1/strength), -1],
        [ 0, -1,  0]
    ], dtype=np.float32)
    kernel /= kernel.sum() if kernel.sum() != 0 else 1
    result = convolve(gray, kernel)
    return result


def histogram_equalization(image):
    """Bonus: Histogram equalization for contrast enhancement."""
    if len(image.shape) == 3:
        image = rgb_to_gray_numpy(image)
    equalized = cv2.equalizeHist(image)
    return equalized


def laplacian_edge(image):
    """Bonus: Laplacian edge detection."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap = np.clip(np.abs(lap), 0, 255).astype(np.uint8)
    return lap


def adaptive_threshold(image):
    """Bonus: Adaptive thresholding for uneven lighting."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    result = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    return result

"""
Image Processing Studio
========================
CS303 Lab Project — Professional GUI Application
Run this file to launch the application.

Usage:
    python main.py
"""

import sys
import os

# Ensure the app package is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gui.main_window import launch

if __name__ == "__main__":
    launch()

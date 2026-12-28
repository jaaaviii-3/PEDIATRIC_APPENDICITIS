"""Check that every required library is installed and print its version."""
import cv2
import matplotlib
import numpy
import openpyxl
import pandas
import PIL
import sklearn
import torch
import torchvision

for library in (torch, torchvision, numpy, pandas, sklearn, cv2, PIL, matplotlib, openpyxl):
    print(f"{library.__name__:<12} {library.__version__}")

print("\nSetup completed. CUDA available:", torch.cuda.is_available())

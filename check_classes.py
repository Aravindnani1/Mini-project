"""
Quick script to check the class ordering in the dataset
"""
import os
from torchvision.datasets import ImageFolder

ROOT = os.path.abspath(os.path.dirname(__file__))
data_path = os.path.join(ROOT, 'my_patches_casia')

dataset = ImageFolder(data_path)
print("Class to Index mapping:")
print(dataset.class_to_idx)
print("\nClasses:", dataset.classes)

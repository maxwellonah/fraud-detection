#!/usr/bin/env python
# coding: utf-8

# # Financial Fraud Detection Dataset Analysis

# Install required packages if not already installed
# !pip install kagglehub[pandas-datasets] pandas

import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import os

# Set the path to the file in the dataset
file_path = "Financial_Fraud_Detection_Dataset.csv"

try:
    print("Loading financial fraud detection dataset...")
    
    # Load the dataset
    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "sriharshaeedala/financial-fraud-detection-dataset",
        file_path,
    )
    
    # Display basic information about the dataset
    print("\nDataset loaded successfully!")
    print(f"\nDataset shape: {df.shape}")
    print("\nFirst 5 records:")
    display(df.head())
    
    print("\nDataset information:")
    print(df.info())
    
    # Basic statistics
    print("\nBasic statistics:")
    print(df.describe())
    
except Exception as e:
    print(f"An error occurred: {str(e)}")
    print("\nMake sure you have:"
          "\n1. Installed the required packages (kagglehub[pandas-datasets], pandas)"
          "\n2. Authenticated with Kaggle (kaggle.json in ~/.kaggle/)"
          "\n3. Accepted the dataset terms on Kaggle: https://www.kaggle.com/datasets/sriharshaeedala/financial-fraud-detection-dataset")

# You can add more analysis and visualization code below

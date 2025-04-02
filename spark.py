# -*- coding: utf-8 -*-
"""
Created on Fri Jan 24 20:52:58 2025

@author: lEO
"""

# =============================================================================
# Import Libraries
# =============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from pyspark.sql import SparkSession
from defining_functions import eda

# =============================================================================
# Initialize Spark
# =============================================================================
spark = SparkSession.builder.appName("app").getOrCreate()

# =============================================================================
# Setting Random State
# =============================================================================
state = 0

# =============================================================================
# Get Dataset
# =============================================================================
data = spark.read.csv("Datasets/global_cancer_predictions.csv")
dataset = spark.read.csv("Datasets/global_cancer_predictions.csv")
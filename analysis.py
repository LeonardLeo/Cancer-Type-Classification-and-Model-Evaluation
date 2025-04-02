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
from defining_functions import eda

# =============================================================================
# Setting Random State
# =============================================================================
state = 0

# =============================================================================
# Get Dataset
# =============================================================================
data = pd.read_csv("Datasets/global_cancer_predictions.csv")
dataset = pd.read_csv("Datasets/global_cancer_predictions.csv")

# =============================================================================
# Initial EDA
# =============================================================================
initial_eda = eda(dataset, 
                  graphs = False,
                  hue = "Cancer_Type",
                  pairplot_figsize = (20, 15),
                  hist_figsize = (20, 15))

# =============================================================================
# Data Preprocessing
# =============================================================================
# 1. Categorical to Numeric
# --> Ordinal to Numeric
age_groups = {"0-14": 0,
              "15-24": 1,
              "25-54": 2,
              "55-64": 3,
              "65+": 4}

cancer_type = {"Lung": 0,
               "Prostate": 1,
               "Breast": 2,
               "Leukemia": 3,
               "Skin": 4,
               "Wilms": 5,
               "Neuroblastoma": 6,
               "Colorectal": 7,
               "Lymphoma": 8,
               "Brain": 9}

pd.set_option('future.no_silent_downcasting', True)
dataset["Age_Group"] = dataset["Age_Group"].replace(age_groups)
dataset["Cancer_Type"] = dataset["Cancer_Type"].replace(cancer_type)

# --> Nominal to Numeric
dataset = pd.get_dummies(data = dataset, 
                         columns = ["Country", "Risk_Factors"], 
                         drop_first = True,
                         dtype = int)

# 2. Missing Values
"""
No missing values was found in the dataset.
"""

# =============================================================================
# Select Dependent and Independent Variables
# =============================================================================
X, y = dataset.drop("Cancer_Type", axis = 1), dataset.Cancer_Type

# =============================================================================
# Split Dataset into Training and Test Set
# =============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, 
                                                    y, 
                                                    test_size = 0.2, 
                                                    stratify = y, 
                                                    random_state = state)

# =============================================================================
# Building Models
# =============================================================================
results = {}

# 1. Get Models
models = [LogisticRegression(),
          XGBClassifier(),
          RandomForestClassifier(),
          SVC()]

# 2. Fit Models to Training Data
for each_model in models:
    model_name = each_model.__class__.__name__
    model_built = each_model.fit(X_train, y_train)
    
    model_predict = 








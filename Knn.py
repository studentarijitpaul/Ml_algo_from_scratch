import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer

paths = [
    '/kaggle/input/breast-cancer/Breast_Cancer.csv',
    os.path.join(os.path.dirname(__file__), 'Breast_Cancer.csv'),
    os.path.join(os.path.dirname(__file__), 'breast-cancer.csv'),
    os.path.join(os.path.dirname(__file__), '..', 'data_sets', 'train.csv'),
]

df = None
for p in paths:
    if os.path.exists(p):
        print(f"Loading dataset from: {p}")
        df = pd.read_csv(p)
        break

if df is None:
    print('No local CSV found; loading breast cancer from sklearn datasets.')
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target

print(df.head())
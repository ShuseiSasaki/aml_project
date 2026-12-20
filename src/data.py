from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / 'data' / 'raw' / 'creditcard.csv'
FEATURES = [f'V{i}' for i in range(1, 29)] + ['log_amount']

def load_data(path = DATA_PATH):
    df = pd.read_csv(path)
    df = df.drop_duplicates()
    df['log_amount'] = np.log1p(df['Amount'])
    return df

if __name__ == "__main__":
    df = load_data()
    print(df.shape)
    print(df['Class'].value_counts())

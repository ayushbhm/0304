import pandas as pd
from sklearn.linear_model import LogisticRegression
import joblib
import os

def train():
    df = pd.read_csv('data/iris.csv')
    X = df.drop('species', axis=1)
    y = df['species']
    model = LogisticRegression(max_iter=200)
    model.fit(X, y)
    if not os.path.exists('artifacts'):
        os.makedirs('artifacts')
    joblib.dump(model, 'artifacts/model.joblib')
    print("Model trained and saved to artifacts/model.joblib")

if __name__ == "__main__":
    train()

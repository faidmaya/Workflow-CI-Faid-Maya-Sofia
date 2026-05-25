import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument('--test_size', type=float, default=0.2, help='Test size (not used, but required)')
args = parser.parse_args()

base_dir = os.path.dirname(os.path.abspath(__file__))
X_train = pd.read_csv(os.path.join(base_dir, 'preprocessing/data_preprocessing/X_train.csv'))
X_test = pd.read_csv(os.path.join(base_dir, 'preprocessing/data_preprocessing/X_test.csv'))
y_train = pd.read_csv(os.path.join(base_dir, 'preprocessing/data_preprocessing/y_train.csv')).values.ravel()
y_test = pd.read_csv(os.path.join(base_dir, 'preprocessing/data_preprocessing/y_test.csv')).values.ravel()

mlflow.sklearn.autolog()

with mlflow.start_run():
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    mlflow.log_metric("test_accuracy", accuracy)
    print(f"✅ Akurasi: {accuracy:.4f}")

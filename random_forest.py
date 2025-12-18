import pandas as pd
import numpy as np
import cv2
import os
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier


df = pd.read_csv("butterflies and moths.csv")
print("Jumlah data:", len(df))


def extract_features(img_path):
    try:
        img = cv2.imread(img_path)
        if img is None:
            return np.zeros(39)

        img = cv2.resize(img, (128, 128))

        mean_r = np.mean(img[:, :, 2])
        mean_g = np.mean(img[:, :, 1])
        mean_b = np.mean(img[:, :, 0])

        hist_r = cv2.calcHist([img], [2], None, [12], [0, 256]).flatten()
        hist_g = cv2.calcHist([img], [1], None, [12], [0, 256]).flatten()
        hist_b = cv2.calcHist([img], [0], None, [12], [0, 256]).flatten()

        return np.concatenate([[mean_r, mean_g, mean_b], hist_r, hist_g, hist_b])

    except:
        return np.zeros(39)


features, labels = [], []
for _, row in tqdm(df.iterrows(), total=len(df)):
    full_path = os.path.join(os.getcwd(), row["filepaths"])
    features.append(extract_features(full_path))
    labels.append(row["labels"])

X = np.array(features)
y = LabelEncoder().fit_transform(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("\n==============================")
print(" RANDOM FOREST - HASIL MODEL ")
print("==============================")
print("Akurasi:", accuracy_score(y_test, pred))
print("\nClassification Report:\n", classification_report(y_test, pred))
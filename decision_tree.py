import pandas as pd
import numpy as np
import cv2
import os
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier


#LOAD DATASET CSV
df = pd.read_csv("butterflies and moths.csv")
print("Jumlah data:", len(df))
print(df.head())


#FEATURE EXTRACTION
def extract_features(img_path):
    try:
        img = cv2.imread(img_path)

        if img is None:
            return np.zeros(39)

        img = cv2.resize(img, (128, 128))

        # Mean RGB
        mean_r = np.mean(img[:, :, 2])
        mean_g = np.mean(img[:, :, 1])
        mean_b = np.mean(img[:, :, 0])

        # Histogram
        hist_r = cv2.calcHist([img], [2], None, [12], [0, 256]).flatten()
        hist_g = cv2.calcHist([img], [1], None, [12], [0, 256]).flatten()
        hist_b = cv2.calcHist([img], [0], None, [12], [0, 256]).flatten()

        return np.concatenate([[mean_r, mean_g, mean_b], hist_r, hist_g, hist_b])

    except:
        return np.zeros(39)


#PROSES SETIAP GAMBAR
features = []
labels = []

for i, row in tqdm(df.iterrows(), total=len(df)):
    img_path = os.path.join(os.getcwd(), row["filepaths"])
    features.append(extract_features(img_path))
    labels.append(row["labels"])

X = np.array(features)
y = np.array(labels)


#ENCODE LABEL
le = LabelEncoder()
y = le.fit_transform(y)


#SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

#DECISION TREE MODEL
model = DecisionTreeClassifier()
model.fit(X_train, y_train)
pred = model.predict(X_test)


#OUTPUT HASIL
print("\n==============================")
print(" DECISION TREE - HASIL MODEL ")
print("==============================")
print("Akurasi:", accuracy_score(y_test, pred))
print("\nClassification Report:\n", classification_report(y_test, pred))
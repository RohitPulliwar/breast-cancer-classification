# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, tensorflow as tf
from tensorflow import keras
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import *
keras.utils.set_random_seed(3)
# %%
d = load_breast_cancer(as_frame=True)
X, y = d.data, d.target   # 0 = malignant, 1 = benign
print(d.frame.head()); print(X.shape, "missing:", X.isnull().sum().sum(), "duplicates:", X.duplicated().sum()); print(y.value_counts())
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=2, stratify=y)
sc = StandardScaler(); Xtr_s = sc.fit_transform(Xtr); Xte_s = sc.transform(Xte)
# %%
model = keras.Sequential([keras.Input((30,)), keras.layers.Dense(20, activation="relu"), keras.layers.Dense(2, activation="softmax")])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
h = model.fit(Xtr_s, ytr, validation_split=0.1, epochs=30, verbose=2)
# %%
for k in ["accuracy", "loss"]:
    plt.figure(); plt.plot(h.history[k], label="train"); plt.plot(h.history["val_"+k], label="validation")
    plt.title("Model " + k); plt.xlabel("epoch"); plt.legend(); plt.savefig(f"images/{k}.png", dpi=150); plt.show()
# %%
pred = model.predict(Xte_s).argmax(1)
print("Accuracy", accuracy_score(yte, pred))
print(classification_report(yte, pred, target_names=d.target_names, digits=3))
ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=d.target_names); plt.savefig("images/confusion.png", dpi=150); plt.show()
# %%
sample = Xte.iloc[[0]]
print("Prediction:", d.target_names[model.predict(sc.transform(sample)).argmax()], "| Actual:", d.target_names[yte.iloc[0]])

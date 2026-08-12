"""2. Logistic Regression — Pima Indians Diabetes Dataset."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
]
df = pd.read_csv(URL, header=None, names=columns)

print("=== Dataset preview ===")
print(df.head())
print("\nMissing values:\n", df.isna().sum())

# In this dataset, zero is physiologically unrealistic for these columns.
zero_columns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print("\nZero values in selected columns:\n", (df[zero_columns] == 0).sum())
df[zero_columns] = df[zero_columns].replace(0, np.nan)

X = df.drop(columns="Outcome")
y = df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Median imputation + scaling + logistic regression avoids leakage because
# preprocessing parameters are learned only from the training data.
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
])
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n=== Logistic Regression: Diabetes ===")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
print(f"F1-score : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_prob):.4f}")
print("\nClassification report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Coefficients are for standardized features. Positive values increase the
# log-odds of Outcome=1; negative values decrease them.
coefficients = pd.Series(
    model.named_steps["classifier"].coef_[0], index=X.columns
).sort_values(key=abs, ascending=False)
print("\nStandardized model coefficients:\n", coefficients)

plt.figure(figsize=(7, 5))
sns.barplot(x=coefficients.values, y=coefficients.index)
plt.axvline(0, linewidth=1)
plt.title("Logistic Regression Coefficients")
plt.xlabel("Coefficient")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("02_logistic_coefficients.png", dpi=300)
plt.show()

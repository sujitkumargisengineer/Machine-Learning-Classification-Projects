"""4. Decision Tree Classifier — Pima Indians Diabetes Dataset."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
]
df = pd.read_csv(URL, header=None, names=columns)

print("=== Dataset preview ===")
print(df.head())
print("\nMissing values:\n", df.isna().sum())

zero_columns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print("\nUnrealistic zero values:\n", (df[zero_columns] == 0).sum())
df[zero_columns] = df[zero_columns].replace(0, np.nan)

X = df.drop(columns="Outcome")
y = df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Median imputation is fitted on the training set only.
imputer = SimpleImputer(strategy="median")
X_train_imp = imputer.fit_transform(X_train)
X_test_imp = imputer.transform(X_test)


def evaluate(model, name):
    model.fit(X_train_imp, y_train)
    pred = model.predict(X_test_imp)
    print(f"\n=== {name} ===")
    print(f"Accuracy : {accuracy_score(y_test, pred):.4f}")
    print(f"Precision: {precision_score(y_test, pred):.4f}")
    print(f"Recall   : {recall_score(y_test, pred):.4f}")
    print(f"F1-score : {f1_score(y_test, pred):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
    print("Classification report:\n", classification_report(y_test, pred))
    return model

# Full decision tree.
full_tree = evaluate(
    DecisionTreeClassifier(random_state=42),
    "Decision Tree (unrestricted depth)"
)

# Restricted tree requested in the assignment.
restricted_tree = evaluate(
    DecisionTreeClassifier(max_depth=3, random_state=42),
    "Decision Tree (max_depth=3)"
)

# Compare performance.
full_pred = full_tree.predict(X_test_imp)
restricted_pred = restricted_tree.predict(X_test_imp)
comparison = pd.DataFrame({
    "Model": ["Unrestricted Tree", "Max Depth = 3"],
    "Accuracy": [accuracy_score(y_test, full_pred), accuracy_score(y_test, restricted_pred)],
    "Precision": [precision_score(y_test, full_pred), precision_score(y_test, restricted_pred)],
    "Recall": [recall_score(y_test, full_pred), recall_score(y_test, restricted_pred)],
    "F1-score": [f1_score(y_test, full_pred), f1_score(y_test, restricted_pred)],
})
print("\n=== Model Comparison ===")
print(comparison.round(4).to_string(index=False))

# Feature importance from the unrestricted tree.
importance = pd.Series(
    full_tree.feature_importances_, index=X.columns
).sort_values(ascending=False)
print("\nFeature importance:\n", importance)

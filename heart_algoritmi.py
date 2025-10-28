import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# 1. Încărcare date
# -------------------------------
df_train = pd.read_csv("heart_4_train_final.csv")
df_test = pd.read_csv("heart_4_test_final.csv")

# -------------------------------
# 2. X și y
# -------------------------------
target = 'chd_risk'
X_train = df_train.drop(columns=[target])
y_train = df_train[target]

X_test = df_test.drop(columns=[target])
y_test = df_test[target]

# -------------------------------
# 3. One-hot encoding pentru categorice
# -------------------------------
categorice = X_train.select_dtypes(include=['object', 'bool', 'category']).columns.tolist()

encoder = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorice)
    ],
    remainder='passthrough'
)

X_train_encoded = encoder.fit_transform(X_train)
X_test_encoded = encoder.transform(X_test)

# -------------------------------
# 4. Decision Tree
# -------------------------------
tree_model = DecisionTreeClassifier(
    max_depth=5,
    min_samples_leaf=5,
    criterion='gini',
    class_weight='balanced',
    random_state=42
)
tree_model.fit(X_train_encoded, y_train)
y_pred_tree = tree_model.predict(X_test_encoded)

print("\n=== Decision Tree Classifier ===")
print(classification_report(y_test, y_pred_tree))

cm = confusion_matrix(y_test, y_pred_tree)
plt.figure(figsize=(4, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title("Decision Tree - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("decision_tree_conf_matrix.png", dpi=300)
plt.close()

# -------------------------------
# 5. Random Forest
# -------------------------------
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_leaf=5,
    criterion='gini',
    class_weight='balanced',
    random_state=42
)
rf_model.fit(X_train_encoded, y_train)
y_pred_rf = rf_model.predict(X_test_encoded)

print("\n=== Random Forest Classifier ===")
print("Matrice de confuzie:")
print(confusion_matrix(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# -------------------------------
# 6. Logistic Regression (manual)
# -------------------------------
def predict_logistic(X, w):
    return 1 / (1 + np.exp(-np.dot(X, w)))

def accuracy(y_pred, y_true):
    return np.mean((y_pred >= 0.5) == y_true)

def nll(y_pred, y_true):
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def train_logistic(X, y, lr=0.01, epochs=1000):
    N, D = X.shape
    w = np.zeros(D)

    train_acc, train_nll = [], []

    for _ in range(epochs):
        y_pred = predict_logistic(X, w)
        grad = np.dot(X.T, (y_pred - y)) / N
        w -= lr * grad

        train_acc.append(accuracy(y_pred, y))
        train_nll.append(nll(y_pred, y))

    return w, train_acc, train_nll

# Convertim în numpy arrays
X_train_np = np.array(X_train_encoded)
X_test_np = np.array(X_test_encoded)
y_train_np = np.array(y_train)
y_test_np = np.array(y_test)

# Train + Eval
w, train_acc, train_nll = train_logistic(X_train_np, y_train_np, lr=0.01, epochs=1000)
y_test_pred_prob = predict_logistic(X_test_np, w)
test_acc = [accuracy(y_test_pred_prob, y_test_np)]
test_nll = [nll(y_test_pred_prob, y_test_np)]

print("\n=== Manual Logistic Regression Evaluation ===")
print(f"Train Accuracy: {train_acc[-1]:.4f}")
print(f"Test Accuracy: {test_acc[-1]:.4f}")
print(f"Train NLL: {train_nll[-1]:.4f}")
print(f"Test NLL: {test_nll[-1]:.4f}")


from sklearn.neural_network import MLPClassifier

# -------------------------------
# 7. MLP (Neural Network)
# -------------------------------
mlp_model = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation='relu',
    solver='adam',
    learning_rate_init=0.001,
    max_iter=200,
    batch_size=32,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    random_state=42
)

mlp_model.fit(X_train_encoded, y_train)
y_pred_mlp = mlp_model.predict(X_test_encoded)

print("\n=== MLP Classifier ===")
print(classification_report(y_test, y_pred_mlp))

cm_mlp = confusion_matrix(y_test, y_pred_mlp)
plt.figure(figsize=(4, 4))
sns.heatmap(cm_mlp, annot=True, fmt="d", cmap="Purples", cbar=False)
plt.title("MLP - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("mlp_conf_matrix.png", dpi=300)
plt.close()

# -------------------------------
# 8. Plot Loss Curve
# -------------------------------
plt.plot(mlp_model.loss_curve_)
plt.title("MLP - Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig("mlp_loss_curve.png", dpi=300)
plt.close()

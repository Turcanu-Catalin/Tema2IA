import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# 1. Încărcare date
# -------------------------------
df_train = pd.read_csv("pirvision_train_final.csv")
df_test = pd.read_csv("pirvision_test_final.csv")

# -------------------------------
# 2. Separare X și y
# -------------------------------
X_train = df_train.drop(columns=["Class"])
y_train = df_train["Class"]
X_test = df_test.drop(columns=["Class"])
y_test = df_test["Class"]

# -------------------------------
# 3. Arbore de decizie
# -------------------------------
tree_model = DecisionTreeClassifier(
    max_depth=10,
    min_samples_leaf=5,
    criterion='gini',
    class_weight='balanced',
    random_state=42
)

tree_model.fit(X_train, y_train)
y_pred_tree = tree_model.predict(X_test)

print("\n=== Decision Tree ===")
print(classification_report(y_test, y_pred_tree))

cm_tree = confusion_matrix(y_test, y_pred_tree)
plt.figure(figsize=(6, 5))
sns.heatmap(cm_tree, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title("Decision Tree - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("pirvision_tree_conf_matrix.png", dpi=300)
plt.close()

# -------------------------------
# 4. Random Forest
# -------------------------------
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=5,
    class_weight='balanced',
    random_state=42
)

rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

print("\n=== Random Forest ===")
print(classification_report(y_test, y_pred_rf))

cm_rf = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(6, 5))
sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Greens", cbar=False)
plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("pirvision_rf_conf_matrix.png", dpi=300)
plt.close()

# -------------------------------
# 5. Rețea Neurală (MLP)
# -------------------------------
mlp_model = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation='relu',
    solver='adam',
    max_iter=200,
    early_stopping=True,
    learning_rate_init=0.001,
    batch_size=32,
    validation_fraction=0.1,
    random_state=42
)


mlp_model.fit(X_train, y_train)
y_pred_mlp = mlp_model.predict(X_test)

print("\n=== MLP Classifier ===")
print(classification_report(y_test, y_pred_mlp))

cm_mlp = confusion_matrix(y_test, y_pred_mlp)
plt.figure(figsize=(6, 5))
sns.heatmap(cm_mlp, annot=True, fmt="d", cmap="Purples", cbar=False)
plt.title("MLP - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("pirvision_mlp_conf_matrix.png", dpi=300)
plt.close()

plt.plot(mlp_model.loss_curve_)
plt.title("MLP - Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig("pirvision_mlp_loss_curve.png", dpi=300)
plt.close()

# -------------------------------
# 6. Logistic Regression - Manual OvR (corectat)
# -------------------------------

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true)

def nll(y_prob, y_true_binary):
    eps = 1e-15
    y_prob = np.clip(y_prob, eps, 1 - eps)
    return -np.mean(y_true_binary * np.log(y_prob) + (1 - y_true_binary) * np.log(1 - y_prob))

def train_logistic_ovr(X, y, class_list, lr=0.01, epochs=500):
    N, D = X.shape
    K = len(class_list)
    W = np.zeros((K, D))
    losses = []

    for idx, cls in enumerate(class_list):
        y_bin = (y == cls).astype(int)
        w = np.zeros(D)
        class_losses = []

        for _ in range(epochs):
            y_pred = sigmoid(np.dot(X, w))
            grad = np.dot(X.T, (y_pred - y_bin)) / N
            w -= lr * grad
            class_losses.append(nll(y_pred, y_bin))

        W[idx, :] = w
        losses.append(class_losses)

    return W, losses

def predict_ovr(X, W):
    scores = sigmoid(np.dot(X, W.T))  # N x C
    return np.argmax(scores, axis=1)

# Pregătim datele pentru numpy
X_train_np = np.array(X_train)
X_test_np = np.array(X_test)
y_train_np = np.array(y_train)
y_test_np = np.array(y_test)

# Determinăm toate clasele reale din train + test
all_classes = np.union1d(np.unique(y_train_np), np.unique(y_test_np))

# Antrenăm OvR manual doar pentru aceste clase
W, losses = train_logistic_ovr(X_train_np, y_train_np, class_list=all_classes, lr=0.01, epochs=500)

# Predict (pe clase reale)
y_pred_index = predict_ovr(X_test_np, W)
y_pred_manual = all_classes[y_pred_index]  # convertim indexul în eticheta reală

# Evaluare
acc = accuracy(y_pred_manual, y_test_np)
print("\n=== Manual Logistic Regression (OvR - corectat) ===")
print(f"Test Accuracy: {acc:.4f}")
print(classification_report(y_test_np, y_pred_manual))

# Confusion Matrix
cm_manual = confusion_matrix(y_test_np, y_pred_manual)
plt.figure(figsize=(6, 5))
sns.heatmap(cm_manual, annot=True, fmt="d", cmap="Oranges", cbar=False)
plt.title("Manual Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("pirvision_manual_logreg_conf_matrix.png", dpi=300)
plt.close()

# Curbe NLL pentru fiecare clasă
for i, class_losses in enumerate(losses):
    plt.plot(class_losses, label=f"Class {all_classes[i]}")

plt.title("Manual Logistic Regression - NLL per Class")
plt.xlabel("Epoch")
plt.ylabel("NLL")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("pirvision_manual_logreg_loss_curve.png", dpi=300)
plt.close()

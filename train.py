import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from model import MLPClassifier
from config import HYPERPARAMS
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import os
from torch.optim.lr_scheduler import ReduceLROnPlateau
import shap
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, auc as sklearn_auc



# 🔹 Caricamento dati
X_train = pd.read_csv("preprocessing/X_train.csv").values
y_train = pd.read_csv("preprocessing/y_train.csv").values.ravel()
X_val = pd.read_csv("preprocessing/X_val.csv").values
y_val = pd.read_csv("preprocessing/y_val.csv").values.ravel()
X_test_df = pd.read_csv("preprocessing/X_test.csv")
X_test= X_test_df.values
y_test = pd.read_csv("preprocessing/y_test.csv").values.ravel()

# 🔹 Conversione in tensori
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

# 🔹 DataLoader
train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=HYPERPARAMS["batch_size"], shuffle=True)
val_loader = DataLoader(TensorDataset(X_val_tensor, y_val_tensor), batch_size=HYPERPARAMS["batch_size"])

# 🔹 Modello
model = MLPClassifier(
    input_dim=X_train.shape[1],
    hidden_dim=HYPERPARAMS["hidden_dim"],
    num_layers=HYPERPARAMS["num_layers"],
    dropout=HYPERPARAMS["dropout"]
)

# 🔹 Loss e ottimizzatore
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=HYPERPARAMS["learning_rate"])
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

# 🔹 Tracking delle loss
train_losses = []
val_losses = []

progress_bar = tqdm(range(HYPERPARAMS["epochs"]), desc="Training", leave=True)

for epoch in progress_bar:
    model.train()
    epoch_train_loss = 0.0

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        output = model(X_batch)
        loss = criterion(output, y_batch)
        loss.backward()
        optimizer.step()
        epoch_train_loss += loss.item()

    avg_train_loss = epoch_train_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    model.eval()
    with torch.no_grad():
        val_output = model(X_val_tensor)
        val_loss = criterion(val_output, y_val_tensor)
        val_losses.append(val_loss.item())
        scheduler.step(val_loss.item())
    # 🔄 Aggiorna la barra
    progress_bar.set_description(f"Epoch {epoch+1}/{HYPERPARAMS['epochs']}")
    progress_bar.set_postfix({
        "Train Loss": f"{avg_train_loss:.4f}",
        "Val Loss": f"{val_loss.item():.4f}"
    })


# 📈 Grafico delle loss
plt.figure(figsize=(8, 5))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Andamento delle Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
os.makedirs("plots", exist_ok=True)
plt.savefig("plots/loss_curve.png")
plt.show()

# 🔹 Inferenza su test
model.eval()
with torch.no_grad():
    test_logits = model(X_test_tensor)
    test_probs = test_logits  # già sigmoid nel modello
    test_preds = (test_probs > HYPERPARAMS["threshold"]).int()


accuracy = accuracy_score(y_test, test_preds)
precision = precision_score(y_test, test_preds)
recall = recall_score(y_test, test_preds)
f1 = f1_score(y_test, test_preds)
auc = roc_auc_score(y_test, test_probs)

print("\n📊 Metriche su Test:")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"AUC:       {auc:.4f}")

#confusion matrix

cm = confusion_matrix(y_test, test_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.show()


fpr, tpr, _ = roc_curve(y_test, test_probs)
roc_auc = sklearn_auc(fpr, tpr)


plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], 'r--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.show()


# 🔹 Funzione wrapper per il modello
def model_predict(x_numpy):
    x_tensor = torch.tensor(x_numpy, dtype=torch.float32)
    with torch.no_grad():
        return model(x_tensor).numpy()

# 🔹 Seleziona un subset dei dati per SHAP
X_explain = X_test[:100]  # usa solo 100 campioni per velocità
feature_names = X_test_df.columns.tolist()

# 🔹 Crea l'explainer
explainer = shap.KernelExplainer(model_predict, X_explain)

# 🔹 Calcola i valori SHAP
shap_values = explainer.shap_values(X_explain)

# 🔹 Visualizza il summary plot
shap.summary_plot(
    shap_values,
    X_explain,
    feature_names=feature_names
)
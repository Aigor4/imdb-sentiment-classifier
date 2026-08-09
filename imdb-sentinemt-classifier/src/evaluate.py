import torch
import pickle as pkl
from model import SentimentModel
from dataloader import test_loader
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix

with open("../models/vocab.pkl", "rb") as f:
    data = pkl.load(f)
vocab = data["vocab"]
max_len = data["max_len"]
model = SentimentModel(vocab_size=len(vocab))
model.load_state_dict(torch.load("../models/model.pt"))
model.eval()

all_preds = []
all_probs = []
all_labels = []

with torch.no_grad():
    for batch in test_loader:
        x, y = batch
        outputs = model(x)
        preds = (outputs >= 0.5).float()
        all_preds.extend(preds.tolist())
        all_probs.extend(outputs.tolist())
        all_labels.extend(y.tolist())

print("Accuracy:", accuracy_score(all_labels, all_preds))
print("Precision:", precision_score(all_labels, all_preds))
print("Recall:", recall_score(all_labels, all_preds))
print("F1:", f1_score(all_labels, all_preds))
print("ROC-AUC:", roc_auc_score(all_labels, all_probs))
print("Confusion matrix:\n", confusion_matrix(all_labels, all_preds))
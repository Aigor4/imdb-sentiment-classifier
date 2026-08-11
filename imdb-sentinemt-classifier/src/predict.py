import torch
import pickle as pkl
from model import SentimentModel
from etl import transform

with open("../models/vocab.pkl", "rb") as f:
    data = pkl.load(f)
vocab = data["vocab"]
max_len = data["max_len"]
model = SentimentModel(vocab_size=len(vocab))
model.load_state_dict(torch.load("../models/model.pt"))
model.eval()

def predict(text):
    text = transform(text)
    words = text.split()
    indices = [vocab.get(word, vocab["<UNK>"]) for word in words]
    if len(indices) > max_len:
        indices = indices[:max_len]
    else:
        pad_len = max_len - len(indices)
        indices = indices + [0] * pad_len
    tensor = torch.tensor(indices, dtype=torch.long)
    tensor = tensor.unsqueeze(0)
    with torch.no_grad():
        output = model(tensor)
        if output >= 0.5:
            return "positive", output.item()
        else:
            return "negative", 1 - output.item()
if __name__ == "__main__":
    text = input("Enter a review: ")
    print(predict(text))

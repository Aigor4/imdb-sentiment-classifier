import torch
import torch.nn as nn
import torch.optim as optim
from model import SentimentModel
from dataset import vocab
from dataloader import train_loader
import pickle as pkl

model = SentimentModel(vocab_size=len(vocab))
loss_fn = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 5

for epoch in range(num_epochs):
    total_loss = 0
    for batch in train_loader:
        x, y = batch
        optimizer.zero_grad()
        outputs = model(x)
        loss = loss_fn(outputs, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(total_loss/len(train_loader)) ##mean for epoch

torch.save(model.state_dict(), "../models/model.pt")
with open('../models/vocab.pkl', 'wb') as f:
    pkl.dump(vocab, f)


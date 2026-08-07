from torch.utils.data import DataLoader
from dataset import *

train_dataset = IMDBDataset(X_train, y_train, vocab, max_len)
test_dataset = IMDBDataset(X_test, y_test, vocab, max_len)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
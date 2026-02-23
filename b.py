import torch as t
import torch.optim as optim
import os
import matplotlib.pyplot as plt
import torch.nn as nn
from torchvision import datasets
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor, Lambda

train_set = datasets.FashionMNIST(
    root='data',
    train=True,
    download=True,
    transform=ToTensor(),
)
test_set = datasets.FashionMNIST(
    root='data',
    train=False,
    download=True,
    transform=ToTensor()
)

training = DataLoader(train_set, batch_size=64, shuffle=True)
testing = DataLoader(test_set, batch_size=64, shuffle=True)

class NN(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.vector = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 100),
            nn.ReLU(),
            nn.Linear(100, 10)
        )

    def forward(self, X):
        X = self.flatten(X)
        logits = self.vector(X)
        return logits
model  = NN()
LOSS = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = 0.0001)
epochs = 10
for epoch in range(epochs):
    for x_train, y_train in training:
        #forward
        pred = model(x_train)

        #Loss
        loss = LOSS(pred, y_train)

        #backprop
        loss.backward()
        #clear accumulation
        optimizer.zero_grad()

        #update
        optimizer.step()


#testing

correct = 0
model.eval()

with t.no_grad():
    for X, y in testing:
        pred = model(X)

        correct += (pred.argmax(1) == y).type(t.float).sum().item()

acc = (correct /(len(test_set))) * 100
print(f"accuracy is {acc:.5f}")

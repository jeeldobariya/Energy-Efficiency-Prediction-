import io
import pickle
import requests
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from model import EnergyNet

print("Downloading UCI Energy Efficiency dataset...")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
r = requests.get(url, timeout=60)
df = pd.read_excel(io.BytesIO(r.content), engine="openpyxl")

df = df.dropna(axis=1, how="all").dropna(axis=0, how="any")
df.columns = [
    "relative_compactness", "surface_area", "wall_area", "roof_area",
    "overall_height", "orientation", "glazing_area", "glazing_distribution",
    "heating_load", "cooling_load"
]
print(f"Dataset loaded: {df.shape}")

X = df.iloc[:, :8].values
y = df[["heating_load", "cooling_load"]].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

class EnergyDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(EnergyDataset(X_train, y_train), batch_size=32, shuffle=True)

model = EnergyNet()
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 150
print("Training model...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    for X_batch, y_batch in train_loader:
        pred = model(X_batch)
        loss = loss_fn(pred, y_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if epoch % 50 == 0:
        print(f"  Epoch {epoch}/{EPOCHS}")

torch.save(model.state_dict(), "model.pth")
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("Saved model.pth and scaler.pkl")

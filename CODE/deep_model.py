import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from config import (
    DEEP_CONV1_FILTERS, DEEP_CONV2_FILTERS, DEEP_LSTM_HIDDEN,
    DEEP_LSTM_LAYERS, DEEP_DENSE_HIDDEN, DEEP_DROPOUT,
    DEEP_LEARNING_RATE, DEEP_WEIGHT_DECAY, DEEP_EPOCHS,
    DEEP_PATIENCE, DEEP_GRAD_CLIP
)


class GNSSDataset(Dataset):
    def __init__(self, time_series, static_features, labels):
        self.ts = torch.FloatTensor(time_series)
        self.sf = torch.FloatTensor(static_features)
        self.labels = torch.FloatTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.ts[idx], self.sf[idx], self.labels[idx]


class SpoofShieldNet(nn.Module):
    def __init__(self, ts_dim=10, static_dim=20, window=30, dropout=DEEP_DROPOUT):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv1d(ts_dim, DEEP_CONV1_FILTERS, 3, padding=1),
            nn.BatchNorm1d(DEEP_CONV1_FILTERS),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(DEEP_CONV1_FILTERS, DEEP_CONV2_FILTERS, 3, padding=1),
            nn.BatchNorm1d(DEEP_CONV2_FILTERS),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(
            DEEP_CONV2_FILTERS, DEEP_LSTM_HIDDEN,
            DEEP_LSTM_LAYERS, batch_first=True,
            dropout=dropout, bidirectional=False,
        )

        self.branch_b = nn.Sequential(
            nn.Linear(static_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.fusion = nn.Sequential(
            nn.Linear(DEEP_LSTM_HIDDEN + 32, DEEP_DENSE_HIDDEN),
            nn.ReLU(),
            nn.Dropout(dropout * 1.3),
            nn.Linear(DEEP_DENSE_HIDDEN, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, ts, sf):
        x = ts.permute(0, 2, 1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.permute(0, 2, 1)
        _, (h, _) = self.lstm(x)
        xa = h[-1]

        xb = self.branch_b(sf)

        out = self.fusion(torch.cat([xa, xb], dim=1))
        return out.squeeze(1)


class Trainer:
    def __init__(self, model, lr=DEEP_LEARNING_RATE, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=DEEP_WEIGHT_DECAY
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=DEEP_EPOCHS
        )
        self.criterion = nn.BCELoss()
        self.history = {"train_loss": [], "val_loss": [], "val_acc": []}

    def train_epoch(self, loader):
        self.model.train()
        total = 0
        for ts, sf, y in loader:
            ts, sf, y = ts.to(self.device), sf.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            pred = self.model(ts, sf)
            loss = self.criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), DEEP_GRAD_CLIP)
            self.optimizer.step()
            total += loss.item()
        self.scheduler.step()
        return total / len(loader)

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        preds, labels, total = [], [], 0
        for ts, sf, y in loader:
            ts, sf, y = ts.to(self.device), sf.to(self.device), y.to(self.device)
            p = self.model(ts, sf)
            total += self.criterion(p, y).item()
            preds.extend(p.cpu().numpy())
            labels.extend(y.cpu().numpy())

        preds, labels = np.array(preds), np.array(labels)
        acc = np.mean((preds > 0.5).astype(int) == labels)
        return {
            "loss": total / len(loader),
            "accuracy": acc,
            "predictions": preds,
            "labels": labels,
        }

    def fit(self, train_loader, val_loader, epochs=DEEP_EPOCHS, patience=DEEP_PATIENCE):
        best_loss, wait, best_state = float("inf"), 0, None

        for ep in range(epochs):
            tl = self.train_epoch(train_loader)
            vm = self.evaluate(val_loader)

            self.history["train_loss"].append(tl)
            self.history["val_loss"].append(vm["loss"])
            self.history["val_acc"].append(vm["accuracy"])

            if ep % 5 == 0:
                print(f"  Epoch {ep:3d} | TL: {tl:.4f} | VL: {vm['loss']:.4f} | VA: {vm['accuracy']:.4f}")

            if vm["loss"] < best_loss:
                best_loss = vm["loss"]
                wait = 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    print(f"  Early stopping at epoch {ep}")
                    break

        if best_state:
            self.model.load_state_dict(best_state)
        return self.history
        
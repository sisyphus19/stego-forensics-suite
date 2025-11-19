# src/steganalysis/cnn_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleStegoCNN(nn.Module):
    """
    Simple CNN for binary steganalysis on 128x128 grayscale patches.
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)

        # 128 -> 64 -> 32 -> 16 => 64 filters at 16x16 → 64*16*16 = 16384 features
        self.fc1 = nn.Linear(64 * 16 * 16, 256)
        self.fc2 = nn.Linear(256, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # 16, 64, 64
        x = self.pool(F.relu(self.conv2(x)))   # 32, 32, 32
        x = self.pool(F.relu(self.conv3(x)))   # 64, 16, 16
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

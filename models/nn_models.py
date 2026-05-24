import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
from common.config import Config


class SimpleMLP(nn.Module):
    def __init__(self, input_size=None, hidden_size=None, output_size=None):
        super().__init__()
        self.input_size = input_size or Config.MODEL_INPUT_SIZE
        self.hidden_size = hidden_size or Config.MODEL_HIDDEN_SIZE
        self.output_size = output_size or Config.MODEL_OUTPUT_SIZE
        
        self.fc1 = nn.Linear(self.input_size, self.hidden_size)
        self.fc2 = nn.Linear(self.hidden_size, self.output_size)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class CNNModel(nn.Module):
    def __init__(self, output_size=None):
        super().__init__()
        self.output_size = output_size or Config.MODEL_OUTPUT_SIZE
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, self.output_size)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = x.view(-1, 1, 28, 28)
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def get_model(model_type='mlp', **kwargs):
    if model_type.lower() == 'mlp':
        return SimpleMLP(**kwargs)
    elif model_type.lower() == 'cnn':
        return CNNModel(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

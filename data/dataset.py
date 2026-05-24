import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
import numpy as np
from common.config import Config


def get_mnist_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
        transforms.Lambda(lambda x: x.view(-1))
    ])


def load_mnist_data(data_dir='./data'):
    transform = get_mnist_transform()
    
    train_dataset = datasets.MNIST(
        data_dir,
        train=True,
        download=True,
        transform=transform
    )
    
    test_dataset = datasets.MNIST(
        data_dir,
        train=False,
        download=True,
        transform=transform
    )
    
    return train_dataset, test_dataset


def split_dataset_by_client(dataset, num_clients, iid=True, alpha=0.5):
    num_samples = len(dataset)
    
    if iid:
        indices = np.random.permutation(num_samples)
        split_size = num_samples // num_clients
        
        client_indices = []
        for i in range(num_clients):
            start_idx = i * split_size
            end_idx = start_idx + split_size if i < num_clients - 1 else num_samples
            client_indices.append(indices[start_idx:end_idx])
        
    else:
        labels = np.array([dataset[i][1] for i in range(num_samples)])
        num_classes = len(np.unique(labels))
        
        client_indices = [[] for _ in range(num_clients)]
        
        for c in range(num_classes):
            class_indices = np.where(labels == c)[0]
            np.random.shuffle(class_indices)
            
            dirichlet_dist = np.random.dirichlet([alpha] * num_clients)
            class_split = (dirichlet_dist * len(class_indices)).astype(int)
            
            idx = 0
            for client_idx, count in enumerate(class_split):
                client_indices[client_idx].extend(class_indices[idx:idx + count])
                idx += count
    
    client_datasets = [Subset(dataset, indices) for indices in client_indices]
    return client_datasets


def create_client_dataloaders(num_clients=2, batch_size=None, iid=True, data_dir='./data'):
    batch_size = batch_size or Config.BATCH_SIZE
    
    train_dataset, test_dataset = load_mnist_data(data_dir)
    
    client_train_datasets = split_dataset_by_client(train_dataset, num_clients, iid=iid)
    
    client_test_datasets = split_dataset_by_client(test_dataset, num_clients, iid=True)
    
    train_loaders = [
        DataLoader(ds, batch_size=batch_size, shuffle=True)
        for ds in client_train_datasets
    ]
    
    test_loaders = [
        DataLoader(ds, batch_size=batch_size, shuffle=False)
        for ds in client_test_datasets
    ]
    
    return train_loaders, test_loaders


def create_single_dataloader(batch_size=None, train=True, data_dir='./data'):
    batch_size = batch_size or Config.BATCH_SIZE
    
    train_dataset, test_dataset = load_mnist_data(data_dir)
    dataset = train_dataset if train else test_dataset
    
    return DataLoader(dataset, batch_size=batch_size, shuffle=train)

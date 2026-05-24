#!/usr/bin/env python3
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import torch
import torch.nn as nn
from client import FederatedClient
from data import create_single_dataloader
from models import get_model
from common.config import Config


def main():
    parser = argparse.ArgumentParser(description='Start Federated Learning Client')
    parser.add_argument('--client-id', type=str, help='Client ID (auto-generated if not provided)')
    parser.add_argument('--server', type=str, default='localhost:50051', help='Server address')
    parser.add_argument('--epochs', type=int, default=Config.LOCAL_EPOCHS, help='Number of local epochs')
    parser.add_argument('--rounds', type=int, default=Config.MAX_ROUNDS, help='Number of federated rounds')
    parser.add_argument('--batch-size', type=int, default=Config.BATCH_SIZE, help='Batch size')
    parser.add_argument('--lr', type=float, default=Config.LEARNING_RATE, help='Learning rate')
    parser.add_argument('--data-dir', type=str, default='./data', help='Data directory')
    parser.add_argument('--model-type', type=str, default='mlp', choices=['mlp', 'cnn'], help='Model type')
    parser.add_argument('--disable-secure-agg', action='store_true', help='Disable secure aggregation')
    args = parser.parse_args()

    print("=" * 50)
    print("  Federated Learning Client")
    print("=" * 50)
    print(f"Server: {args.server}")
    print(f"Local epochs: {args.epochs}")
    print(f"Federated rounds: {args.rounds}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Model type: {args.model_type}")
    print("=" * 50)
    print()

    print("Loading data...")
    train_loader = create_single_dataloader(
        batch_size=args.batch_size,
        train=True,
        data_dir=args.data_dir
    )
    test_loader = create_single_dataloader(
        batch_size=args.batch_size,
        train=False,
        data_dir=args.data_dir
    )
    print("Data loaded successfully!")
    print()

    model = get_model(model_type=args.model_type)
    print(f"Model initialized: {args.model_type}")
    print()

    client = FederatedClient(
        client_id=args.client_id,
        server_address=args.server,
        use_secure_aggregation=not args.disable_secure_agg
    )
    
    print(f"Client ID: {client.client_id}")
    print(f"Enclave ID: {client.enclave_id}")
    print()

    client.initialize_model(model, optimizer_class=torch.optim.SGD, lr=args.lr)
    client.set_data_loaders(train_loader, test_loader)

    print("Registering with server...")
    if not client.register():
        print("Failed to register with server. Exiting.")
        return
    print()

    print("Starting federated training...")
    print()
    
    for round_idx in range(args.rounds):
        print(f"\n--- Round {round_idx + 1}/{args.rounds} ---")

        global_model = client.get_global_model()
        if global_model is not None:
            client._enclave.load_global_model(global_model)
            print("Loaded global model")
        
        print("Evaluating global model...")
        client.evaluate_local()

        print("Training local model...")
        metrics = client.train_local(epochs=args.epochs)
        
        if metrics is None:
            print("Training failed")
            break

        sample_count = metrics.get('samples', 0)
        
        print("Sending gradients to server...")
        success, server_round, continue_training = client.send_gradients(sample_count)

        if not success:
            print("Failed to send gradients")
            break

        if not continue_training:
            print("Server indicates training is complete")
            break

    print("\n" + "=" * 50)
    print("Federated training completed!")
    print("=" * 50)
    
    print("\nFinal model evaluation:")
    client.evaluate_local()
    
    client.disconnect()


if __name__ == '__main__':
    main()

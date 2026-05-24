#!/usr/bin/env python3
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import threading
import time
import torch
import torch.nn as nn

from server import FLServer
from client import FederatedClient
from data import create_client_dataloaders
from models import get_model
from common.config import Config


def run_client(client_id, train_loader, test_loader, server_address, args):
    print(f"Starting client {client_id}...")
    
    model = get_model(model_type=args.model_type)
    
    client = FederatedClient(
        client_id=f"client_{client_id}",
        server_address=server_address,
        use_secure_aggregation=not args.disable_secure_agg
    )
    
    client.initialize_model(model, optimizer_class=torch.optim.SGD, lr=args.lr)
    client.set_data_loaders(train_loader, test_loader)
    
    time.sleep(1)
    
    if not client.register():
        print(f"Client {client_id} failed to register")
        return
    
    for round_idx in range(args.rounds):
        global_model = client.get_global_model()
        if global_model is not None:
            client._enclave.load_global_model(global_model)
        
        client.train_local(epochs=args.epochs)
        
        sample_count = len(train_loader.dataset)
        success, server_round, continue_training = client.send_gradients(sample_count)
        
        if not success or not continue_training:
            break
    
    client.disconnect()
    print(f"Client {client_id} finished")


def main():
    parser = argparse.ArgumentParser(description='Run Federated Learning Simulation')
    parser.add_argument('--num-clients', type=int, default=3, help='Number of clients')
    parser.add_argument('--host', type=str, default='localhost', help='Server host')
    parser.add_argument('--port', type=int, default=50051, help='Server port')
    parser.add_argument('--epochs', type=int, default=Config.LOCAL_EPOCHS, help='Local epochs per round')
    parser.add_argument('--rounds', type=int, default=Config.MAX_ROUNDS, help='Number of federated rounds')
    parser.add_argument('--batch-size', type=int, default=Config.BATCH_SIZE, help='Batch size')
    parser.add_argument('--lr', type=float, default=Config.LEARNING_RATE, help='Learning rate')
    parser.add_argument('--data-dir', type=str, default='./data', help='Data directory')
    parser.add_argument('--model-type', type=str, default='mlp', choices=['mlp', 'cnn'], help='Model type')
    parser.add_argument('--iid', action='store_true', default=True, help='Use IID data split')
    parser.add_argument('--disable-secure-agg', action='store_true', help='Disable secure aggregation')
    args = parser.parse_args()

    server_address = f"{args.host}:{args.port}"

    print("=" * 60)
    print("  Federated Learning Simulation with SGX Enclaves")
    print("=" * 60)
    print(f"Number of clients: {args.num_clients}")
    print(f"Server address: {server_address}")
    print(f"Local epochs: {args.epochs}")
    print(f"Federated rounds: {args.rounds}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Model type: {args.model_type}")
    print(f"Data split: {'IID' if args.iid else 'Non-IID'}")
    print("=" * 60)
    print()

    print("Preparing data for clients...")
    train_loaders, test_loaders = create_client_dataloaders(
        num_clients=args.num_clients,
        batch_size=args.batch_size,
        iid=args.iid,
        data_dir=args.data_dir
    )
    print("Data prepared!")
    print()

    print("Starting server...")
    server = FLServer(
        host=args.host,
        port=args.port,
        enable_secure_aggregation=not args.disable_secure_agg
    )
    server.start(max_workers=args.num_clients + 2)
    print("Server started!")
    print()

    time.sleep(1)

    print("Starting clients...")
    client_threads = []
    
    for i in range(args.num_clients):
        thread = threading.Thread(
            target=run_client,
            args=(i + 1, train_loaders[i], test_loaders[i], server_address, args)
        )
        thread.daemon = True
        thread.start()
        client_threads.append(thread)
        time.sleep(0.5)

    print(f"\nAll {args.num_clients} clients started!")
    print("Waiting for simulation to complete...\n")

    for thread in client_threads:
        thread.join()

    print("\n" + "=" * 60)
    print("Simulation completed!")
    print("=" * 60)
    
    time.sleep(1)
    server.stop()
    print("Server stopped.")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
import sys
import os

def main():
    print("=" * 60)
    print("  Federated Learning System - Code Verification")
    print("=" * 60)
    print()
    
    files_to_check = [
        ('proto/federated.proto', 'gRPC Protocol Definition'),
        ('common/crypto.py', 'Encryption Module'),
        ('common/model_utils.py', 'Model Serialization'),
        ('common/config.py', 'Configuration'),
        ('server/server.py', 'Aggregation Server'),
        ('server/aggregator.py', 'FedAvg Aggregator'),
        ('enclave/sgx_enclave.py', 'SGX Enclave Simulator'),
        ('client/fl_client.py', 'Federated Client'),
        ('data/dataset.py', 'Data Loading'),
        ('models/nn_models.py', 'Neural Network Models'),
        ('run_server.py', 'Server Launcher'),
        ('run_client.py', 'Client Launcher'),
        ('run_simulation.py', 'Simulation Launcher'),
    ]
    
    all_exist = True
    for filepath, description in files_to_check:
        full_path = os.path.join(os.path.dirname(__file__), filepath)
        exists = os.path.exists(full_path)
        status = "✓" if exists else "✗"
        size = os.path.getsize(full_path) if exists else 0
        print(f"{status} {description:<30} [{filepath}] {size} bytes")
        if not exists:
            all_exist = False
    
    print()
    print("=" * 60)
    if all_exist:
        print("All files created successfully!")
        print()
        print("Next steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Generate gRPC code: python generate_grpc_code.py")
        print("3. Run simulation: python run_simulation.py --num-clients 3")
    else:
        print("Some files are missing!")
    print("=" * 60)
    
    return 0 if all_exist else 1

if __name__ == '__main__':
    sys.exit(main())

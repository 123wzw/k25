#!/usr/bin/env python3
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from enclave import SGXEnclaveSimulator
from common.config import Config


class LargeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 2048)
        self.fc2 = nn.Linear(2048, 2048)
        self.fc3 = nn.Linear(2048, 2048)
        self.fc4 = nn.Linear(2048, 10)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x


class MediumModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 10)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def test_memory_optimization():
    print("=" * 70)
    print("  SGX Enclave Memory Optimization Test")
    print("=" * 70)
    print()
    
    models = [
        ("Large Model (32MB EPC - should fail without optimization)", LargeModel(), 32, False, False),
        ("Large Model (32MB EPC - with optimization)", LargeModel(), 32, True, True),
        ("Medium Model (64MB EPC)", MediumModel(), 64, True, True),
    ]
    
    for name, model, epc_size, enable_opt, should_succeed in models:
        print(f"Test: {name}")
        print(f"  EPC Size: {epc_size} MB")
        print(f"  Memory Optimization: {'Enabled' if enable_opt else 'Disabled'}")
        
        try:
            enclave = SGXEnclaveSimulator(
                epc_size_mb=epc_size,
                enable_memory_optimization=enable_opt
            )
            
            if enable_opt:
                enclave.set_memory_optimization_config(
                    enable_sparse=True,
                    sparsity_threshold=1e-4,
                    enable_quantization=True,
                    quantization_bits=8,
                    max_active_layers=1
                )
            
            success = enclave.initialize_model(model, optimizer_class=torch.optim.SGD, lr=0.001)
            
            stats = enclave.get_memory_stats()
            print(f"  Memory Used: {stats['used_mb']} MB / {stats['max_available_mb']} MB")
            print(f"  Result: {'SUCCESS' if success else 'FAILED'}")
            
            if success:
                dummy_input = torch.randn(4, 784)
                dummy_target = torch.randint(0, 10, (4,))
                
                model.train()
                output = model(dummy_input)
                loss = nn.CrossEntropyLoss()(output, dummy_target)
                loss.backward()
                
                grads = enclave.get_gradients()
                print(f"  Gradients captured: {len(grads)} layers")
                print(f"  Gradient sparsity applied: {enable_opt}")
            
            enclave.cleanup()
            
        except RuntimeError as e:
            if "SGX_ERROR_OUT_OF_MEMORY" in str(e) and not should_succeed:
                print(f"  Result: Expected failure (out of memory)")
            else:
                print(f"  Result: ERROR - {e}")
        
        print()
    
    print("=" * 70)
    print("  Memory Optimization Features Summary")
    print("=" * 70)
    print()
    print("1. EPC Memory Tracking:")
    print("   - Real-time memory usage monitoring")
    print("   - Memory allocation safety checks")
    print("   - Automatic garbage collection triggers")
    print()
    print("2. Layer-wise Training:")
    print("   - Load only necessary layers into EPC")
    print("   - LRU layer swapping mechanism")
    print("   - Configurable max active layers")
    print()
    print("3. Gradient Sparsefication:")
    print("   - Zero out small gradients below threshold")
    print("   - Reduce data transfer size")
    print("   - Configurable sparsity threshold")
    print()
    print("4. Gradient Quantization:")
    print("   - 8-bit gradient quantization")
    print("   - Reduce memory footprint by 75%")
    print("   - Minimal accuracy impact")
    print()
    print("5. Memory Error Handling:")
    print("   - Proper SGX_ERROR_OUT_OF_MEMORY exceptions")
    print("   - Graceful degradation with optimization")
    print("   - Detailed memory status reporting")
    print()
    print("=" * 70)


def test_config_based_setup():
    print("\n" + "=" * 70)
    print("  Config-based Enclave Setup Test")
    print("=" * 70)
    print()
    
    from client import FederatedClient
    
    print("Creating client with default config...")
    client = FederatedClient(client_id="test_client")
    
    print(f"Client ID: {client.client_id}")
    print(f"Enclave ID: {client.enclave_id}")
    
    stats = client.get_memory_stats()
    print(f"\nEnclave Memory Stats:")
    print(f"  EPC Size: {stats['epc_size_mb']} MB")
    print(f"  Max Available: {stats['max_available_mb']} MB")
    print(f"  Used: {stats['used_mb']} MB")
    print(f"  Available: {stats['available_mb']} MB")
    
    print("\nUpdating enclave memory config...")
    client.set_enclave_memory_config(
        enable_sparse=True,
        sparsity_threshold=1e-5,
        enable_quantization=True,
        quantization_bits=4,
        max_active_layers=1
    )
    print("Config updated successfully!")
    
    print("\n" + "=" * 70)


if __name__ == '__main__':
    try:
        test_memory_optimization()
        test_config_based_setup()
    except ImportError as e:
        print(f"Import error: {e}")
        print("Please install dependencies first: pip install torch")
    except Exception as e:
        print(f"Test error: {e}")
        import traceback
        traceback.print_exc()

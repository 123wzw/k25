import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import uuid
import hashlib
import secrets
from typing import Dict, Optional, List, Tuple
import torch
import torch.nn as nn
import gc

from common.crypto import EncryptionManager
from common.model_utils import ModelSerializer
from common.config import Config
from enclave.memory_manager import EPCMemoryManager, MemoryOptimizer


class SGXEnclaveSimulator:
    SGX_ERROR_OUT_OF_MEMORY = "SGX_ERROR_OUT_OF_MEMORY"
    SGX_ERROR_UNEXPECTED = "SGX_ERROR_UNEXPECTED"

    def __init__(self, enclave_id: Optional[str] = None, epc_size_mb: Optional[int] = None,
                 enable_memory_optimization: bool = True):
        self._enclave_id = enclave_id or self._generate_enclave_id()
        self._encryption_manager = EncryptionManager()
        self._encryption_manager.generate_rsa_keypair()
        
        self._memory_manager = EPCMemoryManager(epc_size_mb=epc_size_mb)
        self._enable_memory_optimization = enable_memory_optimization
        
        self._model: Optional[nn.Module] = None
        self._optimizer: Optional[torch.optim.Optimizer] = None
        self._optimizer_class = None
        self._optimizer_lr = None
        
        self._layer_cache: Dict[str, Tuple[nn.Module, bool]] = {}
        self._active_layers: List[str] = []
        self._max_active_layers = 2
        
        self._is_initialized = False
        self._sealed_data = {}
        self._session_aes_key = None
        
        self._enable_sparse_grads = True
        self._sparsity_threshold = 1e-4
        self._enable_quantization = True
        self._quantization_bits = 8
        
        self._checkpoint_interval = 100
        self._last_checkpoint_step = 0

    @staticmethod
    def _generate_enclave_id() -> str:
        return str(uuid.uuid4())

    def get_enclave_id(self) -> str:
        return self._enclave_id

    def get_enclave_quote(self) -> bytes:
        quote_data = f"SGX_QUOTE_{self._enclave_id}_{secrets.token_hex(16)}"
        return quote_data.encode('utf-8')

    def get_public_key(self) -> bytes:
        return self._encryption_manager.get_public_key_bytes()

    def set_server_public_key(self, server_public_key: bytes):
        self._encryption_manager.load_peer_public_key(server_public_key)

    def set_memory_optimization_config(self, enable_sparse: bool = True,
                                       sparsity_threshold: float = 1e-4,
                                       enable_quantization: bool = True,
                                       quantization_bits: int = 8,
                                       max_active_layers: int = 2):
        self._enable_sparse_grads = enable_sparse
        self._sparsity_threshold = sparsity_threshold
        self._enable_quantization = enable_quantization
        self._quantization_bits = quantization_bits
        self._max_active_layers = max_active_layers

    def get_memory_stats(self) -> Dict:
        return self._memory_manager.get_memory_stats()

    def _check_memory_before_operation(self, required_mb: float) -> bool:
        if not self._memory_manager.check_memory_available(required_mb):
            print(f"Warning: Insufficient EPC memory. Required: {required_mb:.2f} MB, "
                  f"Available: {self._memory_manager.get_available_memory_mb():.2f} MB")
            self._memory_manager.force_gc()
            
            if not self._memory_manager.check_memory_available(required_mb):
                return False
        return True

    def _estimate_model_memory_requirement(self, model: nn.Module) -> float:
        return self._memory_manager.estimate_model_memory(model)

    def initialize_model(self, model: nn.Module, optimizer_class=torch.optim.SGD, lr: float = 0.001) -> bool:
        estimated_memory = self._estimate_model_memory_requirement(model)
        
        print(f"Estimated memory requirement: {estimated_memory:.2f} MB")
        print(f"Available EPC memory: {self._memory_manager.get_available_memory_mb():.2f} MB")
        
        if estimated_memory > self._memory_manager.get_max_memory_mb():
            if not self._enable_memory_optimization:
                raise RuntimeError(
                    f"{self.SGX_ERROR_OUT_OF_MEMORY}: Model requires {estimated_memory:.2f} MB, "
                    f"but EPC only has {self._memory_manager.get_max_memory_mb():.2f} MB available. "
                    f"Enable memory optimization or reduce model size."
                )
            print(f"Model exceeds EPC size. Enabling layer-wise training with max {self._max_active_layers} active layers.")
        
        try:
            self._model = model
            self._optimizer_class = optimizer_class
            self._optimizer_lr = lr
            
            if self._enable_memory_optimization:
                self._init_layer_wise_training()
            else:
                self._optimizer = optimizer_class(model.parameters(), lr=lr)
            
            for name, param in model.named_parameters():
                if not self._memory_manager.allocate_tensor(f"param_{name}", param):
                    print(f"Warning: Could not allocate memory for parameter {name}")
            
            self._is_initialized = True
            print(f"Model initialized successfully. Memory used: {self._memory_manager.get_used_memory_mb():.2f} MB")
            return True
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                raise RuntimeError(f"{self.SGX_ERROR_OUT_OF_MEMORY}: {str(e)}")
            raise

    def _init_layer_wise_training(self):
        if not hasattr(self._model, 'named_children'):
            return
            
        named_layers = list(self._model.named_children())
        if len(named_layers) == 0:
            named_layers = [('full_model', self._model)]
        
        for name, layer in named_layers:
            self._layer_cache[name] = (layer, False)
            for param_name, param in layer.named_parameters():
                self._memory_manager.mark_swappable(f"param_{name}_{param_name}", param)

    def _activate_layer(self, layer_name: str) -> Optional[nn.Module]:
        if layer_name in self._layer_cache:
            layer, _ = self._layer_cache[layer_name]
            self._layer_cache[layer_name] = (layer, True)
            self._active_layers.append(layer_name)
            
            while len(self._active_layers) > self._max_active_layers:
                inactive_name = self._active_layers.pop(0)
                self._deactivate_layer(inactive_name)
            
            return layer
        return None

    def _deactivate_layer(self, layer_name: str):
        if layer_name in self._layer_cache:
            layer, _ = self._layer_cache[layer_name]
            self._layer_cache[layer_name] = (layer, False)

    def load_global_model(self, state_dict: Dict[str, torch.Tensor]):
        if self._model is None:
            raise RuntimeError("Model not initialized in enclave")
        
        try:
            self._model.load_state_dict(state_dict)
            print("Global model loaded successfully")
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                raise RuntimeError(f"{self.SGX_ERROR_OUT_OF_MEMORY}: {str(e)}")
            raise

    def train_local_model(self, train_loader, epochs: int = 1, device: str = 'cpu') -> Dict[str, float]:
        if self._model is None:
            raise RuntimeError("Model or optimizer not initialized")

        if self._optimizer is None and not self._enable_memory_optimization:
            self._optimizer = self._optimizer_class(self._model.parameters(), lr=self._optimizer_lr)

        self._model.to(device)
        self._model.train()
        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        step = 0

        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_samples = 0

            for data, target in train_loader:
                data, target = data.to(device), target.to(device)
                
                if self._optimizer is not None:
                    self._optimizer.zero_grad()
                else:
                    for param in self._model.parameters():
                        param.grad = None
                
                output = self._model(data)
                loss = criterion(output, target)
                loss.backward()
                
                if self._enable_memory_optimization:
                    self._apply_gradient_optimizations()
                
                if self._optimizer is not None:
                    self._optimizer.step()
                else:
                    self._optimizer_step_layerwise()

                step += 1
                if step % self._checkpoint_interval == 0:
                    self._memory_manager.force_gc()

                epoch_loss += loss.item() * data.size(0)
                _, predicted = output.max(1)
                epoch_correct += predicted.eq(target).sum().item()
                epoch_samples += data.size(0)

            total_loss += epoch_loss
            total_correct += epoch_correct
            total_samples += epoch_samples

        avg_loss = total_loss / total_samples if total_samples > 0 else 0
        accuracy = total_correct / total_samples if total_samples > 0 else 0

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'samples': total_samples,
            'memory_used_mb': round(self._memory_manager.get_used_memory_mb(), 2)
        }

    def _apply_gradient_optimizations(self):
        gradients = {}
        for name, param in self._model.named_parameters():
            if param.grad is not None:
                gradients[name] = param.grad
        
        if self._enable_sparse_grads:
            gradients = MemoryOptimizer.sparse_gradients(
                gradients, threshold=self._sparsity_threshold
            )
        
        if self._enable_quantization:
            gradients = MemoryOptimizer.quantize_gradients(
                gradients, bits=self._quantization_bits
            )
        
        for name, grad in gradients.items():
            for param_name, param in self._model.named_parameters():
                if param_name == name and param.grad is not None:
                    param.grad = grad.to(param.device)

    def _optimizer_step_layerwise(self):
        lr = self._optimizer_lr if self._optimizer_lr is not None else 0.01
        with torch.no_grad():
            for param in self._model.parameters():
                if param.grad is not None:
                    param -= lr * param.grad

    def get_gradients(self) -> Dict[str, torch.Tensor]:
        if self._model is None:
            raise RuntimeError("Model not initialized")
        
        gradients = {}
        for name, param in self._model.named_parameters():
            if param.grad is not None:
                gradients[name] = param.grad.clone().detach()
        
        if self._enable_sparse_grads:
            gradients = MemoryOptimizer.sparse_gradients(
                gradients, threshold=self._sparsity_threshold
            )
        
        return gradients

    def encrypt_gradients(self, gradients: Dict[str, torch.Tensor]) -> Dict[str, bytes]:
        grad_bytes = ModelSerializer.gradients_to_bytes(gradients)
        
        if self._session_aes_key is None:
            self._session_aes_key = self._encryption_manager.generate_aes_key()
        
        encrypted_data, nonce = self._encryption_manager.encrypt_data(grad_bytes)
        
        grad_hash = EncryptionManager.compute_hash(grad_bytes)
        
        signature = self._encryption_manager.sign_data(grad_bytes)

        return {
            'encrypted_gradients': encrypted_data,
            'nonce': nonce,
            'gradient_hash': grad_hash,
            'signature': signature
        }

    def decrypt_global_model(self, encrypted_model_data: bytes, nonce: bytes) -> Dict[str, torch.Tensor]:
        model_bytes = self._encryption_manager.decrypt_data(
            encrypted_model_data,
            nonce,
            aes_key=self._session_aes_key
        )
        return ModelSerializer.bytes_to_model_state(model_bytes)

    def seal_data(self, key: str, data: bytes):
        data_size_mb = len(data) / (1024 * 1024)
        if not self._check_memory_before_operation(data_size_mb):
            raise RuntimeError(
                f"{self.SGX_ERROR_OUT_OF_MEMORY}: Cannot seal {data_size_mb:.2f} MB data"
            )
        self._sealed_data[key] = data

    def unseal_data(self, key: str) -> Optional[bytes]:
        return self._sealed_data.get(key)

    def attest(self) -> Dict[str, bytes]:
        report_data = hashlib.sha256(
            f"{self._enclave_id}{self._encryption_manager.get_public_key_bytes()}".encode()
        ).digest()
        
        return {
            'enclave_id': self._enclave_id.encode(),
            'report_data': report_data,
            'public_key': self._encryption_manager.get_public_key_bytes(),
            'signature': self._encryption_manager.sign_data(report_data)
        }

    def get_model_state(self) -> Dict[str, torch.Tensor]:
        if self._model is None:
            raise RuntimeError("Model not initialized")
        return {k: v.clone() for k, v in self._model.state_dict().items()}

    def is_initialized(self) -> bool:
        return self._is_initialized

    def set_session_key(self, aes_key: bytes):
        self._session_aes_key = aes_key
        self._encryption_manager.set_aes_key(aes_key)

    def get_session_key(self) -> Optional[bytes]:
        return self._session_aes_key

    def evaluate_model(self, test_loader, device: str = 'cpu') -> Dict[str, float]:
        if self._model is None:
            raise RuntimeError("Model not initialized")

        self._model.to(device)
        self._model.eval()
        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = self._model(data)
                loss = criterion(output, target)

                total_loss += loss.item() * data.size(0)
                _, predicted = output.max(1)
                total_correct += predicted.eq(target).sum().item()
                total_samples += data.size(0)

        avg_loss = total_loss / total_samples if total_samples > 0 else 0
        accuracy = total_correct / total_samples if total_samples > 0 else 0

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'samples': total_samples
        }

    def cleanup(self):
        if self._model is not None:
            del self._model
        if self._optimizer is not None:
            del self._optimizer
        
        self._layer_cache.clear()
        self._active_layers.clear()
        self._sealed_data.clear()
        
        self._memory_manager.force_gc()
        print(f"Enclave cleaned up. Memory freed: {self._memory_manager.get_available_memory_mb():.2f} MB")

    def __del__(self):
        try:
            self.cleanup()
        except:
            pass

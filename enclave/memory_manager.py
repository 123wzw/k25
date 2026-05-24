import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import gc
from typing import Dict, Optional, List, Tuple
from collections import OrderedDict


class EPCMemoryManager:
    DEFAULT_EPC_SIZE_MB = 128
    PYTHON_OVERHEAD_MB = 64
    SAFETY_MARGIN_MB = 16

    def __init__(self, epc_size_mb: Optional[int] = None):
        self._epc_size_mb = epc_size_mb or self.DEFAULT_EPC_SIZE_MB
        self._max_available_mb = self._epc_size_mb - self.PYTHON_OVERHEAD_MB - self.SAFETY_MARGIN_MB
        self._current_usage_mb = 0
        self._tensor_registry: Dict[int, Tuple[str, int]] = {}
        self._swappable_tensors: OrderedDict = OrderedDict()
        self._swap_storage: Dict[str, torch.Tensor] = {}
        self._enable_swap = True

    def get_available_memory_mb(self) -> float:
        return self._max_available_mb - self._current_usage_mb

    def get_used_memory_mb(self) -> float:
        return self._current_usage_mb

    def get_max_memory_mb(self) -> float:
        return self._max_available_mb

    def _tensor_size_mb(self, tensor: torch.Tensor) -> float:
        return tensor.element_size() * tensor.numel() / (1024 * 1024)

    def allocate_tensor(self, name: str, tensor: torch.Tensor) -> bool:
        size_mb = self._tensor_size_mb(tensor)
        
        if self._current_usage_mb + size_mb > self._max_available_mb:
            if self._enable_swap and len(self._swappable_tensors) > 0:
                self._swap_out_lru()
                return self.allocate_tensor(name, tensor)
            return False

        tensor_id = id(tensor)
        self._tensor_registry[tensor_id] = (name, size_mb)
        self._current_usage_mb += size_mb
        return True

    def free_tensor(self, tensor: torch.Tensor):
        tensor_id = id(tensor)
        if tensor_id in self._tensor_registry:
            name, size_mb = self._tensor_registry[tensor_id]
            self._current_usage_mb -= size_mb
            del self._tensor_registry[tensor_id]
            if name in self._swappable_tensors:
                del self._swappable_tensors[name]

    def mark_swappable(self, name: str, tensor: torch.Tensor):
        self._swappable_tensors[name] = tensor
        self._swappable_tensors.move_to_end(name)

    def _swap_out_lru(self):
        if not self._swappable_tensors:
            return

        name, tensor = next(iter(self._swappable_tensors.items()))
        size_mb = self._tensor_size_mb(tensor)
        
        self._swap_storage[name] = tensor.cpu().clone()
        tensor.zero_()
        
        self._current_usage_mb -= size_mb
        del self._swappable_tensors[name]
        
        gc.collect()

    def swap_in(self, name: str, device: str = 'cpu') -> Optional[torch.Tensor]:
        if name not in self._swap_storage:
            return None
        
        tensor = self._swap_storage[name].to(device)
        del self._swap_storage[name]
        
        size_mb = self._tensor_size_mb(tensor)
        while self._current_usage_mb + size_mb > self._max_available_mb:
            if not self._swappable_tensors:
                break
            self._swap_out_lru()
        
        self.allocate_tensor(name, tensor)
        self.mark_swappable(name, tensor)
        return tensor

    def check_memory_available(self, required_mb: float) -> bool:
        return self.get_available_memory_mb() >= required_mb

    def estimate_model_memory(self, model: torch.nn.Module) -> float:
        total_mb = 0.0
        for param in model.parameters():
            total_mb += self._tensor_size_mb(param)
            if param.grad is not None:
                total_mb += self._tensor_size_mb(param.grad)
        return total_mb

    def estimate_optimizer_memory(self, optimizer: torch.optim.Optimizer) -> float:
        total_mb = 0.0
        for state in optimizer.state.values():
            for v in state.values():
                if torch.is_tensor(v):
                    total_mb += self._tensor_size_mb(v)
        return total_mb

    def force_gc(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_memory_stats(self) -> Dict:
        return {
            'epc_size_mb': self._epc_size_mb,
            'used_mb': round(self._current_usage_mb, 2),
            'available_mb': round(self.get_available_memory_mb(), 2),
            'max_available_mb': round(self._max_available_mb, 2),
            'swapped_count': len(self._swap_storage),
            'registered_tensors': len(self._tensor_registry)
        }


class MemoryOptimizer:
    @staticmethod
    def sparse_gradients(gradients: Dict[str, torch.Tensor], threshold: float = 1e-4) -> Dict[str, torch.Tensor]:
        sparse_grads = {}
        for name, grad in gradients.items():
            mask = grad.abs() > threshold
            sparse_grad = grad * mask.float()
            sparse_grads[name] = sparse_grad
        return sparse_grads

    @staticmethod
    def quantize_gradients(gradients: Dict[str, torch.Tensor], bits: int = 8) -> Dict[str, torch.Tensor]:
        quantized = {}
        for name, grad in gradients.items():
            max_val = grad.abs().max()
            if max_val == 0:
                quantized[name] = grad
                continue
            
            scale = (2 ** (bits - 1) - 1) / max_val
            q_grad = torch.round(grad * scale) / scale
            quantized[name] = q_grad
        return quantized

    @staticmethod
    def prune_small_weights(model: torch.nn.Module, threshold: float = 1e-3) -> torch.nn.Module:
        with torch.no_grad():
            for param in model.parameters():
                mask = param.abs() > threshold
                param.data *= mask.float()
        return model

    @staticmethod
    def get_gradient_statistics(gradients: Dict[str, torch.Tensor]) -> Dict:
        stats = {}
        total_params = 0
        sparse_params = 0
        
        for name, grad in gradients.items():
            total_params += grad.numel()
            sparse_params += (grad.abs() < 1e-6).sum().item()
            
            stats[name] = {
                'mean': grad.mean().item(),
                'std': grad.std().item(),
                'max': grad.abs().max().item(),
                'sparsity': ((grad.abs() < 1e-6).sum().item() / grad.numel())
            }
        
        stats['overall'] = {
            'total_parameters': total_params,
            'sparsity_ratio': sparse_params / total_params if total_params > 0 else 0
        }
        
        return stats

import torch
import pickle
import io
import numpy as np
from typing import Dict, List, Tuple


class ModelSerializer:
    @staticmethod
    def gradients_to_bytes(gradients: Dict[str, torch.Tensor]) -> bytes:
        grads_numpy = {
            name: grad.detach().cpu().numpy()
            for name, grad in gradients.items()
            if grad is not None
        }
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **grads_numpy)
        return buffer.getvalue()

    @staticmethod
    def bytes_to_gradients(grad_bytes: bytes) -> Dict[str, torch.Tensor]:
        buffer = io.BytesIO(grad_bytes)
        loaded = np.load(buffer, allow_pickle=True)
        gradients = {}
        for name in loaded.files:
            gradients[name] = torch.from_numpy(loaded[name])
        return gradients

    @staticmethod
    def model_state_to_bytes(state_dict: Dict[str, torch.Tensor]) -> bytes:
        state_numpy = {
            name: param.detach().cpu().numpy()
            for name, param in state_dict.items()
        }
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **state_numpy)
        return buffer.getvalue()

    @staticmethod
    def bytes_to_model_state(state_bytes: bytes) -> Dict[str, torch.Tensor]:
        buffer = io.BytesIO(state_bytes)
        loaded = np.load(buffer, allow_pickle=True)
        state_dict = {}
        for name in loaded.files:
            state_dict[name] = torch.from_numpy(loaded[name])
        return state_dict

    @staticmethod
    def serialize_gradients_list(gradients_list: List[Tuple[str, np.ndarray]]) -> bytes:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **{name: grad for name, grad in gradients_list})
        return buffer.getvalue()

    @staticmethod
    def flatten_gradients(gradients: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, List[Tuple[str, torch.Size]]]:
        flat = []
        shapes = []
        for name, grad in sorted(gradients.items()):
            if grad is not None:
                flat.append(grad.view(-1))
                shapes.append((name, grad.shape))
        return torch.cat(flat), shapes

    @staticmethod
    def unflatten_gradients(flat_grad: torch.Tensor, shapes: List[Tuple[str, torch.Size]]) -> Dict[str, torch.Tensor]:
        gradients = {}
        idx = 0
        for name, shape in shapes:
            numel = shape.numel()
            gradients[name] = flat_grad[idx:idx + numel].view(shape)
            idx += numel
        return gradients

    @staticmethod
    def add_noise_for_dp(gradients: Dict[str, torch.Tensor], noise_multiplier: float, l2_norm_clip: float) -> Dict[str, torch.Tensor]:
        noisy_grads = {}
        for name, grad in gradients.items():
            if grad is not None:
                norm = grad.norm(2)
                if norm > l2_norm_clip:
                    grad = grad * (l2_norm_clip / norm)
                noise = torch.normal(0, noise_multiplier * l2_norm_clip, size=grad.shape, device=grad.device)
                noisy_grads[name] = grad + noise
        return noisy_grads

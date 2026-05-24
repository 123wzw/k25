import torch
import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict


class FederatedAggregator:
    def __init__(self):
        self.current_round = 0
        self.client_gradients: Dict[str, Tuple[Dict[str, torch.Tensor], int]] = {}
        self.global_model_state: Dict[str, torch.Tensor] = {}

    def set_initial_model(self, state_dict: Dict[str, torch.Tensor]):
        self.global_model_state = {k: v.clone() for k, v in state_dict.items()}

    def get_global_model(self) -> Dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.global_model_state.items()}

    def submit_client_gradients(self, client_id: str, gradients: Dict[str, torch.Tensor], sample_count: int):
        self.client_gradients[client_id] = (gradients, sample_count)

    def get_ready_client_count(self) -> int:
        return len(self.client_gradients)

    def aggregate_gradients_fedavg(self) -> bool:
        if len(self.client_gradients) == 0:
            return False

        total_samples = sum(sample_count for _, sample_count in self.client_gradients.values())
        
        averaged_gradients = defaultdict(lambda: None)
        
        for client_id, (gradients, sample_count) in self.client_gradients.items():
            weight = sample_count / total_samples
            
            for name, grad in gradients.items():
                if grad is not None:
                    weighted_grad = grad * weight
                    if averaged_gradients[name] is None:
                        averaged_gradients[name] = weighted_grad
                    else:
                        averaged_gradients[name] += weighted_grad

        for name, avg_grad in averaged_gradients.items():
            if name in self.global_model_state and avg_grad is not None:
                self.global_model_state[name] -= avg_grad

        self.client_gradients.clear()
        self.current_round += 1
        
        return True

    def aggregate_gradients_simple_avg(self) -> bool:
        if len(self.client_gradients) == 0:
            return False

        num_clients = len(self.client_gradients)
        averaged_gradients = defaultdict(lambda: None)
        
        for _, (gradients, _) in self.client_gradients.items():
            for name, grad in gradients.items():
                if grad is not None:
                    if averaged_gradients[name] is None:
                        averaged_gradients[name] = grad.clone()
                    else:
                        averaged_gradients[name] += grad

        for name in averaged_gradients:
            if averaged_gradients[name] is not None:
                averaged_gradients[name] /= num_clients

        for name, avg_grad in averaged_gradients.items():
            if name in self.global_model_state and avg_grad is not None:
                self.global_model_state[name] -= avg_grad

        self.client_gradients.clear()
        self.current_round += 1
        
        return True

    def get_current_round(self) -> int:
        return self.current_round

    def reset(self):
        self.current_round = 0
        self.client_gradients.clear()

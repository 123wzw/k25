import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import uuid
import hashlib

from common.crypto import EncryptionManager
from common.model_utils import ModelSerializer
from enclave.memory_manager import EPCMemoryManager, MemoryOptimizer


class SecureAggregationEnclave:
    def __init__(self, epc_size_mb: Optional[int] = 256,
                 enable_memory_optimization: bool = True):
        self._enclave_id = str(uuid.uuid4())
        self._encryption_manager = EncryptionManager()
        self._encryption_manager.generate_rsa_keypair()
        
        self._memory_manager = EPCMemoryManager(epc_size_mb=epc_size_mb)
        self._enable_memory_optimization = enable_memory_optimization
        
        self._client_encrypted_gradients: Dict[str, Tuple[bytes, bytes, int]] = {}
        self._aggregated_gradients: Optional[Dict[str, torch.Tensor]] = None
        self._global_model_state: Dict[str, torch.Tensor] = {}
        
        self._client_session_keys: Dict[str, bytes] = {}
        self._client_public_keys: Dict[str, bytes] = {}
        
        self._num_clients_expected = 0
        self._is_aggregation_complete = False
        self._current_round = 0
        
        self._enable_secure_aggregation = True
        self._noise_scale = 0.001
        self._privacy_budget = 1.0

    def get_enclave_id(self) -> str:
        return self._enclave_id

    def get_enclave_quote(self) -> bytes:
        quote_data = f"SECURE_AGG_QUOTE_{self._enclave_id}_{uuid.uuid4().hex}"
        return quote_data.encode('utf-8')

    def get_public_key(self) -> bytes:
        return self._encryption_manager.get_public_key_bytes()

    def register_client_public_key(self, client_id: str, public_key: bytes):
        self._client_public_keys[client_id] = public_key

    def set_expected_clients(self, num_clients: int):
        self._num_clients_expected = num_clients

    def set_global_model(self, state_dict: Dict[str, torch.Tensor]):
        self._global_model_state = {k: v.clone() for k, v in state_dict.items()}

    def submit_encrypted_gradients(self, client_id: str, session_id: str,
                                    encrypted_gradients: bytes,
                                    encrypted_aes_key: bytes,
                                    nonce: bytes,
                                    sample_count: int) -> bool:
        try:
            aes_key = self._encryption_manager.decrypt_aes_key_with_rsa(encrypted_aes_key)
            self._client_session_keys[client_id] = aes_key
            
            self._client_encrypted_gradients[client_id] = (
                encrypted_gradients, nonce, sample_count
            )
            
            return True
        except Exception as e:
            print(f"Error storing encrypted gradients for {client_id}: {e}")
            return False

    def _decrypt_client_gradients(self, client_id: str) -> Optional[Dict[str, torch.Tensor]]:
        if client_id not in self._client_encrypted_gradients:
            return None
        
        encrypted_data, nonce, sample_count = self._client_encrypted_gradients[client_id]
        aes_key = self._client_session_keys.get(client_id)
        
        if aes_key is None:
            return None
        
        try:
            grad_bytes = self._encryption_manager.decrypt_data(
                encrypted_data, nonce, aes_key=aes_key
            )
            gradients = ModelSerializer.bytes_to_gradients(grad_bytes)
            return gradients
        except Exception as e:
            print(f"Error decrypting gradients for {client_id}: {e}")
            return None

    def can_aggregate(self) -> bool:
        return len(self._client_encrypted_gradients) >= self._num_clients_expected

    def get_ready_client_count(self) -> int:
        return len(self._client_encrypted_gradients)

    def aggregate_gradients_secure(self) -> Tuple[bool, Optional[Dict[str, torch.Tensor]]]:
        if not self.can_aggregate():
            return False, None

        try:
            client_ids = list(self._client_encrypted_gradients.keys())
            
            all_gradients = []
            all_sample_counts = []
            
            for client_id in client_ids:
                gradients = self._decrypt_client_gradients(client_id)
                if gradients is None:
                    continue
                
                _, _, sample_count = self._client_encrypted_gradients[client_id]
                all_gradients.append(gradients)
                all_sample_counts.append(sample_count)

            if len(all_gradients) == 0:
                return False, None

            aggregated = self._fedavg_aggregate(all_gradients, all_sample_counts)
            
            if self._enable_secure_aggregation:
                aggregated = self._add_dp_noise(aggregated)
            
            self._aggregated_gradients = aggregated
            self._is_aggregation_complete = True
            self._current_round += 1
            
            for client_id in client_ids:
                if client_id in self._client_session_keys:
                    del self._client_session_keys[client_id]
            
            self._client_encrypted_gradients.clear()
            
            return True, aggregated

        except Exception as e:
            print(f"Error during secure aggregation: {e}")
            return False, None

    def _fedavg_aggregate(self, gradients_list: List[Dict[str, torch.Tensor]],
                          sample_counts: List[int]) -> Dict[str, torch.Tensor]:
        total_samples = sum(sample_counts)
        
        averaged_gradients = defaultdict(lambda: None)
        
        for gradients, sample_count in zip(gradients_list, sample_counts):
            weight = sample_count / total_samples
            
            for name, grad in gradients.items():
                if grad is not None:
                    weighted_grad = grad * weight
                    if averaged_gradients[name] is None:
                        averaged_gradients[name] = weighted_grad
                    else:
                        averaged_gradients[name] += weighted_grad
        
        return dict(averaged_gradients)

    def _add_dp_noise(self, gradients: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        noisy_grads = {}
        for name, grad in gradients.items():
            if grad is not None:
                noise = torch.normal(0, self._noise_scale, size=grad.shape, device=grad.device)
                noisy_grads[name] = grad + noise
        return noisy_grads

    def apply_gradients_to_global_model(self) -> Optional[Dict[str, torch.Tensor]]:
        if self._aggregated_gradients is None or not self._is_aggregation_complete:
            return None
        
        for name, grad in self._aggregated_gradients.items():
            if name in self._global_model_state and grad is not None:
                self._global_model_state[name] -= grad
        
        return {k: v.clone() for k, v in self._global_model_state.items()}

    def get_aggregated_gradients(self) -> Optional[Dict[str, torch.Tensor]]:
        if not self._is_aggregation_complete:
            return None
        return {k: v.clone() for k, v in self._aggregated_gradients.items()}

    def get_global_model(self) -> Dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self._global_model_state.items()}

    def get_current_round(self) -> int:
        return self._current_round

    def get_aggregation_proof(self) -> Dict[str, bytes]:
        if not self._is_aggregation_complete:
            return {}
        
        proof_data = hashlib.sha256(
            f"aggregation_{self._current_round}_{len(self._client_encrypted_gradients)}".encode()
        ).digest()
        
        signature = self._encryption_manager.sign_data(proof_data)
        
        return {
            'proof_hash': proof_data,
            'enclave_id': self._enclave_id.encode(),
            'signature': signature,
            'round': str(self._current_round).encode()
        }

    def verify_aggregation(self, proof: Dict[str, bytes]) -> bool:
        try:
            return self._encryption_manager.verify_signature(
                proof['proof_hash'], proof['signature']
            )
        except Exception:
            return False

    def set_privacy_config(self, enable_secure_aggregation: bool = True,
                           noise_scale: float = 0.001,
                           privacy_budget: float = 1.0):
        self._enable_secure_aggregation = enable_secure_aggregation
        self._noise_scale = noise_scale
        self._privacy_budget = privacy_budget

    def reset(self):
        self._client_encrypted_gradients.clear()
        self._client_session_keys.clear()
        self._aggregated_gradients = None
        self._is_aggregation_complete = False

    def get_memory_stats(self) -> Dict:
        return self._memory_manager.get_memory_stats()

    def get_status(self) -> Dict:
        return {
            'enclave_id': self._enclave_id,
            'current_round': self._current_round,
            'ready_clients': len(self._client_encrypted_gradients),
            'expected_clients': self._num_clients_expected,
            'can_aggregate': self.can_aggregate(),
            'aggregation_complete': self._is_aggregation_complete,
            'secure_aggregation_enabled': self._enable_secure_aggregation
        }

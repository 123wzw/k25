import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import grpc
import uuid
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Optional, Tuple

from generated import federated_pb2
from generated import federated_pb2_grpc
from enclave.sgx_enclave import SGXEnclaveSimulator
from common.model_utils import ModelSerializer
from common.config import Config
from common.crypto import EncryptionManager


class FederatedClient:
    def __init__(self, client_id: Optional[str] = None, server_address: Optional[str] = None,
                 enclave_config: Optional[Dict] = None, use_secure_aggregation: bool = True):
        self._client_id = client_id or f"client_{uuid.uuid4().hex[:8]}"
        self._server_address = server_address or Config.get_server_address()
        self._channel = None
        self._stub = None
        self._session_id = None
        
        memory_config = enclave_config or Config.get_enclave_memory_config()
        self._enclave = SGXEnclaveSimulator(
            epc_size_mb=memory_config.get('epc_size_mb'),
            enable_memory_optimization=memory_config.get('enable_memory_optimization', True)
        )
        self._enclave.set_memory_optimization_config(
            enable_sparse=memory_config.get('enable_sparse_grads', True),
            sparsity_threshold=memory_config.get('sparsity_threshold', 1e-4),
            enable_quantization=memory_config.get('enable_quantization', True),
            quantization_bits=memory_config.get('quantization_bits', 8),
            max_active_layers=memory_config.get('max_active_layers', 2)
        )
        
        self._use_secure_aggregation = use_secure_aggregation
        self._aggregator_public_key: Optional[bytes] = None
        self._aggregator_enclave_id: Optional[str] = None
        self._aggregator_encryption_manager = EncryptionManager()
        
        self._is_registered = False
        self._current_round = 0
        self._device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._train_loader = None
        self._test_loader = None

    @property
    def client_id(self) -> str:
        return self._client_id

    @property
    def session_id(self) -> Optional[str]:
        return self._session_id

    @property
    def enclave_id(self) -> str:
        return self._enclave.get_enclave_id()

    @property
    def aggregator_enclave_id(self) -> Optional[str]:
        return self._aggregator_enclave_id

    @property
    def use_secure_aggregation(self) -> bool:
        return self._use_secure_aggregation

    def connect(self):
        self._channel = grpc.insecure_channel(self._server_address)
        self._stub = federated_pb2_grpc.FederatedLearningStub(self._channel)

    def disconnect(self):
        if self._channel:
            self._channel.close()
            self._channel = None
            self._stub = None

    def register(self) -> bool:
        if self._stub is None:
            self.connect()

        try:
            request = federated_pb2.ClientRegistration(
                client_id=self._client_id,
                enclave_id=self._enclave.get_enclave_id(),
                enclave_quote=self._enclave.get_enclave_quote()
            )

            response = self._stub.RegisterClient(request)

            if response.success:
                self._session_id = response.session_id
                self._enclave.set_server_public_key(response.server_public_key)
                self._is_registered = True
                print(f"Client {self._client_id} registered successfully. Session: {self._session_id}")
                
                if self._use_secure_aggregation:
                    self._request_aggregator_public_key()
                
                return True
            else:
                print(f"Registration failed: {response.message}")
                return False

        except Exception as e:
            print(f"Error during registration: {e}")
            return False

    def _request_aggregator_public_key(self) -> bool:
        if self._stub is None or not self._session_id:
            return False

        try:
            request = federated_pb2.AggregatorInfoRequest(
                client_id=self._client_id,
                session_id=self._session_id
            )

            response = self._stub.GetAggregatorPublicKey(request)

            if response.success:
                self._aggregator_public_key = response.aggregator_public_key
                self._aggregator_enclave_id = response.aggregator_enclave_id
                self._aggregator_encryption_manager.load_peer_public_key(
                    self._aggregator_public_key
                )
                print(f"  Secure Aggregation Enclave ID: {self._aggregator_enclave_id}")
                print("  - Gradients will be end-to-end encrypted for the aggregator enclave")
                print("  - Server cannot decrypt individual client gradients!")
                return True
            else:
                print("  Warning: Secure Aggregation not available on server")
                self._use_secure_aggregation = False
                return False

        except Exception as e:
            print(f"  Error requesting aggregator public key: {e}")
            self._use_secure_aggregation = False
            return False

    def initialize_model(self, model: nn.Module, optimizer_class=torch.optim.SGD, lr: float = None):
        learning_rate = lr if lr is not None else Config.LEARNING_RATE
        self._enclave.initialize_model(model, optimizer_class, learning_rate)

    def set_data_loaders(self, train_loader, test_loader=None):
        self._train_loader = train_loader
        self._test_loader = test_loader

    def get_global_model(self) -> Optional[Dict[str, torch.Tensor]]:
        if not self._is_registered or self._stub is None:
            print("Client not registered")
            return None

        try:
            request = federated_pb2.ModelRequest(
                client_id=self._client_id,
                session_id=self._session_id
            )

            response = self._stub.GetGlobalModel(request)

            if not response.success:
                print("Failed to get global model")
                return None

            state_dict = {}
            for layer in response.layers:
                weight_shape = self._get_layer_weight_shape(layer.name)
                bias_shape = self._get_layer_bias_shape(layer.name)
                
                weights = np.frombuffer(layer.weights, dtype=np.float32).reshape(weight_shape)
                state_dict[f"{layer.name}.weight"] = torch.from_numpy(weights)
                
                if layer.biases:
                    biases = np.frombuffer(layer.biases, dtype=np.float32).reshape(bias_shape)
                    state_dict[f"{layer.name}.bias"] = torch.from_numpy(biases)

            self._current_round = response.round
            return state_dict

        except Exception as e:
            print(f"Error getting global model: {e}")
            return None

    def _get_layer_weight_shape(self, layer_name: str) -> Tuple[int, ...]:
        if layer_name == 'fc1':
            return (Config.MODEL_HIDDEN_SIZE, Config.MODEL_INPUT_SIZE)
        elif layer_name == 'fc2':
            return (Config.MODEL_OUTPUT_SIZE, Config.MODEL_HIDDEN_SIZE)
        return ()

    def _get_layer_bias_shape(self, layer_name: str) -> Tuple[int, ...]:
        if layer_name == 'fc1':
            return (Config.MODEL_HIDDEN_SIZE,)
        elif layer_name == 'fc2':
            return (Config.MODEL_OUTPUT_SIZE,)
        return ()

    def train_local(self, epochs: int = None) -> Optional[Dict[str, float]]:
        if self._train_loader is None:
            print("Training data loader not set")
            return None

        if not self._enclave.is_initialized():
            print("Model not initialized in enclave")
            return None

        num_epochs = epochs if epochs is not None else Config.LOCAL_EPOCHS
        
        print(f"Client {self._client_id} starting local training for {num_epochs} epochs...")
        metrics = self._enclave.train_local_model(
            self._train_loader,
            epochs=num_epochs,
            device=self._device
        )
        
        print(f"Training complete - Loss: {metrics['loss']:.4f}, Accuracy: {metrics['accuracy']:.4f}")
        return metrics

    def _encrypt_gradients_for_aggregator(self, gradients: Dict[str, torch.Tensor]) -> Tuple[bytes, bytes, bytes]:
        grad_bytes = ModelSerializer.gradients_to_bytes(gradients)
        
        aes_key = self._aggregator_encryption_manager.generate_aes_key()
        encrypted_data, nonce = self._aggregator_encryption_manager.encrypt_data(
            grad_bytes,
            aes_key=aes_key
        )
        
        encrypted_aes_key = self._aggregator_encryption_manager.encrypt_aes_key_with_rsa(
            aes_key
        )
        
        return encrypted_data, encrypted_aes_key, nonce

    def send_gradients(self, sample_count: int) -> Tuple[bool, int, bool]:
        if not self._is_registered or self._stub is None:
            print("Client not registered")
            return False, self._current_round, False

        try:
            gradients = self._enclave.get_gradients()
            layer_names = list(gradients.keys())
            
            if self._use_secure_aggregation and self._aggregator_public_key:
                encrypted_grads, encrypted_aes_key, nonce = self._encrypt_gradients_for_aggregator(
                    gradients
                )
                grad_hash = EncryptionManager.compute_hash(
                    ModelSerializer.gradients_to_bytes(gradients)
                )
                signature = self._enclave._encryption_manager.sign_data(
                    ModelSerializer.gradients_to_bytes(gradients)
                )
            else:
                encrypted_data = self._enclave.encrypt_gradients(gradients)
                encrypted_grads = encrypted_data['encrypted_gradients']
                nonce = encrypted_data['nonce']
                grad_hash = encrypted_data['gradient_hash']
                signature = encrypted_data['signature']
                
                aes_key = self._enclave.get_session_key()
                encrypted_aes_key = self._enclave._encryption_manager.encrypt_aes_key_with_rsa(aes_key)

            request = federated_pb2.GradientPackage(
                client_id=self._client_id,
                session_id=self._session_id,
                round=self._current_round,
                encrypted_gradients=encrypted_grads,
                encrypted_aes_key=encrypted_aes_key,
                nonce=nonce,
                gradient_hash=grad_hash,
                sample_count=sample_count,
                layer_names=layer_names,
                enclave_signature=signature
            )

            response = self._stub.SendGradients(request)

            if response.success:
                print(f"Gradients sent successfully. Current round: {response.current_round}")
                self._current_round = response.current_round
                return True, response.current_round, response.continue_training
            else:
                print(f"Failed to send gradients: {response.message}")
                return False, self._current_round, False

        except Exception as e:
            print(f"Error sending gradients: {e}")
            return False, self._current_round, False

    def get_aggregation_proof(self, round_num: int) -> Optional[Dict]:
        if not self._is_registered or self._stub is None:
            return None

        try:
            request = federated_pb2.AggregationProofRequest(
                client_id=self._client_id,
                session_id=self._session_id,
                round=round_num
            )

            response = self._stub.GetAggregationProof(request)

            if response.success:
                proof = {
                    'proof_hash': response.proof_hash,
                    'aggregator_enclave_id': response.aggregator_enclave_id,
                    'signature': response.signature,
                    'round': response.round,
                    'client_count': response.client_count
                }
                
                if self._aggregator_public_key:
                    is_valid = self._aggregator_encryption_manager.verify_signature(
                        proof['proof_hash'],
                        proof['signature']
                    )
                    proof['verified'] = is_valid
                    if is_valid:
                        print(f"Aggregation proof verified: Round {proof['round']} with {proof['client_count']} clients")
                    else:
                        print("WARNING: Aggregation proof verification failed!")
                
                return proof
            else:
                return None

        except Exception as e:
            print(f"Error getting aggregation proof: {e}")
            return None

    def run_federated_training(self, max_rounds: int = None):
        if not self._is_registered:
            success = self.register()
            if not success:
                return

        num_rounds = max_rounds if max_rounds is not None else Config.MAX_ROUNDS

        for round_idx in range(num_rounds):
            print(f"\n=== Round {round_idx + 1}/{num_rounds} ===")

            global_model = self.get_global_model()
            if global_model is not None:
                self._enclave.load_global_model(global_model)
                print("Loaded global model")

            metrics = self.train_local()
            if metrics is None:
                print("Training failed")
                break

            sample_count = metrics.get('samples', 0)
            success, server_round, continue_training = self.send_gradients(sample_count)

            if not success:
                print("Failed to send gradients")
                break

            if self._use_secure_aggregation:
                self.get_aggregation_proof(server_round)

            if not continue_training:
                print("Server indicates training is complete")
                break

        print("\nFederated training completed!")

    def evaluate_local(self) -> Optional[Dict[str, float]]:
        if self._test_loader is None:
            print("Test data loader not set")
            return None

        if not self._enclave.is_initialized():
            print("Model not initialized in enclave")
            return None

        metrics = self._enclave.evaluate_model(self._test_loader, device=self._device)
        print(f"Evaluation - Loss: {metrics['loss']:.4f}, Accuracy: {metrics['accuracy']:.4f}")
        return metrics

    def get_enclave_attestation(self) -> Dict[str, bytes]:
        return self._enclave.attest()

    def get_memory_stats(self) -> Dict:
        return self._enclave.get_memory_stats()

    def set_enclave_memory_config(self, **kwargs):
        self._enclave.set_memory_optimization_config(**kwargs)

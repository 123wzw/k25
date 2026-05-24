import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import grpc
from concurrent import futures
import uuid
import threading
import torch
import torch.nn as nn
from typing import Dict

from generated import federated_pb2
from generated import federated_pb2_grpc
from common.crypto import EncryptionManager
from common.model_utils import ModelSerializer
from common.config import Config
from server.aggregator import FederatedAggregator
from server.secure_aggregator import SecureAggregationEnclave


class FederatedLearningService(federated_pb2_grpc.FederatedLearningServicer):
    def __init__(self, enable_secure_aggregation: bool = True):
        self.clients: Dict[str, Dict] = {}
        self.encryption_manager = EncryptionManager()
        self.encryption_manager.generate_rsa_keypair()
        self.aggregator = FederatedAggregator()
        self._enable_secure_aggregation = enable_secure_aggregation
        
        if enable_secure_aggregation:
            self.secure_aggregator = SecureAggregationEnclave(
                epc_size_mb=256,
                enable_memory_optimization=True
            )
            self.secure_aggregator.set_privacy_config(
                enable_secure_aggregation=True,
                noise_scale=0.001,
                privacy_budget=1.0
            )
            print(f"Secure Aggregation Enclave initialized: {self.secure_aggregator.get_enclave_id()}")
        else:
            self.secure_aggregator = None
        
        self._lock = threading.Lock()
        self._training_event = threading.Event()
        self._initialize_global_model()

    def _initialize_global_model(self):
        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(Config.MODEL_INPUT_SIZE, Config.MODEL_HIDDEN_SIZE)
                self.fc2 = nn.Linear(Config.MODEL_HIDDEN_SIZE, Config.MODEL_OUTPUT_SIZE)
                self.relu = nn.ReLU()
            
            def forward(self, x):
                x = self.relu(self.fc1(x))
                x = self.fc2(x)
                return x

        model = SimpleModel()
        self.aggregator.set_initial_model(model.state_dict())
        
        if self._enable_secure_aggregation and self.secure_aggregator:
            self.secure_aggregator.set_global_model(model.state_dict())
            self.secure_aggregator.set_expected_clients(Config.MIN_CLIENTS_FOR_AGGREGATION)

    def RegisterClient(self, request, context):
        client_id = request.client_id
        enclave_id = request.enclave_id
        enclave_quote = request.enclave_quote

        with self._lock:
            if len(self.clients) >= Config.MAX_CLIENTS:
                return federated_pb2.ClientRegistrationResponse(
                    success=False,
                    message="Server is full",
                    session_id="",
                    server_public_key=b""
                )

            session_id = str(uuid.uuid4())
            
            self.clients[session_id] = {
                'client_id': client_id,
                'enclave_id': enclave_id,
                'session_id': session_id,
                'registered': True,
                'gradients_submitted': False,
                'aes_key': None,
                'use_secure_aggregation': self._enable_secure_aggregation
            }

            server_pub_key = self.encryption_manager.get_public_key_bytes()

            return federated_pb2.ClientRegistrationResponse(
                success=True,
                message="Registration successful",
                session_id=session_id,
                server_public_key=server_pub_key
            )

    def GetAggregatorPublicKey(self, request, context):
        if not self._enable_secure_aggregation or self.secure_aggregator is None:
            return federated_pb2.AggregatorPublicKey(
                success=False,
                aggregator_public_key=b"",
                aggregator_enclave_id="",
                enclave_quote=b""
            )

        session_id = request.session_id
        with self._lock:
            if session_id not in self.clients:
                return federated_pb2.AggregatorPublicKey(
                    success=False,
                    aggregator_public_key=b"",
                    aggregator_enclave_id="",
                    enclave_quote=b""
                )

        return federated_pb2.AggregatorPublicKey(
            success=True,
            aggregator_public_key=self.secure_aggregator.get_public_key(),
            aggregator_enclave_id=self.secure_aggregator.get_enclave_id(),
            enclave_quote=self.secure_aggregator.get_enclave_quote()
        )

    def StartTraining(self, request, context):
        session_id = request.session_id
        
        with self._lock:
            if session_id not in self.clients:
                return federated_pb2.TrainingAck(
                    received=False,
                    message="Invalid session"
                )

        return federated_pb2.TrainingAck(
            received=True,
            message="Training instruction received"
        )

    def GetGlobalModel(self, request, context):
        session_id = request.session_id
        
        with self._lock:
            if session_id not in self.clients:
                return federated_pb2.GlobalModel(
                    success=False,
                    round=0,
                    layers=[],
                    model_hash=b""
                )

        if self._enable_secure_aggregation and self.secure_aggregator:
            global_model = self.secure_aggregator.get_global_model()
            current_round = self.secure_aggregator.get_current_round()
        else:
            global_model = self.aggregator.get_global_model()
            current_round = self.aggregator.get_current_round()
        
        layers = []
        for name, param in global_model.items():
            if 'weight' in name:
                base_name = name.replace('.weight', '')
                weight_bytes = param.detach().cpu().numpy().tobytes()
                bias_name = f"{base_name}.bias"
                bias_bytes = b""
                if bias_name in global_model:
                    bias_bytes = global_model[bias_name].detach().cpu().numpy().tobytes()
                layers.append(federated_pb2.LayerData(
                    name=base_name,
                    weights=weight_bytes,
                    biases=bias_bytes
                ))

        model_hash = EncryptionManager.compute_hash(
            ModelSerializer.model_state_to_bytes(global_model)
        )

        return federated_pb2.GlobalModel(
            success=True,
            round=current_round,
            layers=layers,
            model_hash=model_hash
        )

    def SendGradients(self, request, context):
        session_id = request.session_id
        client_id = request.client_id
        
        with self._lock:
            if session_id not in self.clients:
                current_round = self.secure_aggregator.get_current_round() \
                    if self.secure_aggregator else self.aggregator.get_current_round()
                return federated_pb2.AggregationResponse(
                    success=False,
                    message="Invalid session",
                    current_round=current_round,
                    continue_training=True
                )

        try:
            if self._enable_secure_aggregation and self.secure_aggregator:
                success = self.secure_aggregator.submit_encrypted_gradients(
                    client_id=client_id,
                    session_id=session_id,
                    encrypted_gradients=request.encrypted_gradients,
                    encrypted_aes_key=request.encrypted_aes_key,
                    nonce=request.nonce,
                    sample_count=request.sample_count
                )
                
                if not success:
                    return federated_pb2.AggregationResponse(
                        success=False,
                        message="Failed to submit gradients to secure aggregator",
                        current_round=self.secure_aggregator.get_current_round(),
                        continue_training=True
                    )

                self.clients[session_id]['gradients_submitted'] = True

                with self._lock:
                    ready_count = self.secure_aggregator.get_ready_client_count()
                    if ready_count >= Config.MIN_CLIENTS_FOR_AGGREGATION:
                        print(f"\n[Secure Aggregation] Starting secure aggregation with {ready_count} clients...")
                        print(f"[Secure Aggregation] Aggregator Enclave ID: {self.secure_aggregator.get_enclave_id()}")
                        
                        agg_success, aggregated_grads = self.secure_aggregator.aggregate_gradients_secure()
                        
                        if agg_success and aggregated_grads is not None:
                            updated_model = self.secure_aggregator.apply_gradients_to_global_model()
                            
                            if updated_model is not None:
                                self.aggregator.set_initial_model(updated_model)
                                
                                proof = self.secure_aggregator.get_aggregation_proof()
                                print(f"[Secure Aggregation] Round {self.secure_aggregator.get_current_round()} complete")
                                print(f"[Secure Aggregation] Proof: {proof['proof_hash'].hex()[:16]}...")
                                print(f"[Secure Aggregation] Individual client gradients are NOT visible to server!\n")
                            else:
                                print("[Secure Aggregation] Warning: Could not update global model")
                        else:
                            print("[Secure Aggregation] Warning: Aggregation failed")

                current_round = self.secure_aggregator.get_current_round()
                continue_training = current_round < Config.MAX_ROUNDS

                return federated_pb2.AggregationResponse(
                    success=True,
                    message="Gradients received and securely aggregated in Enclave",
                    current_round=current_round,
                    continue_training=continue_training
                )
            else:
                encrypted_grads = request.encrypted_gradients
                encrypted_aes_key = request.encrypted_aes_key
                nonce = request.nonce
                
                if self.clients[session_id]['aes_key'] is None:
                    aes_key = self.encryption_manager.decrypt_aes_key_with_rsa(encrypted_aes_key)
                    self.clients[session_id]['aes_key'] = aes_key
                    self.encryption_manager.set_aes_key(aes_key)

                grad_bytes = self.encryption_manager.decrypt_data(
                    encrypted_grads,
                    nonce,
                    aes_key=self.clients[session_id]['aes_key']
                )

                gradients = ModelSerializer.bytes_to_gradients(grad_bytes)

                self.aggregator.submit_client_gradients(
                    client_id,
                    gradients,
                    request.sample_count
                )

                self.clients[session_id]['gradients_submitted'] = True

                with self._lock:
                    ready_count = self.aggregator.get_ready_client_count()
                    if ready_count >= Config.MIN_CLIENTS_FOR_AGGREGATION:
                        self.aggregator.aggregate_gradients_fedavg()

                current_round = self.aggregator.get_current_round()
                continue_training = current_round < Config.MAX_ROUNDS

                return federated_pb2.AggregationResponse(
                    success=True,
                    message="Gradients received and aggregated",
                    current_round=current_round,
                    continue_training=continue_training
                )

        except Exception as e:
            current_round = self.secure_aggregator.get_current_round() \
                if self.secure_aggregator else self.aggregator.get_current_round()
            return federated_pb2.AggregationResponse(
                success=False,
                message=f"Error processing gradients: {str(e)}",
                current_round=current_round,
                continue_training=True
            )

    def GetAggregationProof(self, request, context):
        if not self._enable_secure_aggregation or self.secure_aggregator is None:
            return federated_pb2.AggregationProof(
                success=False,
                proof_hash=b"",
                aggregator_enclave_id="",
                signature=b"",
                round=0,
                client_count=0
            )

        session_id = request.session_id
        with self._lock:
            if session_id not in self.clients:
                return federated_pb2.AggregationProof(
                    success=False,
                    proof_hash=b"",
                    aggregator_enclave_id="",
                    signature=b"",
                    round=0,
                    client_count=0
                )

        proof = self.secure_aggregator.get_aggregation_proof()
        
        if not proof:
            return federated_pb2.AggregationProof(
                success=False,
                proof_hash=b"",
                aggregator_enclave_id="",
                signature=b"",
                round=0,
                client_count=0
            )

        return federated_pb2.AggregationProof(
            success=True,
            proof_hash=proof.get('proof_hash', b""),
            aggregator_enclave_id=proof.get('enclave_id', b"").decode(),
            signature=proof.get('signature', b""),
            round=int(proof.get('round', b"0").decode()),
            client_count=self.secure_aggregator.get_ready_client_count()
        )

    def get_secure_aggregator_status(self) -> Dict:
        if self.secure_aggregator:
            return self.secure_aggregator.get_status()
        return {}


class FLServer:
    def __init__(self, host=None, port=None, enable_secure_aggregation=True):
        self.host = host or Config.SERVER_HOST
        self.port = port or Config.SERVER_PORT
        self.server = None
        self._enable_secure_aggregation = enable_secure_aggregation
        self._service = None

    def start(self, max_workers=10):
        self._service = FederatedLearningService(
            enable_secure_aggregation=self._enable_secure_aggregation
        )
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
        federated_pb2_grpc.add_FederatedLearningServicer_to_server(
            self._service,
            self.server
        )
        self.server.add_insecure_port(f"{self.host}:{self.port}")
        self.server.start()
        print(f"Federated Learning Server started on {self.host}:{self.port}")
        print(f"Max clients: {Config.MAX_CLIENTS}")
        print(f"Min clients for aggregation: {Config.MIN_CLIENTS_FOR_AGGREGATION}")
        print(f"Max training rounds: {Config.MAX_ROUNDS}")
        print(f"Secure Aggregation: {'ENABLED' if self._enable_secure_aggregation else 'DISABLED'}")
        if self._enable_secure_aggregation:
            print("  - Gradients decrypted ONLY inside Secure Aggregation Enclave")
            print("  - Server cannot see individual client gradients")
            print("  - Enclave provides cryptographic proof of aggregation")

    def wait_for_termination(self):
        if self.server:
            self.server.wait_for_termination()

    def stop(self, grace=5):
        if self.server:
            self.server.stop(grace)

    def get_service(self):
        return self._service


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Start Federated Learning Server')
    parser.add_argument('--host', type=str, default='localhost', help='Server host')
    parser.add_argument('--port', type=int, default=50051, help='Server port')
    parser.add_argument('--workers', type=int, default=10, help='Number of worker threads')
    parser.add_argument('--disable-secure-agg', action='store_true', help='Disable secure aggregation')
    args = parser.parse_args()

    server = FLServer(
        host=args.host,
        port=args.port,
        enable_secure_aggregation=not args.disable_secure_agg
    )
    server.start(max_workers=args.workers)
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        print("\nServer shutting down...")
        server.stop()


if __name__ == '__main__':
    main()

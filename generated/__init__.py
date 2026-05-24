try:
    from . import federated_pb2
    from . import federated_pb2_grpc
    __all__ = ["federated_pb2", "federated_pb2_grpc"]
except ImportError:
    print("Warning: gRPC generated code not found.")
    print("Run 'python generate_grpc_code.py' to generate the code.")
    federated_pb2 = None
    federated_pb2_grpc = None

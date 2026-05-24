#!/usr/bin/env python3
import os
import subprocess
import sys

def generate_grpc_code():
    proto_dir = os.path.join(os.path.dirname(__file__), 'proto')
    output_dir = os.path.join(os.path.dirname(__file__), 'generated')
    
    os.makedirs(output_dir, exist_ok=True)
    
    proto_file = os.path.join(proto_dir, 'federated.proto')
    
    if not os.path.exists(proto_file):
        print(f"Error: Proto file not found at {proto_file}")
        return False
    
    try:
        cmd = [
            sys.executable, '-m', 'grpc_tools.protoc',
            f'--proto_path={proto_dir}',
            f'--python_out={output_dir}',
            f'--grpc_python_out={output_dir}',
            proto_file
        ]
        
        print(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f"Error generating gRPC code: {result.stderr}")
            return False
        
        init_file = os.path.join(output_dir, '__init__.py')
        with open(init_file, 'w') as f:
            f.write('from . import federated_pb2\n')
            f.write('from . import federated_pb2_grpc\n')
            f.write('\n')
            f.write('__all__ = ["federated_pb2", "federated_pb2_grpc"]\n')
        
        print("gRPC code generated successfully!")
        return True
        
    except Exception as e:
        print(f"Exception: {e}")
        return False

if __name__ == '__main__':
    success = generate_grpc_code()
    sys.exit(0 if success else 1)

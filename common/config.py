import os

class Config:
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    SERVER_HOST = os.getenv('FL_SERVER_HOST', 'localhost')
    SERVER_PORT = int(os.getenv('FL_SERVER_PORT', '50051'))
    
    MAX_CLIENTS = int(os.getenv('FL_MAX_CLIENTS', '10'))
    MIN_CLIENTS_FOR_AGGREGATION = int(os.getenv('FL_MIN_CLIENTS', '2'))
    
    MAX_ROUNDS = int(os.getenv('FL_MAX_ROUNDS', '10'))
    LOCAL_EPOCHS = int(os.getenv('FL_LOCAL_EPOCHS', '3'))
    BATCH_SIZE = int(os.getenv('FL_BATCH_SIZE', '32'))
    LEARNING_RATE = float(os.getenv('FL_LEARNING_RATE', '0.001'))
    
    ENCLAVE_ID_SIZE = 32
    SESSION_ID_SIZE = 16
    
    DP_NOISE_MULTIPLIER = float(os.getenv('FL_DP_NOISE', '0.01'))
    DP_L2_NORM_CLIP = float(os.getenv('FL_DP_CLIP', '1.0'))
    
    MODEL_INPUT_SIZE = 784
    MODEL_HIDDEN_SIZE = 256
    MODEL_OUTPUT_SIZE = 10
    
    EPC_SIZE_MB = int(os.getenv('FL_EPC_SIZE_MB', '128'))
    ENABLE_MEMORY_OPTIMIZATION = os.getenv('FL_ENABLE_MEM_OPT', 'true').lower() == 'true'
    ENABLE_SPARSE_GRADS = os.getenv('FL_ENABLE_SPARSE', 'true').lower() == 'true'
    SPARSITY_THRESHOLD = float(os.getenv('FL_SPARSITY_THRESHOLD', '1e-4'))
    ENABLE_QUANTIZATION = os.getenv('FL_ENABLE_QUANT', 'true').lower() == 'true'
    QUANTIZATION_BITS = int(os.getenv('FL_QUANT_BITS', '8'))
    MAX_ACTIVE_LAYERS = int(os.getenv('FL_MAX_ACTIVE_LAYERS', '2'))
    
    @classmethod
    def get_server_address(cls):
        return f"{cls.SERVER_HOST}:{cls.SERVER_PORT}"
    
    @classmethod
    def get_enclave_memory_config(cls):
        return {
            'epc_size_mb': cls.EPC_SIZE_MB,
            'enable_memory_optimization': cls.ENABLE_MEMORY_OPTIMIZATION,
            'enable_sparse_grads': cls.ENABLE_SPARSE_GRADS,
            'sparsity_threshold': cls.SPARSITY_THRESHOLD,
            'enable_quantization': cls.ENABLE_QUANTIZATION,
            'quantization_bits': cls.QUANTIZATION_BITS,
            'max_active_layers': cls.MAX_ACTIVE_LAYERS
        }

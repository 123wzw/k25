# 联邦学习系统 (Federated Learning System)

基于 Intel SGX Enclave 和 gRPC 的联邦学习系统。

## 系统架构

- **中心聚合服务器**: 接收客户端加密的梯度（无法解密查看）
- **安全聚合 Enclave**: 在独立的 SGX Enclave 内解密和聚合梯度，确保服务器无法窥探单个客户端的梯度
- **客户端**: 在 SGX Enclave 飞地内加载本地 PyTorch 模型并进行训练
- **端到端加密**: 客户端使用聚合 Enclave 公钥加密，只有聚合 Enclave 能解密
- **加密通信**: 使用 AES-GCM 加密梯度数据，RSA 进行密钥交换
- **gRPC 通信**: 客户端与服务器之间通过 gRPC 进行安全通信

## 目录结构

```
k25/
├── proto/              # gRPC 协议定义
│   └── federated.proto
├── generated/          # 生成的 gRPC Python 代码
├── common/             # 共享模块
│   ├── crypto.py       # 加密管理（AES, RSA, HMAC）
│   ├── model_utils.py  # 模型序列化工具
│   └── config.py       # 系统配置
├── server/             # 中心聚合服务器
│   ├── server.py       # gRPC 服务端实现
│   └── aggregator.py   # 联邦平均聚合算法
├── enclave/            # SGX Enclave 模拟器
│   └── sgx_enclave.py  # Enclave 模拟实现
├── client/             # 联邦学习客户端
│   └── fl_client.py    # 客户端实现
├── data/               # 数据加载模块
│   └── dataset.py      # MNIST 数据集处理
├── models/             # 神经网络模型
│   └── nn_models.py    # MLP 和 CNN 模型
├── run_server.py       # 启动服务器脚本
├── run_client.py       # 启动客户端脚本
├── run_simulation.py   # 多客户端模拟脚本
├── generate_grpc_code.py  # gRPC 代码生成
└── requirements.txt    # Python 依赖
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 生成 gRPC 代码

```bash
python generate_grpc_code.py
```

### 3. 运行模拟（推荐）

同时启动服务器和多个客户端进行联邦学习模拟：

```bash
python run_simulation.py --num-clients 3 --rounds 5 --epochs 1
```

参数说明：
- `--num-clients`: 客户端数量（默认 3）
- `--rounds`: 联邦训练轮数（默认 10）
- `--epochs`: 每轮本地训练轮数（默认 3）
- `--batch-size`: 批次大小（默认 32）
- `--lr`: 学习率（默认 0.001）
- `--model-type`: 模型类型（mlp 或 cnn）

### 4. 独立运行服务器和客户端

**终端 1 - 启动服务器：**
```bash
python run_server.py --host localhost --port 50051
```

**终端 2 - 启动客户端：**
```bash
python run_client.py --server localhost:50051 --rounds 5
```

## 核心功能

### SGX Enclave 模拟器
- 模型训练和推理在 Enclave 内部执行
- 梯度加密和解密在 Enclave 内部完成
- 支持远程证明（Attestation）
- 数据密封（Sealing）功能

### 加密方案
- **AES-GCM**: 对称加密梯度数据
- **RSA-OAEP**: 加密 AES 会话密钥
- **SHA-256**: 数据完整性验证
- **RSA-PSS**: 数字签名

### 联邦学习算法
- FedAvg（联邦平均）: 按样本数加权平均
- 简单平均: 等权重平均

## 配置说明

主要配置参数在 `common/config.py` 中：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| SERVER_PORT | 50051 | 服务器端口 |
| MAX_CLIENTS | 10 | 最大客户端数 |
| MIN_CLIENTS_FOR_AGGREGATION | 2 | 聚合最小客户端数 |
| MAX_ROUNDS | 10 | 最大训练轮数 |
| LOCAL_EPOCHS | 3 | 本地训练轮数 |
| BATCH_SIZE | 32 | 批次大小 |
| LEARNING_RATE | 0.001 | 学习率 |

## EPC 内存优化 (SGX_ERROR_OUT_OF_MEMORY 解决方案)

### 问题描述

Intel SGX 的 Enclave Page Cache (EPC) 大小有限（通常为 128MB 或 256MB）。当模型较大时，PyTorch 库和模型参数无法全部加载到 EPC 中，导致 `SGX_ERROR_OUT_OF_MEMORY` 错误。

### 解决方案

本系统实现了多层内存优化策略：

#### 1. EPC 内存管理器 ([memory_manager.py](file:///d:/桌面/biaozhu/abiaozhu/k25/enclave/memory_manager.py))
- **实时内存跟踪**: 精确监控每个 tensor 的内存使用
- **LRU 换入换出**: 自动将不活跃的层交换到外部存储
- **内存安全检查**: 操作前检查内存是否充足
- **自动垃圾回收**: 定期释放无用内存

#### 2. 分层训练 ([sgx_enclave.py](file:///d:/桌面/biaozhu/abiaozhu/k25/enclave/sgx_enclave.py#L135-L164))
- 只将需要的层加载到 EPC 中
- 可配置最大同时活跃层数（默认 2 层）
- 自动管理层的激活和休眠

#### 3. 梯度稀疏化
- 将小于阈值的梯度置为 0
- 减少内存占用和通信量
- 可配置稀疏阈值（默认 1e-4）

#### 4. 梯度量化
- 8-bit 量化减少 75% 内存
- 对精度影响极小
- 可配置量化位数（4-bit, 8-bit, 16-bit）

### 配置参数

通过环境变量配置：

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| FL_EPC_SIZE_MB | 128 | EPC 大小（MB） |
| FL_ENABLE_MEM_OPT | true | 启用内存优化 |
| FL_ENABLE_SPARSE | true | 启用梯度稀疏化 |
| FL_SPARSITY_THRESHOLD | 1e-4 | 稀疏阈值 |
| FL_ENABLE_QUANT | true | 启用梯度量化 |
| FL_QUANT_BITS | 8 | 量化位数 |
| FL_MAX_ACTIVE_LAYERS | 2 | 最大活跃层数 |

### 代码示例

```python
from enclave import SGXEnclaveSimulator

# 创建 Enclave，指定 EPC 大小为 64MB
enclave = SGXEnclaveSimulator(
    epc_size_mb=64,
    enable_memory_optimization=True
)

# 配置内存优化
enclave.set_memory_optimization_config(
    enable_sparse=True,
    sparsity_threshold=1e-4,
    enable_quantization=True,
    quantization_bits=8,
    max_active_layers=1
)

# 初始化大模型（即使模型超过 EPC 大小也能运行）
enclave.initialize_model(large_model)

# 查看内存状态
stats = enclave.get_memory_stats()
print(f"Memory used: {stats['used_mb']} MB")
```

### 运行内存优化测试

```bash
python test_memory_optimization.py
```

## 注意事项

1. **SGX 模拟器**: 当前使用软件模拟器模拟 SGX 功能。在真实 SGX 硬件上运行时，需要替换为真实的 Intel SGX SDK 调用。

2. **通信安全**: 示例使用 `insecure_channel`，生产环境应使用 TLS 加密：
   ```python
   credentials = grpc.ssl_channel_credentials()
   channel = grpc.secure_channel(address, credentials)
   ```

3. **数据集**: 示例使用 MNIST 手写数字数据集，首次运行时会自动下载。

4. **EPC 内存优化**: 默认启用所有内存优化。对于小模型，可以设置 `FL_ENABLE_MEM_OPT=false` 来获得最佳性能。

## 扩展功能建议

1. 添加差分隐私（Differential Privacy）支持
2. 实现安全聚合协议（Secure Aggregation）
3. 添加客户端选择机制
4. 支持更多模型架构
5. 实现真实的 SGX 硬件支持
6. 添加模型并行训练支持

# 模型复杂度分析工具

这个工具包提供了计算PyTorch模型参数量和操作数（OPs）的功能，特别针对二值训练进行了优化。

## 功能特性

- ✅ 计算模型总参数量和可训练参数量
- ✅ 计算模型各层的操作数
- ✅ 支持二值训练时的操作数调整
- ✅ 分析模型大小（内存占用）
- ✅ 支持批量大小对操作数的影响分析
- ✅ 详细的层级分析报告

## 主要函数

### 1. `count_parameters(model)`
计算模型的参数量。

**参数:**
- `model`: PyTorch模型

**返回:**
```python
{
    'total_params': int,        # 总参数量
    'trainable_params': int,    # 可训练参数量
    'non_trainable_params': int # 不可训练参数量
}
```

### 2. `count_ops_per_layer(module, input_shape, binary_training=False)`
计算单个层的操作数。

**参数:**
- `module`: 单个网络层
- `input_shape`: 输入张量的形状
- `binary_training`: 是否使用二值训练

**返回:**
```python
{
    'layer_type': str,          # 层类型
    'ops': float,              # 操作数
    'input_shape': tuple,      # 输入形状
    'binary_training': bool    # 是否二值训练
}
```

### 3. `count_model_ops(model, input_shape, binary_training=False, device='cpu')`
计算整个模型的操作数。

**参数:**
- `model`: PyTorch模型
- `input_shape`: 输入张量的形状 (batch_size, channels, height, width)
- `binary_training`: 是否使用二值训练
- `device`: 计算设备

**返回:**
```python
{
    'total_ops': float,        # 总操作数
    'layer_ops': list,         # 各层操作数详情
    'binary_training': bool,   # 是否二值训练
    'input_shape': tuple      # 输入形状
}
```

### 4. `analyze_model_complexity(model, input_shape, binary_training=False, device='cpu')`
综合分析模型复杂度（参数量和操作数）。

**参数:**
- `model`: PyTorch模型
- `input_shape`: 输入张量的形状
- `binary_training`: 是否使用二值训练
- `device`: 计算设备

**返回:**
```python
{
    'parameters': {
        'total_params': int,
        'trainable_params': int,
        'non_trainable_params': int,
        'model_size_mb': float
    },
    'operations': {
        'total_ops': float,
        'ops_per_sample': float,
        'binary_training': bool
    },
    'layer_analysis': list,
    'input_shape': tuple
}
```

### 5. `quick_analysis(model, input_shape, binary_training=False, device='cpu')`
快速分析模型并打印结果。

## 使用示例

### 基本使用

```python
import torch
from models.pymaf_net import pymaf_net
from utils.model_analysis import quick_analysis

# 创建模型
model = pymaf_net(pretrained=False)

# 快速分析
analysis = quick_analysis(
    model=model,
    input_shape=(1, 3, 224, 224),
    binary_training=False
)
```

### 详细分析

```python
from utils.model_analysis import analyze_model_complexity, print_model_analysis

# 详细分析
analysis = analyze_model_complexity(
    model=model,
    input_shape=(1, 3, 224, 224),
    binary_training=True
)

# 打印结果
print_model_analysis(analysis)
```

### 比较全精度和二值化模型

```python
# 分析全精度模型
analysis_full = analyze_model_complexity(model, (1, 3, 224, 224), binary_training=False)

# 分析二值化模型
analysis_binary = analyze_model_complexity(model, (1, 3, 224, 224), binary_training=True)

# 比较结果
full_ops = analysis_full['operations']['total_ops']
binary_ops = analysis_binary['operations']['total_ops']
reduction = (full_ops - binary_ops) / full_ops * 100

print(f"操作数减少: {reduction:.2f}%")
```

## 二值训练支持

当 `binary_training=True` 时，工具会自动调整操作数计算：

1. **卷积层**: 操作数减少约32倍（假设32位浮点数）
2. **全连接层**: 操作数减少约32倍
3. **模型大小**: 从32位/参数减少到1位/参数

## 支持的层类型

- ✅ `nn.Conv2d` - 卷积层
- ✅ `nn.Linear` - 全连接层
- ✅ `nn.BatchNorm2d` - 批量归一化
- ✅ `nn.ReLU` / `nn.LeakyReLU` - 激活函数
- ✅ `nn.MaxPool2d` / `nn.AvgPool2d` - 池化层
- ✅ `nn.AdaptiveAvgPool2d` - 自适应池化层
- ✅ 其他层类型（使用输入元素数量估计）

## 注意事项

1. **设备兼容性**: 确保模型和输入张量在同一设备上
2. **内存使用**: 大模型可能需要较多内存，建议使用GPU
3. **精度**: 二值训练的操作数减少是估算值，实际减少可能因硬件而异
4. **批量大小**: 操作数与批量大小成正比

## 运行演示

```bash
cd utils
python model_analysis_demo.py
```

这将运行完整的演示，包括：
- 基本模型分析
- 自定义模型分析
- 批量大小影响分析
- 全精度vs二值化对比

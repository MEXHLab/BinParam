import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)

def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    计算模型的参数量
    
    Args:
        model: PyTorch模型
        
    Returns:
        包含总参数量和可训练参数量的字典
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'non_trainable_params': total_params - trainable_params
    }

def count_ops_per_layer(module: nn.Module, input_shape: Tuple[int, ...], 
                       binary_training: bool = False) -> Dict[str, Union[int, float]]:
    """
    计算单个层的操作数
    
    Args:
        module: 单个网络层
        input_shape: 输入张量的形状 (batch_size, channels, height, width) 或 (batch_size, features)
        binary_training: 是否使用二值训练
        
    Returns:
        包含操作数的字典
    """
    ops = 0
    layer_type = module.__class__.__name__
    
    if isinstance(module, nn.Conv2d):
        # 卷积层操作数计算
        batch_size, in_channels, height, width = input_shape
        out_channels = module.out_channels
        kernel_size = module.kernel_size
        stride = module.stride
        padding = module.padding
        
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(padding, int):
            padding = (padding, padding)
            
        # 计算输出特征图尺寸
        out_height = (height + 2 * padding[0] - kernel_size[0]) // stride[0] + 1
        out_width = (width + 2 * padding[1] - kernel_size[1]) // stride[1] + 1
        
        # 每个输出像素需要 kernel_size[0] * kernel_size[1] * in_channels 次乘加操作
        conv_ops = out_height * out_width * out_channels * kernel_size[0] * kernel_size[1] * in_channels
        
        # 如果有偏置，需要额外的加法操作
        if module.bias is not None:
            conv_ops += out_height * out_width * out_channels
            
        ops = conv_ops
        
        # 二值训练时，卷积操作数减少（因为权重是二值的，乘法变为XOR操作）
        if binary_training:
            # 二值卷积的复杂度约为全精度卷积的1/32（假设32位浮点数）
            ops = ops / 32.0
            
    elif isinstance(module, nn.Linear):
        # 全连接层操作数计算
        batch_size, in_features = input_shape
        out_features = module.out_features
        
        # 矩阵乘法操作数
        linear_ops = batch_size * in_features * out_features
        
        # 如果有偏置，需要额外的加法操作
        if module.bias is not None:
            linear_ops += batch_size * out_features
            
        ops = linear_ops
        
        # 二值训练时，全连接层操作数减少
        if binary_training:
            ops = ops / 32.0
            
    elif isinstance(module, nn.BatchNorm2d):
        # 批量归一化操作数计算
        batch_size, channels, height, width = input_shape
        
        # 归一化操作：减均值、除方差、缩放、平移
        norm_ops = batch_size * channels * height * width * 4
        ops = norm_ops
        
    elif isinstance(module, nn.ReLU) or isinstance(module, nn.LeakyReLU):
        # 激活函数操作数计算
        total_elements = np.prod(input_shape)
        ops = total_elements
        
    elif isinstance(module, nn.MaxPool2d) or isinstance(module, nn.AvgPool2d):
        # 池化层操作数计算
        batch_size, channels, height, width = input_shape
        kernel_size = module.kernel_size
        stride = module.stride
        
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
            
        out_height = (height - kernel_size[0]) // stride[0] + 1
        out_width = (width - kernel_size[1]) // stride[1] + 1
        
        # 每个输出像素需要 kernel_size[0] * kernel_size[1] 次比较操作
        pool_ops = out_height * out_width * channels * kernel_size[0] * kernel_size[1]
        ops = pool_ops
        
    elif isinstance(module, nn.AdaptiveAvgPool2d):
        # 自适应平均池化操作数计算
        batch_size, channels, height, width = input_shape
        output_size = module.output_size
        
        if isinstance(output_size, int):
            output_size = (output_size, output_size)
            
        # 简化的操作数计算
        ops = batch_size * channels * output_size[0] * output_size[1] * (height // output_size[0]) * (width // output_size[1])
        
    else:
        # 其他层类型，使用输入元素数量作为估计
        ops = np.prod(input_shape)
        
    return {
        'layer_type': layer_type,
        'ops': ops,
        'input_shape': input_shape,
        'binary_training': binary_training
    }

def count_model_ops(model: nn.Module, input_shape: Tuple[int, ...], 
                   binary_training: bool = False, 
                   device: torch.device = torch.device('cpu')) -> Dict[str, Union[int, float]]:
    """
    计算整个模型的操作数
    
    Args:
        model: PyTorch模型
        input_shape: 输入张量的形状 (batch_size, channels, height, width)
        binary_training: 是否使用二值训练
        device: 计算设备
        
    Returns:
        包含总操作数和各层操作数的字典
    """
    model.eval()
    model.to(device)
    
    total_ops = 0
    layer_ops = []
    
    def register_hook(module):
        def hook(module, input, output):
            if len(input) > 0 and input[0] is not None:
                input_shape = tuple(input[0].shape)
                layer_info = count_ops_per_layer(module, input_shape, binary_training)
                layer_ops.append(layer_info)
                nonlocal total_ops
                total_ops += layer_info['ops']
        return hook
    
    # 注册钩子函数
    hooks = []
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # 只对叶子节点注册钩子
            hook = module.register_forward_hook(register_hook(module))
            hooks.append(hook)
    
    # 创建虚拟输入并前向传播
    dummy_input = torch.randn(input_shape, device=device)
    with torch.no_grad():
        model(dummy_input)
    
    # 移除钩子
    for hook in hooks:
        hook.remove()
    
    return {
        'total_ops': total_ops,
        'layer_ops': layer_ops,
        'binary_training': binary_training,
        'input_shape': input_shape
    }

def analyze_model_complexity(model: nn.Module, 
                           input_shape: Tuple[int, ...],
                           binary_training: bool = False,
                           device: torch.device = torch.device('cpu')) -> Dict:
    """
    综合分析模型复杂度（参数量和操作数）
    
    Args:
        model: PyTorch模型
        input_shape: 输入张量的形状
        binary_training: 是否使用二值训练
        device: 计算设备
        
    Returns:
        包含参数量和操作数分析的完整字典
    """
    # 计算参数量
    param_info = count_parameters(model)
    
    # 计算操作数
    ops_info = count_model_ops(model, input_shape, binary_training, device)
    
    # 计算模型大小（假设float32，每个参数4字节）
    model_size_mb = param_info['total_params'] * 4 / (1024 * 1024)
    
    # 如果是二值训练，模型大小会显著减少
    if binary_training:
        # 二值权重每个参数只需要1位，而不是32位
        binary_model_size_mb = param_info['total_params'] / 8 / (1024 * 1024)  # 1位 = 1/8字节
        model_size_mb = binary_model_size_mb
    
    # 格式化输出
    result = {
        'parameters': {
            'total_params': param_info['total_params'],
            'trainable_params': param_info['trainable_params'],
            'non_trainable_params': param_info['non_trainable_params'],
            'model_size_mb': model_size_mb
        },
        'operations': {
            'total_ops': ops_info['total_ops'],
            'ops_per_sample': ops_info['total_ops'] / input_shape[0],  # 每个样本的操作数
            'binary_training': binary_training
        },
        'layer_analysis': ops_info['layer_ops'],
        'input_shape': input_shape
    }
    
    return result

def print_model_analysis(analysis_result: Dict):
    """
    打印模型分析结果
    
    Args:
        analysis_result: analyze_model_complexity函数的输出结果
    """
    print("=" * 60)
    print("模型复杂度分析报告")
    print("=" * 60)
    
    # 参数量信息
    print("\n📊 参数量统计:")
    print(f"  总参数量: {analysis_result['parameters']['total_params']:,}")
    print(f"  可训练参数: {analysis_result['parameters']['trainable_params']:,}")
    print(f"  不可训练参数: {analysis_result['parameters']['non_trainable_params']:,}")
    print(f"  模型大小: {analysis_result['parameters']['model_size_mb']:.2f} MB")
    
    # 操作数信息
    print("\n⚡ 操作数统计:")
    print(f"  总操作数: {analysis_result['operations']['total_ops']:,.0f}")
    print(f"  每样本操作数: {analysis_result['operations']['ops_per_sample']:,.0f}")
    print(f"  二值训练: {'是' if analysis_result['operations']['binary_training'] else '否'}")
    
    # 输入信息
    print(f"\n📥 输入形状: {analysis_result['input_shape']}")
    
    # 各层分析
    print("\n🔍 各层操作数分析:")
    print("-" * 60)
    print(f"{'层类型':<20} {'操作数':<15} {'输入形状':<20}")
    print("-" * 60)
    
    for layer in analysis_result['layer_analysis']:
        layer_type = layer['layer_type']
        ops = f"{layer['ops']:,.0f}"
        input_shape = str(layer['input_shape'])
        print(f"{layer_type:<20} {ops:<15} {input_shape:<20}")
    
    print("=" * 60)

# 便捷函数
def quick_analysis(model: nn.Module, 
                  input_shape: Tuple[int, ...],
                  binary_training: bool = False,
                  device: torch.device = torch.device('cpu')):
    """
    快速分析模型并打印结果
    
    Args:
        model: PyTorch模型
        input_shape: 输入张量的形状
        binary_training: 是否使用二值训练
        device: 计算设备
    """
    analysis = analyze_model_complexity(model, input_shape, binary_training, device)
    print_model_analysis(analysis)
    return analysis
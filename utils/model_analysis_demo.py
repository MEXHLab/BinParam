#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型复杂度分析演示脚本
演示如何使用model_analysis.py中的函数来分析PyMAF模型的参数量和操作数
"""

import torch
import torch.nn as nn
import sys
import os

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.pymaf_net import pymaf_net
from utils.model_analysis import quick_analysis, analyze_model_complexity, print_model_analysis

def demo_basic_analysis():
    """演示基本的模型分析"""
    print("🚀 开始模型复杂度分析演示")
    print("=" * 60)
    
    # 创建PyMAF模型
    print("📦 创建PyMAF模型...")
    model = pymaf_net(pretrained=False)
    
    # 定义输入形状 (batch_size, channels, height, width)
    input_shape = (1, 3, 224, 224)
    
    print(f"📥 输入形状: {input_shape}")
    print()
    
    # 分析全精度模型
    print("🔍 分析全精度模型...")
    analysis_full = quick_analysis(
        model=model,
        input_shape=input_shape,
        binary_training=False,
        device=torch.device('cpu')
    )
    
    print("\n" + "="*60 + "\n")
    
    # 分析二值化模型
    print("🔍 分析二值化模型...")
    analysis_binary = quick_analysis(
        model=model,
        input_shape=input_shape,
        binary_training=True,
        device=torch.device('cpu')
    )
    
    # 比较结果
    print("\n" + "="*60)
    print("📊 全精度 vs 二值化 对比")
    print("="*60)
    
    full_ops = analysis_full['operations']['total_ops']
    binary_ops = analysis_binary['operations']['total_ops']
    full_params = analysis_full['parameters']['total_params']
    binary_size = analysis_binary['parameters']['model_size_mb']
    full_size = analysis_full['parameters']['model_size_mb']
    
    print(f"操作数减少比例: {((full_ops - binary_ops) / full_ops * 100):.2f}%")
    print(f"模型大小减少比例: {((full_size - binary_size) / full_size * 100):.2f}%")
    print(f"二值化操作数: {binary_ops:,.0f}")
    print(f"全精度操作数: {full_ops:,.0f}")
    print(f"二值化模型大小: {binary_size:.2f} MB")
    print(f"全精度模型大小: {full_size:.2f} MB")

def demo_custom_model():
    """演示自定义模型的分析"""
    print("\n" + "="*60)
    print("🔧 自定义模型分析演示")
    print("="*60)
    
    # 创建一个简单的自定义模型
    class SimpleModel(nn.Module):
        def __init__(self):
            super(SimpleModel, self).__init__()
            self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
            self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
            self.pool = nn.MaxPool2d(2, 2)
            self.fc1 = nn.Linear(128 * 56 * 56, 512)
            self.fc2 = nn.Linear(512, 10)
            self.relu = nn.ReLU()
            
        def forward(self, x):
            x = self.pool(self.relu(self.conv1(x)))
            x = self.pool(self.relu(self.conv2(x)))
            x = x.view(x.size(0), -1)
            x = self.relu(self.fc1(x))
            x = self.fc2(x)
            return x
    
    model = SimpleModel()
    input_shape = (1, 3, 224, 224)
    
    print("📦 创建简单卷积神经网络...")
    quick_analysis(model, input_shape, binary_training=False)

def demo_batch_size_impact():
    """演示批量大小对操作数的影响"""
    print("\n" + "="*60)
    print("📈 批量大小对操作数的影响分析")
    print("="*60)
    
    model = pymaf_net(pretrained=False)
    
    batch_sizes = [1, 4, 8, 16, 32]
    
    print(f"{'批量大小':<10} {'总操作数':<15} {'每样本操作数':<15}")
    print("-" * 50)
    
    for batch_size in batch_sizes:
        input_shape = (batch_size, 3, 224, 224)
        analysis = analyze_model_complexity(model, input_shape, binary_training=False)
        
        total_ops = analysis['operations']['total_ops']
        ops_per_sample = analysis['operations']['ops_per_sample']
        
        print(f"{batch_size:<10} {total_ops:>15,.0f} {ops_per_sample:>15,.0f}")

if __name__ == "__main__":
    try:
        # 运行演示
        # demo_basic_analysis()
        demo_custom_model()
        # demo_batch_size_impact()
        
        print("\n✅ 所有演示完成！")
        
    except Exception as e:
        print(f"❌ 演示过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
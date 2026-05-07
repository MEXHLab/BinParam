#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
示例脚本：演示如何使用YAML配置文件加载HMR网络参数
"""

import torch
from models.hmr_net import HMRLayer

def main():
    # 示例specs_dict
    specs_dict = {
        'pose': 72,
        'shape': 10,
        'cam': 3
    }
    
    # 创建HMR网络实例，使用默认配置文件
    hmr_layer = HMRLayer(
        feat_dim=2048,
        mid_dim=1024,
        specs_dict=specs_dict,
        config_path='config/hmr_config.yaml'  # 指定配置文件路径
    )
    
    print("HMR网络配置:")
    print(f"binarize: {hmr_layer.config['binarize']}")
    print(f"keep_first_precision: {hmr_layer.config['keep_first_precision']}")
    print(f"keep_last_precision: {hmr_layer.config['keep_last_precision']}")
    
    # 创建示例输入
    batch_size = 2
    feat = torch.randn(batch_size, 2048)
    init_vector_dict = VectorDict({
        'pose': torch.randn(batch_size, 72),
        'shape': torch.randn(batch_size, 10),
        'cam': torch.randn(batch_size, 3)
    })
    
    # 前向传播
    with torch.no_grad():
        output = hmr_layer(feat, init_vector_dict, n_iter=3)
    
    print("\n前向传播成功!")
    print(f"输出形状: pose={output['pose'].shape}, shape={output['shape'].shape}, cam={output['cam'].shape}")

if __name__ == "__main__":
    main() 
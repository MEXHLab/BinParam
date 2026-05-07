#!/usr/bin/env python3
"""
模型复杂度分析使用示例
"""

import os
import sys

def example_usage():
    """展示如何使用模型复杂度分析功能"""
    
    print("=" * 60)
    print("PyMAF 模型复杂度分析使用示例")
    print("=" * 60)
    
    print("\n1. 安装依赖:")
    print("   pip install -r requirements_profile.txt")
    
    print("\n2. 在评估时启用模型分析:")
    print("   python eval.py --checkpoint=path/to/model.pt --dataset=h36m-p1 --profile_model")
    
    print("\n3. 指定输入尺寸:")
    print("   python eval.py --checkpoint=path/to/model.pt --dataset=h36m-p1 --profile_model --input_size=224")
    
    print("\n4. 独立测试模型复杂度:")
    print("   python test_model_profile.py --regressor=pymaf_net")
    print("   python test_model_profile.py --regressor=hmr")
    
    print("\n5. 完整评估命令示例:")
    print("   python eval.py \\")
    print("       --checkpoint=data/model_checkpoint.pt \\")
    print("       --dataset=h36m-p1 \\")
    print("       --profile_model \\")
    print("       --input_size=224 \\")
    print("       --batch_size=32 \\")
    print("       --log_freq=50")
    
    print("\n6. 输出示例:")
    print("   ============================================================")
    print("   模型复杂度分析")
    print("   ============================================================")
    print("   参数量统计:")
    print("     总参数量: 23,456,789")
    print("     可训练参数: 23,456,789")
    print("     浮点参数: 23,456,789")
    print("     二值参数: 0")
    print("   ")
    print("   FLOPs统计 (thop):")
    print("     FLOPs: 1.234G")
    print("     参数量: 23.457M")
    print("   ")
    print("   推理时间测试:")
    print("     平均推理时间: 15.67 ms")
    print("     FPS: 63.82")
    print("   ============================================================")
    
    print("\n7. 二值化模型输出示例:")
    print("   ============================================================")
    print("   模型复杂度分析")
    print("   ============================================================")
    print("   参数量统计:")
    print("     总参数量: 23,456,789")
    print("     可训练参数: 23,456,789")
    print("     浮点参数: 15,678,901")
    print("     二值参数: 7,777,888")
    print("     二值化比例: 33.15%")
    print("   ")
    print("   FLOPs统计 (thop):")
    print("     FLOPs: 1.234G")
    print("     参数量: 23.457M")
    print("   ")
    print("   操作统计:")
    print("     二值操作: 456,789,012")
    print("     浮点操作: 789,123,456")
    print("     二值操作比例: 36.67%")
    print("   ")
    print("   推理时间测试:")
    print("     平均推理时间: 12.34 ms")
    print("     FPS: 81.04")
    print("   ============================================================")
    
    print("\n8. 支持的参数:")
    print("   --profile_model: 启用模型复杂度分析")
    print("   --input_size: 输入图像尺寸 (默认: 224)")
    print("   --batch_size: 批处理大小 (默认: 32)")
    print("   --regressor: 模型类型 (hmr 或 pymaf_net)")
    
    print("\n9. 注意事项:")
    print("   - 需要安装thop库: pip install thop")
    print("   - GPU测试时会自动同步以确保时间准确性")
    print("   - 包含预热阶段避免首次推理延迟")
    print("   - 二值化检测基于权重数据类型")
    
    print("\n10. 故障排除:")
    print("    - thop安装失败: pip install git+https://github.com/Lyken17/pytorch-OpCounter.git")
    print("    - 内存不足: 减小batch_size或input_size")
    print("    - 二值化检测不准确: 检查权重数据类型")

if __name__ == '__main__':
    example_usage()


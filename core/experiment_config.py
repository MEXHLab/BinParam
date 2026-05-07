# -*- coding: utf-8 -*-
"""
实验配置模块
用于管理PyMAF网络中的所有实验参数和设置
"""

import torch
from yacs.config import CfgNode as CN

# 创建实验配置节点
exp_cfg = CN(new_allowed=True)

# 基础实验参数
exp_cfg.EXPERIMENT = CN(new_allowed=True)
exp_cfg.EXPERIMENT.ITER_NUMBER = 1
exp_cfg.EXPERIMENT.POSE_DIM = 144
exp_cfg.EXPERIMENT.SHAPE_DIM = 10
exp_cfg.EXPERIMENT.CAM_DIM = 12
exp_cfg.EXPERIMENT.TEST_NUM = 26

# 编码器相关配置
exp_cfg.ENCODER = CN(new_allowed=True)
exp_cfg.ENCODER.FEATURE_ENCODER_GRADIENT = True  # 冻结编码器的权重，（加载全精度的编码器的权重）
exp_cfg.ENCODER.BINARIZE = False  # 编码器是否二值化

# 解码器相关配置
exp_cfg.DECODER = CN(new_allowed=True)
exp_cfg.DECODER.BINARY_DECONV = False  # 反卷积的量化
exp_cfg.DECODER.BINARIZE = False  # 解码器是否二值化
exp_cfg.DECODER.BINARIZE_LAYER = "test"  # 二值化层名称
exp_cfg.DECODER.BINARIZE_LAYER_DEPTH = 1  # 二值化层深度
exp_cfg.DECODER.KEEP_LAST_LAYER_FULL_PRECISION = False  # 保持最后一层全精度

# 网络架构相关配置
exp_cfg.NETWORK = CN(new_allowed=True)
exp_cfg.NETWORK.BN_MOMENTUM = 0.1  # 批量归一化的动量参数

# 量化相关配置
exp_cfg.QUANTIZATION = CN(new_allowed=True)
exp_cfg.QUANTIZATION.BINARY_ACTIVATION = True  # 是否使用二值化激活
exp_cfg.QUANTIZATION.SCALING_FACTOR = True  # 是否使用缩放因子

# 投影器相关配置
exp_cfg.PROJECTOR = CN(new_allowed=True)
exp_cfg.PROJECTOR.TYPE = "orthogonal"  # "orthogonal" 或 "hadamard"
exp_cfg.PROJECTOR.EPS = 1e-6  # 数值稳定性参数

# 正则化相关配置
exp_cfg.REGULARIZATION = CN(new_allowed=True)
exp_cfg.REGULARIZATION.GROUP_EMA = True  # 是否使用分组指数移动平均
exp_cfg.REGULARIZATION.EMA_DIM = 256  # EMA维度

def get_experiment_config():
    """获取实验配置的默认值"""
    return exp_cfg.clone()

def update_experiment_config(config_file):
    """从配置文件更新实验配置"""
    cfg = get_experiment_config()
    if config_file is not None:
        cfg.merge_from_file(config_file)
    return cfg

def get_encoder_import():
    """根据编码器配置返回正确的导入语句"""
    if exp_cfg.ENCODER.BINARIZE:
        return "from .bi_pose_resnet import get_resnet_encoder"
    else:
        return "from .pose_resnet import get_resnet_encoder"

def get_experiment_params():
    """获取所有实验参数作为字典"""
    return {
        'iter_number': exp_cfg.EXPERIMENT.ITER_NUMBER,
        'posedim': exp_cfg.EXPERIMENT.POSE_DIM,
        'shapedim': exp_cfg.EXPERIMENT.SHAPE_DIM,
        'camdim': exp_cfg.EXPERIMENT.CAM_DIM,
        'test_num': exp_cfg.EXPERIMENT.TEST_NUM,
        'feature_encoder_gradient': exp_cfg.ENCODER.FEATURE_ENCODER_GRADIENT,
        'binary_deconv': exp_cfg.DECODER.BINARY_DECONV,
        'encoder_binarize': exp_cfg.ENCODER.BINARIZE,
        'decoder_binarize': exp_cfg.DECODER.BINARIZE,
        'decoder_binarize_layer': exp_cfg.DECODER.BINARIZE_LAYER,
        'decoder_binarize_layer_depth': exp_cfg.DECODER.BINARIZE_LAYER_DEPTH,
        'keep_last_layer_full_precision': exp_cfg.DECODER.KEEP_LAST_LAYER_FULL_PRECISION,
        'bn_momentum': exp_cfg.NETWORK.BN_MOMENTUM,
    }

# 预定义的实验配置
EXPERIMENT_PRESETS = {
    'default': {
        'EXPERIMENT.ITER_NUMBER': 1,
        'EXPERIMENT.POSE_DIM': 144,
        'EXPERIMENT.SHAPE_DIM': 10,
        'EXPERIMENT.CAM_DIM': 12,
        'ENCODER.BINARIZE': False,
        'DECODER.BINARIZE': False,
        'DECODER.BINARY_DECONV': False,
    },
    'binary_encoder': {
        'EXPERIMENT.ITER_NUMBER': 1,
        'EXPERIMENT.POSE_DIM': 144,
        'EXPERIMENT.SHAPE_DIM': 10,
        'EXPERIMENT.CAM_DIM': 12,
        'ENCODER.BINARIZE': True,
        'DECODER.BINARIZE': False,
        'DECODER.BINARY_DECONV': False,
    },
    'binary_decoder': {
        'EXPERIMENT.ITER_NUMBER': 1,
        'EXPERIMENT.POSE_DIM': 144,
        'EXPERIMENT.SHAPE_DIM': 10,
        'EXPERIMENT.CAM_DIM': 12,
        'ENCODER.BINARIZE': False,
        'DECODER.BINARIZE': True,
        'DECODER.BINARY_DECONV': True,
    },
    'full_binary': {
        'EXPERIMENT.ITER_NUMBER': 1,
        'EXPERIMENT.POSE_DIM': 144,
        'EXPERIMENT.SHAPE_DIM': 10,
        'EXPERIMENT.CAM_DIM': 12,
        'ENCODER.BINARIZE': True,
        'DECODER.BINARIZE': True,
        'DECODER.BINARY_DECONV': True,
    },
}

def load_experiment_preset(preset_name):
    """加载预定义的实验配置"""
    if preset_name not in EXPERIMENT_PRESETS:
        raise ValueError(f"未知的实验预设: {preset_name}")
    
    cfg = get_experiment_config()
    preset = EXPERIMENT_PRESETS[preset_name]
    
    for key, value in preset.items():
        keys = key.split('.')
        current = cfg
        for k in keys[:-1]:
            current = current[k]
        current[keys[-1]] = value
    
    return cfg 
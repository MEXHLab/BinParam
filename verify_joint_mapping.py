"""
验证SMPL到MPII的关节映射是否正确
通过可视化来检查每个关节点的位置
"""

import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from models import SMPL
from core import path_config

# MPII的16个关键点名称
MPII_JOINT_NAMES = [
    'right ankle',    # 0
    'right knee',     # 1
    'right hip',      # 2
    'left hip',       # 3
    'left knee',      # 4
    'left ankle',     # 5
    'pelvis',         # 6
    'thorax',         # 7
    'upper neck',     # 8
    'head top',       # 9
    'right wrist',    # 10
    'right elbow',    # 11
    'right shoulder', # 12
    'left shoulder',  # 13
    'left elbow',     # 14
    'left wrist',     # 15
]

# SMPL的24个关节名称（根据constants.py和SMPL模型）
SMPL_JOINT_NAMES = [
    'Pelvis',         # 0
    'L_Hip',          # 1
    'R_Hip',          # 2
    'Spine1',         # 3
    'L_Knee',         # 4
    'R_Knee',         # 5
    'Spine2',         # 6
    'L_Ankle',        # 7
    'R_Ankle',        # 8
    'Spine3',         # 9
    'L_Foot',         # 10
    'R_Foot',         # 11
    'Neck',           # 12
    'L_Collar',       # 13
    'R_Collar',       # 14
    'Head',           # 15
    'L_Shoulder',     # 16
    'R_Shoulder',     # 17
    'L_Elbow',        # 18
    'R_Elbow',        # 19
    'L_Wrist',        # 20
    'R_Wrist',        # 21
    'L_Hand',         # 22
    'R_Hand',         # 23
]

# 当前的映射
SMPL_TO_MPII = [
    8,   # 0: right ankle -> R_Ankle (8)
    5,   # 1: right knee -> R_Knee (5)
    2,   # 2: right hip -> R_Hip (2)
    1,   # 3: left hip -> L_Hip (1)
    4,   # 4: left knee -> L_Knee (4)
    7,   # 5: left ankle -> L_Ankle (7)
    0,   # 6: pelvis -> Pelvis (0)
    9,   # 7: thorax -> Spine3 (9)
    12,  # 8: upper neck -> Neck (12)
    15,  # 9: head top -> Head (15)
    21,  # 10: right wrist -> R_Wrist (21)
    19,  # 11: right elbow -> R_Elbow (19)
    17,  # 12: right shoulder -> R_Shoulder (17)
    16,  # 13: left shoulder -> L_Shoulder (16)
    18,  # 14: left elbow -> L_Elbow (18)
    20,  # 15: left wrist -> L_Wrist (20)
]

print("=" * 80)
print("SMPL到MPII的关节映射:")
print("=" * 80)
for mpii_idx in range(16):
    smpl_idx = SMPL_TO_MPII[mpii_idx]
    print(f"MPII {mpii_idx:2d} ({MPII_JOINT_NAMES[mpii_idx]:15s}) -> "
          f"SMPL {smpl_idx:2d} ({SMPL_JOINT_NAMES[smpl_idx]:15s})")

print("\n" + "=" * 80)
print("验证映射的正确性:")
print("=" * 80)

# 检查左右是否对应
print("\n检查左右对应:")
right_joints = [0, 1, 2, 10, 11, 12]  # MPII的右侧关节
left_joints = [3, 4, 5, 13, 14, 15]   # MPII的左侧关节

for mpii_idx in right_joints:
    smpl_idx = SMPL_TO_MPII[mpii_idx]
    smpl_name = SMPL_JOINT_NAMES[smpl_idx]
    if 'R_' not in smpl_name and smpl_name != 'R_Hip' and smpl_name != 'R_Ankle' and smpl_name != 'R_Knee' and smpl_name != 'R_Shoulder' and smpl_name != 'R_Elbow' and smpl_name != 'R_Wrist':
        print(f"  ⚠️  MPII {mpii_idx} ({MPII_JOINT_NAMES[mpii_idx]}) -> SMPL {smpl_idx} ({smpl_name}) - 可能不是右侧关节!")

for mpii_idx in left_joints:
    smpl_idx = SMPL_TO_MPII[mpii_idx]
    smpl_name = SMPL_JOINT_NAMES[smpl_idx]
    if 'L_' not in smpl_name and smpl_name != 'L_Hip' and smpl_name != 'L_Ankle' and smpl_name != 'L_Knee' and smpl_name != 'L_Shoulder' and smpl_name != 'L_Elbow' and smpl_name != 'L_Wrist':
        print(f"  ⚠️  MPII {mpii_idx} ({MPII_JOINT_NAMES[mpii_idx]}) -> SMPL {smpl_idx} ({smpl_name}) - 可能不是左侧关节!")

print("\n" + "=" * 80)
print("建议的验证方法:")
print("=" * 80)
print("1. 运行可视化脚本，检查预测的关键点位置是否合理")
print("2. 对比GT关键点和预测关键点，看是否左右混淆")
print("3. 检查特定关节（如手腕、脚踝）的位置是否正确")
print("\n如果发现左右混淆，可能需要交换某些关节的映射")


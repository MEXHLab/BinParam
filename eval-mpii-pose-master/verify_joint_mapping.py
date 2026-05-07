"""
验证SMPL到MPII的关节映射是否正确
"""

import h5py
import scipy.io
import numpy as np

# 加载一个参考预测结果，查看其格式
ref_file = 'preds/reference/newell.h5'

print("检查参考预测结果的格式...")
try:
    with h5py.File(ref_file, 'r') as f:
        ref_preds = f['preds'][:]
        print(f"参考预测结果形状: {ref_preds.shape}")
        print(f"格式: [2, 16, N] 或 [N, 16, 2]")
        
        if ref_preds.shape[0] == 2:
            print("格式: [2, 16, N]")
            print("第一个维度是坐标 (x, y)")
            print("第二个维度是16个MPII关键点")
        else:
            print("格式: [N, 16, 2]")
            print("第一个维度是样本数")
            print("第二个维度是16个MPII关键点")
except Exception as e:
    print(f"无法加载参考文件: {e}")

print("\n" + "="*60)
print("MPII的16个关键点顺序（根据评估代码推断）:")
print("="*60)
mpii_joints = [
    "0: right ankle",
    "1: right knee", 
    "2: right hip",
    "3: left hip",
    "4: left knee",
    "5: left ankle",
    "6: pelvis (评估时被排除)",
    "7: thorax (评估时被排除)",
    "8: upper neck",
    "9: head top",
    "10: right wrist",
    "11: right elbow",
    "12: right shoulder",
    "13: left shoulder",
    "14: left elbow",
    "15: left wrist"
]

for joint in mpii_joints:
    print(f"  {joint}")

print("\n" + "="*60)
print("MPII评估时使用的14个关节:")
print("="*60)
print("  0-5: 下体 (MPII 0-5)")
print("  6-11: 上体 (MPII 10-15)")
print("  12-13: 头部 (MPII 8-9)")

print("\n" + "="*60)
print("SMPL的24个关节顺序:")
print("="*60)
smpl_joints = [
    "0: Pelvis",
    "1: L_Hip",
    "2: R_Hip",
    "3: Spine1",
    "4: L_Knee",
    "5: R_Knee",
    "6: Spine2",
    "7: L_Ankle",
    "8: R_Ankle",
    "9: Spine3",
    "10: L_Foot",
    "11: R_Foot",
    "12: Neck",
    "13: L_Collar",
    "14: R_Collar",
    "15: Head",
    "16: L_Shoulder",
    "17: R_Shoulder",
    "18: L_Elbow",
    "19: R_Elbow",
    "20: L_Wrist",
    "21: R_Wrist",
    "22: L_Hand",
    "23: R_Hand"
]

for joint in smpl_joints:
    print(f"  {joint}")

print("\n" + "="*60)
print("当前SMPL到MPII的映射:")
print("="*60)
SMPL_TO_MPII = [
    8,   # 0: right ankle (SMPL joint 8 - R_Ankle)
    5,   # 1: right knee (SMPL joint 5 - R_Knee)
    2,   # 2: right hip (SMPL joint 2 - R_Hip)
    1,   # 3: left hip (SMPL joint 1 - L_Hip)
    4,   # 4: left knee (SMPL joint 4 - L_Knee)
    7,   # 5: left ankle (SMPL joint 7 - L_Ankle)
    0,   # 6: pelvis (SMPL joint 0 - Pelvis) [评估时被排除]
    9,   # 7: thorax (SMPL joint 9 - Spine3) [评估时被排除]
    12,  # 8: upper neck (SMPL joint 12 - Neck)
    15,  # 9: head top (SMPL joint 15 - Head)
    21,  # 10: right wrist (SMPL joint 21 - R_Wrist)
    19,  # 11: right elbow (SMPL joint 19 - R_Elbow)
    17,  # 12: right shoulder (SMPL joint 17 - R_Shoulder)
    16,  # 13: left shoulder (SMPL joint 16 - L_Shoulder)
    18,  # 14: left elbow (SMPL joint 18 - L_Elbow)
    20,  # 15: left wrist (SMPL joint 20 - L_Wrist)
]

for mpii_idx, smpl_idx in enumerate(SMPL_TO_MPII):
    mpii_name = mpii_joints[mpii_idx].split(":")[1].strip()
    smpl_name = smpl_joints[smpl_idx].split(":")[1].strip()
    status = "[评估时被排除]" if mpii_idx in [6, 7] else ""
    print(f"  MPII {mpii_idx:2d} ({mpii_name:15s}) <- SMPL {smpl_idx:2d} ({smpl_name:15s}) {status}")

print("\n" + "="*60)
print("建议检查:")
print("="*60)
print("1. 确认MPII的16个关键点ID顺序是否正确")
print("2. 确认thorax应该映射到Spine3 (9) 还是其他关节")
print("3. 确认upper neck和thorax是否应该映射到不同的SMPL关节")
print("4. 如果指标仍然很低，可能需要检查:")
print("   - 坐标系统是否一致（图像坐标 vs 归一化坐标）")
print("   - 预测结果的顺序是否与GT一致")
print("   - 是否有左右混淆的问题")


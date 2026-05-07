#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MPII数据集测试脚本，用于测试PyMAF模型
参考deep-high-resolution-net.pytorch-master的测试逻辑

GT关键点存储在: /data/cyj/code/PyMAF/eval-mpii-pose-master/annot/mpii_human_pose_v1_u12_1.mat

使用示例:
    # 基本使用（使用默认预训练模型）
    python eval_mpii.py --subset val --output_dir ./output/mpii
    
    # 使用自定义检查点
    python eval_mpii.py --subset val --checkpoint /path/to/checkpoint.pth --output_dir ./output/mpii
    
    # 启用可视化（随机选择10张图片进行可视化）
    python eval_mpii.py --subset val --checkpoint /path/to/checkpoint.pth --output_dir ./output/mpii --visualize
"""

import os
import sys
import argparse
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
import h5py
import scipy.io
import cv2
import random

# 添加项目路径
sys.path.insert(0, os.path.dirname(__file__))

from core.cfgs import cfg
from yacs.config import CfgNode as CN
from models import pymaf_net
from models import SMPL
from core import path_config, constants
from datasets.mpii_dataset import MPIIDataset
from utils.imutils import transform_pts
from utils.geometry import projection


# SMPL到MPII的关节映射
# MPII关节顺序: 0-r ankle, 1-r knee, 2-r hip, 3-l hip, 4-l knee, 5-l ankle,
#              6-pelvis, 7-thorax, 8-upper neck, 9-head top,
#              10-r wrist, 11-r elbow, 12-r shoulder, 13-l shoulder, 14-l elbow, 15-l wrist
SMPL_TO_MPII = [
    11,   # 0: right ankle
    10,   # 1: right knee
    9,    # 2: right hip
    12,   # 3: left hip
    13,   # 4: left knee
    14,   # 5: left ankle
    0,    # 6: pelvis (计算为right hip和left hip的平均)
    0,    # 7: thorax (计算为right shoulder和left shoulder的平均)
    1,    # 8: upper neck
    0,    # 9: head top (使用vertices中的头部顶点)
    4,    # 10: right wrist
    3,    # 11: right elbow
    2,    # 12: right shoulder
    5,    # 13: left shoulder
    6,    # 14: left elbow
    7,    # 15: left wrist
]

HEAD_VERTEX_IDX = 411  # 头部顶点索引（用于head top）


def convert_to_original_coords(pred_keypoints_2d, center, scale, res=(224, 224)):
    """
    将归一化的2D坐标转换回原始图像坐标
    
    Args:
        pred_keypoints_2d: [B, N, 2] 归一化的2D坐标（范围[-1, 1]）
        center: [B, 2] 裁剪中心（原始图像坐标，1-based）
        scale: [B, 1] 缩放因子
        res: 输入分辨率 [height, width]
    
    Returns:
        keypoints_orig: [B, N, 2] 原始图像坐标（1-based，与MPII格式一致）
    """
    if torch.is_tensor(pred_keypoints_2d):
        pred_keypoints_2d = pred_keypoints_2d.detach().cpu().numpy()
    
    batch_size, num_joints = pred_keypoints_2d.shape[0], pred_keypoints_2d.shape[1]
    res_h, res_w = res[0], res[1] if isinstance(res, (list, tuple)) else res
    
    # 归一化坐标[-1, 1] -> 像素坐标[0, res] -> 1-based坐标[1, res+1]
    pred_keypoints_2d_pixel = pred_keypoints_2d.copy()
    pred_keypoints_2d_pixel[:, :, 0] = (pred_keypoints_2d[:, :, 0] + 1.0) / 2.0 * res_w + 1.0
    pred_keypoints_2d_pixel[:, :, 1] = (pred_keypoints_2d[:, :, 1] + 1.0) / 2.0 * res_h + 1.0
    
    # 转换回原始图像坐标
    keypoints_orig = np.zeros((batch_size, num_joints, 2), dtype=np.float32)
    for b in range(batch_size):
        center_b = np.array(center[b], dtype=np.float32) if isinstance(center, np.ndarray) else np.array(center[b])
        scale_b = scale[b, 0] if scale[b].ndim > 0 else scale[b]
        if isinstance(scale_b, np.ndarray):
            scale_b = scale_b.item()
        
        coords = pred_keypoints_2d_pixel[b]
        keypoints_orig[b] = transform_pts(coords, center_b, scale_b, res, invert=1, rot=0)
    
    return keypoints_orig


def get_smpl_output(output, smpl):
    """
    从PyMAF输出中获取SMPL mesh和关节
    
    Args:
        output: PyMAF模型的输出字典
        smpl: SMPL模型
    
    Returns:
        pred_vertices: [B, 6890, 3] 预测的顶点
        smpl_joints_3d: [B, 24, 3] SMPL的24个关节
        pred_camera: [B, 3] 相机参数
    """
    pred_camera = output['theta'][:, :3]
    
    # 获取vertices和joints
    if 'verts' in output and 'smpl_kp_3d' in output:
        pred_vertices = output['verts']
        smpl_joints_3d = output['smpl_kp_3d'][:, :24, :]
    else:
        # 需要从rotmat和shape重新生成
        if 'rotmat' not in output:
            raise ValueError('output中必须包含rotmat或verts+smpl_kp_3d')
        
        pred_rotmat = output['rotmat']
        pred_betas = output.get('pred_shape', output['theta'][:, 3:13])
        
        smpl_output = smpl(
            betas=pred_betas,
            body_pose=pred_rotmat[:, 1:],
            global_orient=pred_rotmat[:, 0:1],
            pose2rot=False
        )
        pred_vertices = smpl_output.vertices
        smpl_joints_3d = smpl_output.joints[:, :24, :]
    
    return pred_vertices, smpl_joints_3d, pred_camera


def map_smpl_to_mpii(joints_2d_orig, pred_vertices, pred_camera, centers, scales):
    """
    将SMPL的24个关节映射到MPII的16个关节
    
    Args:
        joints_2d_orig: [B, 24, 2] SMPL关节的2D坐标（原始图像坐标）
        pred_vertices: [B, 6890, 3] 预测的顶点
        pred_camera: [B, 3] 相机参数
        centers: [B, 2] 裁剪中心
        scales: [B, 1] 缩放因子
    
    Returns:
        joints_2d_mpii: [B, 16, 2] MPII关节的2D坐标
    """
    batch_size = joints_2d_orig.shape[0]
    joints_2d_mpii = np.zeros((batch_size, 16, 2))
    
    for b in range(batch_size):
        # 映射可以直接映射的关节
        for mpii_idx, smpl_idx in enumerate(SMPL_TO_MPII):
            if mpii_idx in [6, 7, 9]:  # pelvis, thorax, head top需要特殊处理
                continue
            joints_2d_mpii[b, mpii_idx] = joints_2d_orig[b, smpl_idx]
        
        # 计算pelvis（MPII 6）为right hip和left hip的平均
        r_hip = joints_2d_orig[b, 9]  # SMPL right hip
        l_hip = joints_2d_orig[b, 12]  # SMPL left hip
        joints_2d_mpii[b, 6] = (r_hip + l_hip) / 2.0
        
        # 计算thorax（MPII 7）为right shoulder和left shoulder的平均
        r_sho = joints_2d_orig[b, 2]  # SMPL right shoulder
        l_sho = joints_2d_orig[b, 5]  # SMPL left shoulder
        joints_2d_mpii[b, 7] = (r_sho + l_sho) / 2.0
        
        # 获取head top（MPII 9）从vertices
        head_vertex_3d = pred_vertices[b:b+1, HEAD_VERTEX_IDX:HEAD_VERTEX_IDX+1, :]
        head_vertex_2d_norm = projection(head_vertex_3d, pred_camera[b:b+1])[:, :, :2]
        head_vertex_2d_orig = convert_to_original_coords(
            head_vertex_2d_norm,
            centers[b:b+1],
            scales[b:b+1],
            res=(constants.IMG_RES, constants.IMG_RES)
        )
        joints_2d_mpii[b, 9] = head_vertex_2d_orig[0, 0]
    
    return joints_2d_mpii


# MPII关节连接关系和颜色（用于可视化）
MPII_SKELETON = [
    [0, 1], [1, 2], [2, 6], [3, 6], [3, 4], [4, 5],
    [6, 7], [7, 8], [8, 9], [7, 12], [12, 11], [11, 10],
    [7, 13], [13, 14], [14, 15],
]

MPII_COLORS = [
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0),
    (170, 255, 0), (85, 255, 0), (0, 255, 0), (0, 255, 85),
    (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
    (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255),
]


def visualize_keypoints(img, keypoints_2d, save_path, show_gt=None):
    """
    在图像上可视化2D关键点，同时显示预测和真实关键点
    
    Args:
        img: 原始图像 (H, W, 3) RGB格式
        keypoints_2d: [16, 2] MPII关键点坐标（预测，1-based）
        save_path: 保存路径
        show_gt: 可选，[16, 2] 真实关键点坐标（1-based）
    """
    vis_img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.shape[2] == 3 else img.copy()
    
    def to_0based(pt):
        """将1-based坐标转换为0-based（OpenCV使用）"""
        return (int(pt[0] - 1), int(pt[1] - 1))
    
    # 绘制真实关键点（绿色）
    if show_gt is not None:
        for connection in MPII_SKELETON:
            pt1, pt2 = show_gt[connection[0]], show_gt[connection[1]]
            if (pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0 and
                not (np.isnan(pt1[0]) or np.isnan(pt1[1]) or np.isnan(pt2[0]) or np.isnan(pt2[1]))):
                cv2.line(vis_img, to_0based(pt1), to_0based(pt2), (0, 200, 0), 2, cv2.LINE_AA)
        
        for pt in show_gt:
            if pt[0] > 0 and pt[1] > 0 and not (np.isnan(pt[0]) or np.isnan(pt[1])):
                pt_0b = to_0based(pt)
                cv2.circle(vis_img, pt_0b, 4, (0, 255, 0), -1)
                cv2.circle(vis_img, pt_0b, 4, (0, 150, 0), 1)
    
    # 绘制预测关键点（彩色）
    for connection in MPII_SKELETON:
        pt1, pt2 = keypoints_2d[connection[0]], keypoints_2d[connection[1]]
        if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
            color = tuple(map(int, (np.array(MPII_COLORS[connection[0]]) + 
                                   np.array(MPII_COLORS[connection[1]])) // 2))
            cv2.line(vis_img, to_0based(pt1), to_0based(pt2), color, 2, cv2.LINE_AA)
    
    for i, (pt, color) in enumerate(zip(keypoints_2d, MPII_COLORS)):
        if pt[0] > 0 and pt[1] > 0:
            pt_0b = to_0based(pt)
            cv2.circle(vis_img, pt_0b, 5, tuple(map(int, color)), -1)
            cv2.circle(vis_img, pt_0b, 5, (0, 0, 0), 1)
    
    # 添加图例
    if show_gt is not None:
        cv2.putText(vis_img, 'Pred (colored)', (10, 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(vis_img, (120, 15), 4, (255, 0, 0), -1)
        cv2.putText(vis_img, 'GT (green)', (10, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(vis_img, (120, 35), 4, (0, 255, 0), -1)
    
    cv2.imwrite(save_path, vis_img)
    return vis_img


def evaluate_mpii(args, model, smpl, dataset, device):
    """评估MPII数据集"""
    data_loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False
    )
    
    all_preds = []
    vis_data = [] if args.visualize else None
    
    print(f'开始评估MPII {args.subset}集，共{len(dataset)}个样本...')
    
    model.eval()
    with torch.no_grad():
        for step, batch in enumerate(tqdm(data_loader, desc='评估中')):
            images = batch['img'].to(device)
            centers = batch['center'].numpy()
            scales = batch['scale'].numpy()
            curr_batch_size = images.shape[0]
            
            # 模型推理
            preds_dict, _ = model(images)
            output = preds_dict['smpl_out'][-1]
            
            # 获取SMPL输出
            pred_vertices, smpl_joints_3d, pred_camera = get_smpl_output(output, smpl)
            
            # 获取2D关键点
            if 'kp_2d' in output:
                joints_2d_norm = output['kp_2d'][:, :, :2]
                if joints_2d_norm.shape[1] >= 24:
                    joints_2d_norm_smpl = joints_2d_norm[:, :24, :]
                else:
                    joints_2d_norm_smpl = projection(smpl_joints_3d, pred_camera)[:, :, :2]
            else:
                joints_2d_norm_smpl = projection(smpl_joints_3d, pred_camera)[:, :, :2]
            
            # 转换回原始图像坐标
            joints_2d_orig = convert_to_original_coords(
                joints_2d_norm_smpl, centers, scales, res=(constants.IMG_RES, constants.IMG_RES)
            )
            
            # 映射到MPII的16个关节
            joints_2d_mpii = map_smpl_to_mpii(
                joints_2d_orig, pred_vertices, pred_camera, centers, scales
            )
            
            # 存储预测结果
            all_preds.append(joints_2d_mpii)
            
            # 存储可视化数据
            if args.visualize:
                start_idx = step * args.batch_size
                for b in range(curr_batch_size):
                    vis_data.append({
                        'sample_idx': start_idx + b,
                        'pred_keypoints': joints_2d_mpii[b].copy(),
                    })
    
    # 合并所有预测结果
    all_preds = np.concatenate(all_preds, axis=0)
    print(f'预测完成，共{len(all_preds)}个样本')
    
    # 保存预测结果
    output_dir = args.output_dir
    if os.path.isfile(output_dir):
        output_dir = os.path.dirname(output_dir) or '.'
    os.makedirs(output_dir, exist_ok=True)
    
    preds_matlab = np.transpose(all_preds, (2, 1, 0))  # [2, 16, N]
    
    pred_file_h5 = os.path.join(output_dir, f'pred_{args.subset}.h5')
    if os.path.exists(pred_file_h5):
        os.remove(pred_file_h5)
    with h5py.File(pred_file_h5, 'w') as f:
        f.create_dataset('preds', data=preds_matlab)
    print(f'预测结果已保存到: {pred_file_h5}')
    
    pred_file_mat = os.path.join(output_dir, f'pred_{args.subset}.mat')
    scipy.io.savemat(pred_file_mat, {'preds': preds_matlab})
    print(f'预测结果已保存到: {pred_file_mat}')
    
    # 可视化
    if args.visualize and vis_data:
        print('\n开始可视化...')
        num_vis = min(10, len(vis_data))
        selected_indices = random.sample(range(len(vis_data)), num_vis)
        vis_dir = os.path.join(output_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
        
        # GT关键点存储在MATLAB文件中: /data/cyj/code/PyMAF/eval-mpii-pose-master/annot/mpii_human_pose_v1_u12_1.mat
        # 数据集已经加载了GT关键点，可以直接从sample中获取
        for i, vis_idx in enumerate(selected_indices):
            vis_item = vis_data[vis_idx]
            sample_idx = vis_item['sample_idx']
            pred_keypoints = vis_item['pred_keypoints']
            
            sample = dataset.valid_samples[sample_idx]
            img_idx = sample['img_idx']
            img_info = dataset.annolist[img_idx]
            img_name = img_info.image.name
            
            # 构建图像路径
            img_path = os.path.join(dataset.img_dir, img_name)
            if not os.path.exists(img_path):
                img_path = os.path.join(dataset.img_dir, 'images', img_name)
            if not os.path.exists(img_path):
                print(f'⚠️  警告: 找不到图像 {img_name}，跳过可视化')
                continue
            
            # 加载图像
            img = cv2.imread(img_path)
            if img is None:
                print(f'⚠️  警告: 无法加载图像 {img_path}，跳过可视化')
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # 从数据集中获取真实关键点（GT关键点存储在MATLAB文件中，数据集已经加载）
            # 重新加载样本以获取GT关键点
            sample_data = dataset[sample_idx]
            gt_keypoints = sample_data.get('gt_keypoints')
            if gt_keypoints is not None:
                gt_keypoints = gt_keypoints.copy()
                gt_keypoints[np.isnan(gt_keypoints)] = -1
            else:
                gt_keypoints = None
            
            # 可视化
            save_name = f'vis_{i+1:02d}_{os.path.splitext(img_name)[0]}.jpg'
            save_path = os.path.join(vis_dir, save_name)
            visualize_keypoints(img, pred_keypoints, save_path, show_gt=gt_keypoints)
            
            valid_gt = np.sum((gt_keypoints[:, 0] > 0) & (gt_keypoints[:, 1] > 0)) if gt_keypoints is not None else 0
            print(f'  样本 {i+1}: {valid_gt}/16 个有效真实关键点 -> {save_name}')
        
        print(f'可视化完成！共保存{num_vis}张图片到: {vis_dir}')
    
    return all_preds


def setup_config():
    """设置PyMAF配置项的默认值"""
    # PyMAF配置
    if not hasattr(cfg.MODEL.PyMAF, 'MAF_ON'):
        cfg.MODEL.PyMAF.MAF_ON = False
    if not hasattr(cfg.MODEL.PyMAF, 'N_ITER'):
        cfg.MODEL.PyMAF.N_ITER = 3
    if not hasattr(cfg.MODEL.PyMAF, 'AUX_SUPV_ON'):
        cfg.MODEL.PyMAF.AUX_SUPV_ON = True
    if not hasattr(cfg.MODEL.PyMAF, 'MLP_DIM'):
        cfg.MODEL.PyMAF.MLP_DIM = [256, 128, 64, 5]
    if not hasattr(cfg.MODEL.PyMAF, 'DP_HEATMAP_SIZE'):
        cfg.MODEL.PyMAF.DP_HEATMAP_SIZE = 56
    if not hasattr(cfg.MODEL.PyMAF, 'BACKBONE'):
        cfg.MODEL.PyMAF.BACKBONE = 'res50'
    
    # RES_MODEL配置
    if not hasattr(cfg, 'RES_MODEL'):
        cfg.RES_MODEL = CN(new_allowed=True)
    cfg.RES_MODEL.setdefault('DECONV_WITH_BIAS', False)
    cfg.RES_MODEL.setdefault('NUM_DECONV_LAYERS', 3)
    cfg.RES_MODEL.setdefault('NUM_DECONV_FILTERS', [256, 256, 256])
    cfg.RES_MODEL.setdefault('NUM_DECONV_KERNELS', [4, 4, 4])
    
    # POSE_RES_MODEL配置
    if not hasattr(cfg, 'POSE_RES_MODEL'):
        cfg.POSE_RES_MODEL = CN(new_allowed=True)
    cfg.POSE_RES_MODEL.setdefault('INIT_WEIGHTS', True)
    cfg.POSE_RES_MODEL.setdefault('NAME', 'pose_resnet')
    cfg.POSE_RES_MODEL.setdefault('PRETR_SET', 'imagenet')
    cfg.POSE_RES_MODEL.setdefault('PRETRAINED_IM', '')
    cfg.POSE_RES_MODEL.setdefault('PRETRAINED_COCO', '')
    
    if not hasattr(cfg.POSE_RES_MODEL, 'EXTRA'):
        cfg.POSE_RES_MODEL.EXTRA = CN(new_allowed=True)
    cfg.POSE_RES_MODEL.EXTRA.setdefault('TARGET_TYPE', 'gaussian')
    cfg.POSE_RES_MODEL.EXTRA.setdefault('HEATMAP_SIZE', [48, 64])
    cfg.POSE_RES_MODEL.EXTRA.setdefault('SIGMA', 2)
    cfg.POSE_RES_MODEL.EXTRA.setdefault('FINAL_CONV_KERNEL', 1)
    cfg.POSE_RES_MODEL.EXTRA.setdefault('DECONV_WITH_BIAS', False)
    cfg.POSE_RES_MODEL.EXTRA.setdefault('NUM_DECONV_LAYERS', 3)
    cfg.POSE_RES_MODEL.EXTRA.setdefault('NUM_DECONV_FILTERS', [256, 256, 256])
    cfg.POSE_RES_MODEL.EXTRA.setdefault('NUM_DECONV_KERNELS', [4, 4, 4])
    cfg.POSE_RES_MODEL.EXTRA.setdefault('NUM_LAYERS', 50)


def main():
    parser = argparse.ArgumentParser(description='PyMAF MPII测试脚本')
    parser.add_argument('--checkpoint', type=str, default=None, help='模型检查点路径')
    parser.add_argument('--regressor', type=str, default='pymaf_net', choices=['pymaf_net'])
    parser.add_argument('--subset', type=str, default='val', choices=['train', 'val', 'test'])
    parser.add_argument('--eval_dir', type=str, default=None, help='eval-mpii-pose-master目录路径')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--output_dir', type=str, default='./output/mpii')
    parser.add_argument('--output', type=str, default=None, help='输出目录（--output_dir的别名）')
    parser.add_argument('--visualize', action='store_true', help='是否进行可视化（随机选择10张图片）')
    parser.add_argument('--misc', nargs='*', default=None)
    
    args = parser.parse_args()
    
    if args.output is not None:
        args.output_dir = args.output
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    # 设置配置
    setup_config()
    
    # 加载模型
    print('加载PyMAF模型...')
    model = pymaf_net(path_config.SMPL_MEAN_PARAMS, pretrained=True).to(device)
    
    if args.checkpoint is not None:
        print(f'加载检查点: {args.checkpoint}')
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint.get('model', checkpoint), strict=True)
    
    # 加载SMPL模型
    print('加载SMPL模型...')
    smpl = SMPL(path_config.SMPL_MODEL_DIR, batch_size=args.batch_size, create_transl=False).to(device)
    
    # 创建数据集
    print(f'创建MPII {args.subset}数据集...')
    dataset = MPIIDataset(options=args, subset=args.subset, eval_dir=args.eval_dir)
    
    # 评估
    print('开始评估...')
    evaluate_mpii(args, model, smpl, dataset, device)
    print('评估完成！')


if __name__ == '__main__':
    main()

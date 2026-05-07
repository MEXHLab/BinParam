"""
Python版本的MPII评估脚本
不需要MATLAB或Octave，可以直接运行

使用方法:
python eval_mpii_python.py --pred_file preds/pred_val.h5 --subset val
"""

import os
import sys
import argparse
import h5py
import scipy.io
import numpy as np
from scipy import integrate
import matplotlib.pyplot as plt


def load_matlab_struct(mat_file, struct_name):
    """加载MATLAB结构体文件"""
    mat_data = scipy.io.loadmat(mat_file, struct_as_record=False, squeeze_me=True)
    return mat_data[struct_name]


def load_predictions(pred_file):
    """加载预测结果文件"""
    if pred_file.endswith('.h5'):
        with h5py.File(pred_file, 'r') as f:
            preds = f['preds'][:]
    elif pred_file.endswith('.mat'):
        mat_data = scipy.io.loadmat(pred_file)
        preds = mat_data['preds']
    else:
        raise ValueError(f'不支持的文件格式: {pred_file}')
    
    # 转换为 [N, 16, 2] 格式
    if preds.shape[0] == 2:
        preds = np.transpose(preds, (2, 1, 0))  # [2, 16, N] -> [N, 16, 2]
    
    return preds


def get_head_size(rect):
    """计算头部大小"""
    SC_BIAS = 0.6  # 0.8 * 0.75
    
    # 处理字典格式或对象格式
    if isinstance(rect, dict):
        x1 = rect.get('x1', None)
        x2 = rect.get('x2', None)
        y1 = rect.get('y1', None)
        y2 = rect.get('y2', None)
    else:
        x1 = rect.x1 if hasattr(rect, 'x1') else None
        x2 = rect.x2 if hasattr(rect, 'x2') else None
        y1 = rect.y1 if hasattr(rect, 'y1') else None
        y2 = rect.y2 if hasattr(rect, 'y2') else None
    
    if x1 is not None and x2 is not None and y1 is not None and y2 is not None:
        head_size = SC_BIAS * np.linalg.norm([float(x2) - float(x1), float(y2) - float(y1)])
    else:
        # 如果没有头部标注，使用默认值
        head_size = 1.0
    return head_size


def annolist2matrix(annolist):
    """将annolist转换为矩阵格式 [2, 14, N]"""
    n_joints = 14
    n_samples = len(annolist)
    joints = np.full((2, n_joints, n_samples), np.nan)
    n_missing = 0
    
    for imgidx in range(n_samples):
        points_all = np.full((16, 2), np.nan)
        
        # 处理字典格式或对象格式
        if isinstance(annolist[imgidx], dict):
            annorect = annolist[imgidx].get('annorect', None)
        else:
            annorect = annolist[imgidx].annorect if hasattr(annolist[imgidx], 'annorect') else None
        
        if annorect is not None:
            # 处理annopoints
            if isinstance(annorect, dict):
                annopoints = annorect.get('annopoints', None)
            else:
                annopoints = annorect.annopoints if hasattr(annorect, 'annopoints') else None
            
            if annopoints is not None:
                # 处理point
                if isinstance(annopoints, dict):
                    points = annopoints.get('point', None)
                else:
                    points = annopoints.point if hasattr(annopoints, 'point') else None
                
                if points is not None:
                    # 处理points（可能是数组或单个对象）
                    if isinstance(points, np.ndarray):
                        points_list = points
                    elif isinstance(points, (list, tuple)):
                        points_list = points
                    else:
                        points_list = [points]
                    
                    for p in points_list:
                        # 处理字典或对象格式的point
                        if isinstance(p, dict):
                            joint_id = int(p.get('id', -1))
                            x = float(p.get('x', np.nan))
                            y = float(p.get('y', np.nan))
                        else:
                            if hasattr(p, 'id') and hasattr(p, 'x') and hasattr(p, 'y'):
                                joint_id = int(p.id)
                                x = float(p.x)
                                y = float(p.y)
                            else:
                                continue
                        
                        if 0 <= joint_id < 16 and not (np.isnan(x) or np.isnan(y)):
                            points_all[joint_id, 0] = x
                            points_all[joint_id, 1] = y
        else:
            n_missing += 1
        
        # MPII的14个关节映射: [0:6] -> 下体, [10:16] -> 上体, [8:10] -> 头部
        joints[:, 0:6, imgidx] = points_all[0:6, :].T  # 下体
        joints[:, 6:12, imgidx] = points_all[10:16, :].T  # 上体
        joints[:, 12:14, imgidx] = points_all[8:10, :].T  # 头部
    
    print(f'# missing poses: {n_missing}')
    return joints


def get_head_size_all(annolist):
    """获取所有样本的头部大小"""
    head_sizes = np.full(len(annolist), np.nan)
    for imgidx in range(len(annolist)):
        # 处理字典格式或对象格式
        if isinstance(annolist[imgidx], dict):
            rect = annolist[imgidx].get('annorect', None)
        else:
            rect = annolist[imgidx].annorect if hasattr(annolist[imgidx], 'annorect') else None
        
        if rect is not None:
            head_sizes[imgidx] = get_head_size(rect)
        else:
            head_sizes[imgidx] = 1.0  # 默认值
    return head_sizes


def get_dist_pckh(pred, gt, ref_dist):
    """计算PCKh距离"""
    assert pred.shape == gt.shape, f'预测和GT形状不匹配: {pred.shape} vs {gt.shape}'
    assert len(ref_dist) == pred.shape[2], f'参考距离数量不匹配: {len(ref_dist)} vs {pred.shape[2]}'
    
    dist = np.full((1, pred.shape[1], pred.shape[2]), np.nan)
    
    for imgidx in range(pred.shape[2]):
        # 计算欧氏距离并除以头部大小
        diff = pred[:, :, imgidx] - gt[:, :, imgidx]
        euclidean_dist = np.sqrt(np.sum(diff ** 2, axis=0))
        dist[0, :, imgidx] = euclidean_dist / ref_dist[imgidx]
    
    return dist


def compute_pck(dist, range_vals):
    """计算PCK指标"""
    n_thresholds = len(range_vals)
    n_joints = dist.shape[1]
    pck = np.zeros((n_thresholds, n_joints + 2))
    
    # 计算每个关节的PCK
    for jidx in range(n_joints):
        for k in range(n_thresholds):
            d = dist[0, jidx, :]
            valid = ~np.isnan(d)
            if np.any(valid):
                pck[k, jidx] = 100.0 * np.mean(d[valid] <= range_vals[k])
    
    # 计算上体平均PCK (关节7-12，对应索引6-11)
    for k in range(n_thresholds):
        d = dist[0, 6:12, :].flatten()
        valid = ~np.isnan(d)
        if np.any(valid):
            pck[k, -2] = 100.0 * np.mean(d[valid] <= range_vals[k])
    
    # 计算全身平均PCK
    for k in range(n_thresholds):
        d = dist[0, :, :].flatten()
        valid = ~np.isnan(d)
        if np.any(valid):
            pck[k, -1] = 100.0 * np.mean(d[valid] <= range_vals[k])
    
    return pck


def area_under_curve(x_pts, y_pts):
    """计算曲线下面积（AUC）"""
    if len(x_pts) < 2:
        return np.nan
    
    # 去除重复点
    unique_indices = np.unique(x_pts, return_index=True)[1]
    x_unique = x_pts[unique_indices]
    y_unique = y_pts[unique_indices]
    
    # 排序
    sort_idx = np.argsort(x_unique)
    x_sorted = x_unique[sort_idx]
    y_sorted = y_unique[sort_idx]
    
    # 使用梯形法则计算AUC
    auc = np.trapz(y_sorted, x_sorted)
    return auc


def convert_pred_to_gt_format(preds, annolist_subset_flat):
    """将预测结果转换为GT格式"""
    # 这里需要根据实际的annolist结构来转换
    # 简化版本：直接使用预测结果
    pred_gt_format = np.full((2, 14, len(annolist_subset_flat)), np.nan)
    
    # MPII的16个关键点映射到14个关节
    # 预测是16个关键点，需要映射到14个
    joint_mapping = [0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 8, 9]  # 16->14映射
    
    for idx in range(len(preds)):
        if idx < len(annolist_subset_flat):
            # preds是[N, 16, 2]格式
            pred_16 = preds[idx]  # [16, 2]
            pred_14 = pred_16[joint_mapping, :]  # [14, 2]
            pred_gt_format[:, :, idx] = pred_14.T  # [2, 14]
    
    return pred_gt_format


def main():
    parser = argparse.ArgumentParser(description='Python版本的MPII评估脚本')
    parser.add_argument('--pred_file', type=str, required=True,
                        help='预测结果文件路径 (.h5 或 .mat)')
    parser.add_argument('--subset', type=str, default='val', choices=['train', 'val', 'test'],
                        help='数据集子集')
    parser.add_argument('--eval_dir', type=str, default=None,
                        help='eval-mpii-pose-master目录路径（默认：当前目录）')
    parser.add_argument('--model_name', type=str, default='PyMAF',
                        help='模型名称（用于输出）')
    
    args = parser.parse_args()
    
    # 设置eval目录
    if args.eval_dir is None:
        eval_dir = os.path.dirname(os.path.abspath(__file__))
    else:
        eval_dir = args.eval_dir
    
    print(f'# MPII single-person pose evaluation script (Python)')
    print(f'Evaluating: {args.model_name}')
    print(f'Subset: {args.subset}')
    print(f'Prediction file: {args.pred_file}')
    
    # 加载标注文件
    mat_file = os.path.join(eval_dir, 'annot', 'mpii_human_pose_v1_u12_1.mat')
    if not os.path.exists(mat_file):
        raise FileNotFoundError(f'找不到标注文件: {mat_file}')
    
    print(f'加载标注文件: {mat_file}')
    RELEASE = load_matlab_struct(mat_file, 'RELEASE')
    annolist = RELEASE.annolist
    
    # 加载子集索引
    if args.subset == 'train':
        subset_file = os.path.join(eval_dir, 'annot', 'train.h5')
    elif args.subset in ['val', 'valid']:
        subset_file = os.path.join(eval_dir, 'annot', 'valid.h5')
    elif args.subset == 'test':
        subset_file = os.path.join(eval_dir, 'annot', 'test.h5')
    else:
        raise ValueError(f'未知的子集: {args.subset}')
    
    if not os.path.exists(subset_file):
        raise FileNotFoundError(f'找不到子集文件: {subset_file}')
    
    print(f'加载子集索引: {subset_file}')
    with h5py.File(subset_file, 'r') as f:
        subset_indices = f['index'][:] + 1  # MATLAB索引从1开始
        subset_persons = f['person'][:] + 1
    
    # 构建annolist子集
    annolist_subset = [annolist[int(idx) - 1] for idx in subset_indices]
    
    # 构建扁平化的annolist（只包含有效样本）
    annolist_subset_flat = []
    for imgidx, person_idx in enumerate(subset_persons):
        img_info = annolist_subset[imgidx]
        
        # 获取annorect
        if isinstance(img_info, dict):
            annorect = img_info.get('annorect', None)
            img_name = img_info.get('image', {}).get('name', '') if isinstance(img_info.get('image'), dict) else (img_info.get('image').name if hasattr(img_info.get('image'), 'name') else '')
        else:
            annorect = img_info.annorect if hasattr(img_info, 'annorect') else None
            img_name = img_info.image.name if hasattr(img_info, 'image') and hasattr(img_info.image, 'name') else ''
        
        if annorect is not None:
            # 处理annorect（可能是数组或单个对象）
            if isinstance(annorect, np.ndarray) and len(annorect) > 0:
                person_idx_py = int(person_idx) - 1
                if person_idx_py < len(annorect):
                    rect = annorect[person_idx_py]
                    # 检查objpos
                    if isinstance(rect, dict):
                        objpos = rect.get('objpos', None)
                    else:
                        objpos = rect.objpos if hasattr(rect, 'objpos') else None
                    
                    if objpos is not None:
                        annolist_subset_flat.append({
                            'image': {'name': img_name},
                            'annorect': rect
                        })
            elif not isinstance(annorect, np.ndarray):
                # 单个annorect对象
                if int(person_idx) == 1:  # 第一个person
                    rect = annorect
                    if isinstance(rect, dict):
                        objpos = rect.get('objpos', None)
                    else:
                        objpos = rect.objpos if hasattr(rect, 'objpos') else None
                    
                    if objpos is not None:
                        annolist_subset_flat.append({
                            'image': {'name': img_name},
                            'annorect': rect
                        })
    
    print(f'有效样本数: {len(annolist_subset_flat)}')
    
    # 加载预测结果
    if not os.path.exists(args.pred_file):
        # 尝试相对路径
        pred_file = os.path.join(eval_dir, args.pred_file)
        if not os.path.exists(pred_file):
            raise FileNotFoundError(f'找不到预测文件: {args.pred_file}')
    else:
        pred_file = args.pred_file
    
    print(f'加载预测结果: {pred_file}')
    preds = load_predictions(pred_file)
    print(f'预测结果形状: {preds.shape}')
    
    # 检查样本数量
    if len(preds) != len(annolist_subset_flat):
        print(f'警告: 预测样本数 ({len(preds)}) 与GT样本数 ({len(annolist_subset_flat)}) 不匹配')
        
        # 如果预测结果数量更多，可能是包含了训练集+验证集
        # 需要根据valid.h5中的索引来筛选
        if len(preds) > len(annolist_subset_flat):
            print(f'尝试根据子集索引筛选预测结果...')
            # 注意：这里假设预测结果的顺序与原始annolist的顺序一致
            # 需要根据subset_indices来筛选
            # 但由于annolist_subset_flat已经过滤了有效样本，我们需要重新构建映射
            print(f'注意: 预测结果可能包含多个子集的数据')
            print(f'建议: 确保预测结果只包含 {args.subset} 集的数据')
            
            # 如果预测结果正好是验证集的数量（2958可能是train+val的总数）
            # 我们需要找到验证集对应的索引范围
            # 简化处理：如果数量不匹配，只使用前N个样本
            min_len = min(len(preds), len(annolist_subset_flat))
            preds = preds[:min_len]
            annolist_subset_flat = annolist_subset_flat[:min_len]
            print(f'使用前 {min_len} 个样本进行评估（可能不准确）')
        else:
            # 预测结果数量少于GT，直接截断
            min_len = len(preds)
            annolist_subset_flat = annolist_subset_flat[:min_len]
            print(f'使用前 {min_len} 个GT样本进行评估')
    else:
        print(f'样本数量匹配: {len(preds)} 个样本')
    
    # 转换为GT格式
    # 注意：这里需要根据实际的预测格式来调整
    # 假设preds是[N, 16, 2]格式，需要转换为[2, 14, N]格式
    print('转换预测结果格式...')
    # 简化处理：直接使用前14个关节
    pred_gt_format = np.full((2, 14, len(preds)), np.nan)
    for idx in range(len(preds)):
        pred_16 = preds[idx]  # [16, 2]
        # MPII的14个关节映射（从16个关键点中选择）
        # 0-5: 下体, 10-15: 上体, 8-9: 头部
        pred_14 = np.vstack([
            pred_16[0:6, :],   # 下体6个关节
            pred_16[10:16, :], # 上体6个关节
            pred_16[8:10, :]   # 头部2个关节
        ])  # [14, 2]
        pred_gt_format[:, :, idx] = pred_14.T  # [2, 14]
    
    # 获取GT
    print('提取ground truth...')
    gt = annolist2matrix(annolist_subset_flat)
    head_size = get_head_size_all(annolist_subset_flat)
    
    # 计算距离
    print('计算PCKh距离...')
    dist = get_dist_pckh(pred_gt_format, gt, head_size)
    
    # 计算PCK
    print('计算PCK指标...')
    range_vals = np.arange(0, 0.51, 0.01)
    pck = compute_pck(dist, range_vals)
    
    # 计算AUC
    pck_total = pck[:, -1]  # 全身平均PCK
    auc = area_under_curve(range_vals, pck_total / 100.0)  # 归一化到[0,1]
    
    print(f'\n{args.model_name}, AUC: {auc*100:.1f}')
    print(f'\nPCKh@0.5 (全身平均): {pck[-1, -1]:.2f}%')
    
    # 打印各关节的PCKh@0.5
    joint_names = ['right ankle', 'right knee', 'right hip', 'left hip', 'left knee', 'left ankle',
                   'right wrist', 'right elbow', 'right shoulder', 'left shoulder', 'left elbow', 'left wrist',
                   'neck', 'top head', 'upper body', 'full body']
    print('\n各关节PCKh@0.5:')
    for i, name in enumerate(joint_names):
        if i < 14:
            print(f'  {name:20s}: {pck[-1, i]:6.2f}%')
        elif i == 14:
            print(f'  {name:20s}: {pck[-1, -2]:6.2f}%')
        else:
            print(f'  {name:20s}: {pck[-1, -1]:6.2f}%')
    
    print('\nDone.')


if __name__ == '__main__':
    main()


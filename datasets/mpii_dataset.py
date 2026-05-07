"""
MPII数据集加载器，直接从MATLAB文件读取数据
"""

import os
import cv2
import torch
import h5py
import scipy.io
import numpy as np
from torch.utils.data import Dataset
from torchvision.transforms import Normalize

from core import constants, path_config
from utils.imutils import crop, transform


class MPIIDataset(Dataset):
    """
    直接从MATLAB文件加载MPII数据集
    """
    
    def __init__(self, options, subset='val', eval_dir=None):
        """
        Args:
            options: 命令行参数
            subset: 'train', 'val', 或 'test'
            eval_dir: eval-mpii-pose-master目录路径
        """
        super().__init__()
        self.subset = subset
        self.options = options
        self.normalize_img = Normalize(mean=constants.IMG_NORM_MEAN, std=constants.IMG_NORM_STD)
        
        # 设置eval目录路径
        if eval_dir is None:
            # 默认使用eval-mpii-pose-master目录
            self.eval_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'eval-mpii-pose-master')
        else:
            self.eval_dir = eval_dir
        
        # MPII图像目录
        self.img_dir = path_config.DATASET_FOLDERS.get('mpii', '/data/cyj/code/PyMAFX/data/dataset/human/mpii/mpii_human_pose_v1')
        
        # 加载MATLAB文件
        mat_file = os.path.join(self.eval_dir, 'annot', 'mpii_human_pose_v1_u12_1.mat')
        if not os.path.exists(mat_file):
            raise FileNotFoundError(f'找不到MPII标注文件: {mat_file}')
        
        print(f'加载MPII标注文件: {mat_file}')
        # 加载MATLAB文件，注意处理结构体
        mat_data = scipy.io.loadmat(mat_file, struct_as_record=False, squeeze_me=True)
        self.RELEASE = mat_data['RELEASE']
        
        # 处理annolist（可能是numpy数组或列表）
        if hasattr(self.RELEASE, 'annolist'):
            self.annolist = self.RELEASE.annolist
        else:
            # 如果annolist是字典，尝试获取
            if isinstance(self.RELEASE, dict) and 'annolist' in self.RELEASE:
                self.annolist = self.RELEASE['annolist']
            else:
                raise ValueError('无法找到annolist')
        
        # 加载子集索引
        if subset == 'train':
            subset_file = os.path.join(self.eval_dir, 'annot', 'train.h5')
        elif subset == 'val' or subset == 'valid':
            subset_file = os.path.join(self.eval_dir, 'annot', 'valid.h5')
        elif subset == 'test':
            subset_file = os.path.join(self.eval_dir, 'annot', 'test.h5')
        else:
            raise ValueError(f'未知的子集: {subset}')
        
        if not os.path.exists(subset_file):
            raise FileNotFoundError(f'找不到子集文件: {subset_file}')
        
        print(f'加载子集索引: {subset_file}')
        with h5py.File(subset_file, 'r') as f:
            self.subset_indices = f['index'][:] + 1  # MATLAB索引从1开始
            self.subset_persons = f['person'][:] + 1
        
        # 构建有效样本列表
        self.valid_samples = []
        for i, (img_idx, person_idx) in enumerate(zip(self.subset_indices, self.subset_persons)):
            try:
                # MATLAB索引从1开始，Python从0开始
                img_idx_py = int(img_idx) - 1
                person_idx_py = int(person_idx) - 1
                
                if 0 <= img_idx_py < len(self.annolist):
                    img_info = self.annolist[img_idx_py]
                    
                    # 获取annorect
                    if hasattr(img_info, 'annorect'):
                        annorect = img_info.annorect
                    else:
                        continue
                    
                    # 处理annorect（可能是数组或单个对象）
                    if isinstance(annorect, np.ndarray):
                        if len(annorect) > 0 and person_idx_py < len(annorect):
                            rect = annorect[person_idx_py]
                        else:
                            continue
                    else:
                        # 单个annorect对象
                        if person_idx_py == 0:
                            rect = annorect
                        else:
                            continue
                    
                    # 检查是否有objpos（人物中心）
                    if hasattr(rect, 'objpos') and rect.objpos is not None:
                        objpos = rect.objpos
                        # 检查objpos是否有x和y属性
                        if hasattr(objpos, 'x') and hasattr(objpos, 'y'):
                            x = objpos.x
                            y = objpos.y
                            # 检查x和y是否有效（不是NaN或空）
                            if (isinstance(x, (int, float, np.number)) and 
                                isinstance(y, (int, float, np.number)) and
                                not (np.isnan(x) or np.isnan(y))):
                                self.valid_samples.append({
                                    'img_idx': img_idx_py,
                                    'person_idx': person_idx_py,
                                    'sample_idx': i
                                })
            except Exception as e:
                # 跳过有问题的样本
                continue
        
        print(f'MPII {subset}集: 共{len(self.valid_samples)}个有效样本')
    
    def __len__(self):
        return len(self.valid_samples)
    
    def __getitem__(self, idx):
        sample = self.valid_samples[idx]
        img_idx = sample['img_idx']
        person_idx = sample['person_idx']
        
        # 获取图像信息
        img_info = self.annolist[img_idx]
        img_name = img_info.image.name
        
        # 加载图像
        img_path = os.path.join(self.img_dir, img_name)
        if not os.path.exists(img_path):
            # 尝试其他可能的路径
            img_path = os.path.join(self.img_dir, 'images', img_name)
            if not os.path.exists(img_path):
                # 尝试更多可能的路径
                possible_paths = [
                    os.path.join(self.img_dir, 'images', img_name),
                    os.path.join(self.img_dir, img_name),
                    os.path.join('/data/cyj/code/PyMAFX/data/dataset/human/mpii/mpii_human_pose_v1', img_name),
                ]
                img_path = None
                for path in possible_paths:
                    if os.path.exists(path):
                        img_path = path
                        break
                
                if img_path is None:
                    raise FileNotFoundError(f'找不到图像: {img_name}，已尝试路径: {possible_paths}')
        
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        orig_shape = img.shape[:2]
        
        # 获取标注信息
        if hasattr(img_info, 'annorect'):
            annorect = img_info.annorect
        else:
            annorect = None
        
        if annorect is not None:
            if isinstance(annorect, np.ndarray) and len(annorect) > person_idx:
                rect = annorect[person_idx]
            elif not isinstance(annorect, np.ndarray):
                rect = annorect
            else:
                rect = None
        else:
            rect = None
        
        # 获取人物中心点和缩放
        if rect is not None and hasattr(rect, 'objpos') and rect.objpos is not None:
            objpos = rect.objpos
            if hasattr(objpos, 'x') and hasattr(objpos, 'y'):
                center = np.array([float(objpos.x), float(objpos.y)], dtype=np.float32)
            else:
                center = np.array([orig_shape[1] / 2.0, orig_shape[0] / 2.0], dtype=np.float32)
        else:
            # 如果没有objpos，使用图像中心
            center = np.array([orig_shape[1] / 2.0, orig_shape[0] / 2.0], dtype=np.float32)
        
        # 获取scale（如果有）
        # MPII数据集中的scale通常是person_height/200.0
        if rect is not None and hasattr(rect, 'scale') and rect.scale is not None:
            try:
                scale = float(rect.scale)
                # 确保scale是合理的值（通常在0.5到10之间）
                if scale < 0.1 or scale > 20.0:
                    print(f'警告: scale值异常 ({scale})，使用默认值')
                    scale = 200.0 / 200.0
            except:
                scale = 200.0 / 200.0
        else:
            # 默认scale（如果无法获取，使用1.0，表示200像素高的人）
            scale = 200.0 / 200.0  # 200是MPII的标准像素值
        
        # 裁剪和调整图像大小
        img_crop = crop(img, center, scale, [224, 224])
        img_crop = img_crop.astype(np.float32) / 255.0
        
        # 转换为tensor并归一化
        img_tensor = torch.from_numpy(img_crop).permute(2, 0, 1)  # [H, W, C] -> [C, H, W]
        img_tensor = self.normalize_img(img_tensor)
        
        # 提取GT关键点（如果可用）
        gt_keypoints = None
        if hasattr(rect, 'annopoints') and rect.annopoints is not None:
            if hasattr(rect.annopoints, 'point') and rect.annopoints.point is not None:
                points = rect.annopoints.point
                # 处理points（可能是数组或单个对象）
                if isinstance(points, np.ndarray):
                    points_list = points
                elif isinstance(points, (list, tuple)):
                    points_list = points
                else:
                    points_list = [points]
                
                gt_keypoints = np.full((16, 2), np.nan)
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
                        gt_keypoints[joint_id, 0] = x
                        gt_keypoints[joint_id, 1] = y
        
        return {
            'img': img_tensor,
            'imgname': img_path,
            'center': center,
            'scale': np.array([scale], dtype=np.float32),
            'orig_shape': orig_shape,
            'img_idx': img_idx,
            'person_idx': person_idx,
            'gt_keypoints': gt_keypoints,  # [16, 2] 或 None
        }


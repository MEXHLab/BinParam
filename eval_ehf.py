import os
import os.path as osp
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import cv2

from core.cfgs import parse_args
from core import path_config
from models import pymaf_net, hmr, SMPL
# 注意：thop的hook函数在get_custom_hooks_map()中动态导入，避免全局依赖

def _imread_rgb(path):
    img = Image.open(path).convert('RGB')
    return img


def _build_transform(img_res=224):
    # 延迟导入，避免全局依赖
    import torchvision.transforms as T
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    return T.Compose([
        T.Resize((img_res, img_res)),
        T.ToTensor(),
        T.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])


class EHFDataset(Dataset):
    """最小化的 EHF 评测数据集读取器。
    期望目录结构：
      ehf_root/
        data/
          EHF.json           # COCO风格注释，包含 file_name 与 body_bbox 等
          <images and meshes>

    每个样本提供：
      - 图像 tensor (3xH'xW')
      - GT 网格顶点 (SMPL-X, Vx3)，从与图像同名前缀的 *_align.ply 中读取
    """

    def __init__(self, ehf_root, img_res=224):
        self.ehf_root = ehf_root
        # 兼容两种目录结构：ehf_root/EHF.json 或 ehf_root/data/EHF.json
        cand1 = osp.join(ehf_root, 'EHF.json')
        cand2 = osp.join(ehf_root, 'data', 'EHF.json')
        if osp.exists(cand1):
            self.data_root = ehf_root
            self.ann_path = cand1
        elif osp.exists(cand2):
            self.data_root = osp.join(ehf_root, 'data')
            self.ann_path = cand2
        else:
            raise FileNotFoundError(f"未找到 EHF.json，检查路径: {cand1} 或 {cand2}")
        with open(self.ann_path, 'r') as f:
            self.coco = json.load(f)
        # 构建 image_id -> file_name/size
        self.image_dict = {img['id']: img for img in self.coco['images']}
        self.anns = self.coco['annotations']
        self.transform = _build_transform(img_res)

    def __len__(self):
        return len(self.anns)

    def _load_ply_vertices(self, ply_path):
        # 简易PLY读取：假设为ascii/二进制的标准顶点格式，优先用opencv/自写不便，使用trimesh更简单
        try:
            import trimesh
            mesh = trimesh.load(ply_path, process=False)
            verts = np.asarray(mesh.vertices, dtype=np.float32)
            return verts
        except Exception as e:
            raise RuntimeError(f"读取PLY失败: {ply_path}, {e}")

    def __getitem__(self, idx):
        ann = self.anns[idx]
        img_info = self.image_dict[ann['image_id']]
        img_path = osp.join(self.data_root, img_info['file_name'])
        # GT mesh 路径：与HumanX/EHF约定一致：<prefix>_align.ply
        mesh_gt_path = osp.join(self.data_root, img_info['file_name'].split('_')[0] + '_align.ply')

        img = _imread_rgb(img_path)
        img_t = self.transform(img)

        mesh_gt = self._load_ply_vertices(mesh_gt_path)

        # 相机旋转矩阵，参考原 EHF 评测实现
        cam_rvec = np.array([-2.98747896, 0.01172457, -0.05704687], dtype=np.float32)
        R, _ = cv2.Rodrigues(cam_rvec)

        sample = {
            'img': img_t,
            'imgname': img_path,
            'mesh_gt_smplx': mesh_gt.astype(np.float32),
            'cam_R': R.astype(np.float32),
        }
        return sample


def rigid_align(src_np, dst_np):
    """Procrustes对齐: 返回对齐后的 src。
    src_np, dst_np: (N,3) numpy
    """
    src = src_np.astype(np.float64)
    dst = dst_np.astype(np.float64)
    src_mean = src.mean(axis=0, keepdims=True)
    dst_mean = dst.mean(axis=0, keepdims=True)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    H = src_c.T @ dst_c
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    s = np.trace(R @ H) / (np.linalg.norm(src_c) ** 2 + 1e-9)
    aligned = s * (src_c @ R.T) + dst_mean
    return aligned.astype(np.float32)


def compute_vertex_errors(pred_vertices, gt_vertices):
    """返回 (mpvpe, pa_mpvpe)，单位: 毫米
    输入/输出: numpy, 形状 (V,3)
    """
    assert pred_vertices.shape == gt_vertices.shape
    diff = pred_vertices - gt_vertices
    mpvpe = np.sqrt((diff * diff).sum(axis=1)).mean() * 1000.0
    pred_pa = rigid_align(pred_vertices, gt_vertices)
    diff_pa = pred_pa - gt_vertices
    pa_mpvpe = np.sqrt((diff_pa * diff_pa).sum(axis=1)).mean() * 1000.0
    return mpvpe, pa_mpvpe


def load_smplx_smpl_converter(module_path, func_name):
    """动态加载 SMPL↔SMPL-X 转换函数。
    module_path: Python模块路径(可为文件路径 .py 或模块名)
    func_name: 函数名，比如 'smpl_to_smplx' 或 'smplx_to_smpl'
    返回: 可调用对象 f(verts) -> verts_converted
    """
    import importlib.util
    if module_path.endswith('.py') and osp.exists(module_path):
        spec = importlib.util.spec_from_file_location('smplx_smpl_converter', module_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore
    else:
        mod = __import__(module_path, fromlist=['*'])
    assert hasattr(mod, func_name), f"在模块 {module_path} 中未找到函数 {func_name}"
    return getattr(mod, func_name)
def make_scaled_hook(base_hook):
    """包装原始hook，在计算完后按要求缩放ops与params"""
    def scaled_hook(m, x, y):
        base_hook(m, x, y)  # 先执行THOP原始逻辑
        
        if hasattr(m, "__thop__"):
            if "total_ops" in m.__thop__:
                m.__thop__["total_ops"] /= 64.0
            if "total_params" in m.__thop__:
                m.__thop__["total_params"] /= 32.0
    return scaled_hook


def get_custom_hooks_map():
    """
    创建针对Conv层和Linear层的hook映射
    
    thop的custom_ops是基于层的类型（class）来匹配的，不是基于名称：
    - 如果自定义层继承自标准层（如BiLinear继承自nn.Linear），会被父类的hook自动捕获
    - 如果自定义层不继承自标准层（如HardBinaryConv继承自nn.Module），需要手动注册
    
    返回:
        custom_hooks_map: dict，类型到hook函数的映射
    """
    from thop.vision.basic_hooks import count_convNd, count_linear, count_convtranspose2d
    
    custom_hooks_map = {
        # 标准层（会自动识别继承自这些类的自定义层）
        HardBinaryConv: make_scaled_hook(count_convNd),
        HardBinaryConvTranspose2d: make_scaled_hook(count_convtranspose2d),
        BiLinear: make_scaled_hook(count_linear),
    }
    
    # 尝试导入PyMAF的自定义层并注册（如果存在）
    try:
        # HardBinaryConv: 继承自nn.Module，但实际是Conv2d操作
        from models.bi_pose_resnet import HardBinaryConv
        if hasattr(HardBinaryConv, 'in_channels') and hasattr(HardBinaryConv, 'out_channels'):
            # 使用Conv2d的hook（因为HardBinaryConv内部使用F.conv2d）
            custom_hooks_map[HardBinaryConv] = make_scaled_hook(count_convNd)
    except (ImportError, AttributeError):
        pass
    
    try:
        # HardBinaryConvTranspose2d: 继承自nn.Module，但实际是ConvTranspose2d操作
        from models.bi_pose_resnet import HardBinaryConvTranspose2d
        from models.pymaf_net import HardBinaryConvTranspose2d as HardBinaryConvTranspose2d_pymaf
        # 两个模块都可能有这个类，优先使用pymaf_net的
        custom_hooks_map[HardBinaryConvTranspose2d_pymaf] = make_scaled_hook(count_convtranspose2d)
        custom_hooks_map[HardBinaryConvTranspose2d] = make_scaled_hook(count_convtranspose2d)
    except (ImportError, AttributeError):
        pass
    try:
        from models.pymaf_net import BiLinear
        custom_hooks_map[BiLinear] = make_scaled_hook(count_linear)
    except (ImportError, AttributeError):
        pass
    
    return custom_hooks_map


# 创建hook映射（延迟初始化，避免导入错误）
custom_hooks_map = None

def count_parameters(model):
    """统计模型参数量（按层分组），只统计每层直接拥有的参数，不包括子模块"""
    param_dict = {}
    total_params = 0
    
    def get_param_count(module, prefix=''):
        nonlocal total_params
        # 获取该模块直接拥有的参数（不包括子模块的参数）
        # 使用 named_parameters(recurse=False) 只获取当前模块的直接参数
        direct_params_count = sum(
            p.numel() for name, p in module.named_parameters(recurse=False) 
            if p.requires_grad
        )
        
        # 如果该模块有直接参数，记录它
        if direct_params_count > 0:
            # 如果prefix为空，说明是根模块，但根模块通常没有直接参数
            # 所以这里应该不会执行到，但为了安全还是处理一下
            if prefix:
                if prefix not in param_dict:
                    param_dict[prefix] = 0
                param_dict[prefix] += direct_params_count
            else:
                # 根模块有直接参数的情况（很少见）
                param_dict['model'] = direct_params_count
            total_params += direct_params_count
        
        # 递归处理子模块
        for name, child in module.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            get_param_count(child, full_name)
    
    get_param_count(model)
    return param_dict, total_params


def count_flops_per_layer(model, input_size=(1, 3, 224, 224), device='cpu', use_thop_detailed=False):
    """
    使用hook机制计算每层FLOPs，基于实际输入输出形状
    
    Args:
        model: PyTorch模型
        input_size: 输入尺寸 (batch, channels, height, width)
        device: 计算设备
        use_thop_detailed: 是否尝试使用thop的详细模式（如果支持）
    
    Returns:
        total_flops: 总FLOPs
        flops_dict: 每层FLOPs字典 {layer_name: flops}
    """
    # 检查thop是否可用（目前不使用，因为thop不直接支持逐层输出）
    try:
        from thop import profile, clever_format
        thop_available = True
    except ImportError:
        thop_available = False
    
    # 注意：thop的profile函数默认只返回总FLOPs，不支持逐层输出
    # 如果需要逐层统计，需要使用hook机制（当前实现）
    # 如果需要验证总FLOPs，可以在hook计算后使用thop验证
    
    # 使用hook机制跟踪每层的输入输出形状
    flops_dict = {}
    total_flops = 0
    
    def get_output_shape(module, input_shape):
        """根据输入形状和层类型计算输出形状"""
        if isinstance(module, nn.Conv2d):
            batch, in_c, h, w = input_shape
            k_h, k_w = module.kernel_size
            stride_h = module.stride[0] if isinstance(module.stride, tuple) else module.stride
            stride_w = module.stride[1] if isinstance(module.stride, tuple) else module.stride
            padding_h = module.padding[0] if isinstance(module.padding, tuple) else module.padding
            padding_w = module.padding[1] if isinstance(module.padding, tuple) else module.padding
            out_h = (h + 2 * padding_h - k_h) // stride_h + 1
            out_w = (w + 2 * padding_w - k_w) // stride_w + 1
            return (batch, module.out_channels, out_h, out_w)
        elif isinstance(module, nn.ConvTranspose2d):
            batch, in_c, h, w = input_shape
            k_h, k_w = module.kernel_size
            stride_h = module.stride[0] if isinstance(module.stride, tuple) else module.stride
            stride_w = module.stride[1] if isinstance(module.stride, tuple) else module.stride
            padding_h = module.padding[0] if isinstance(module.padding, tuple) else module.padding
            padding_w = module.padding[1] if isinstance(module.padding, tuple) else module.padding
            output_padding_h = module.output_padding[0] if isinstance(module.output_padding, tuple) else module.output_padding
            output_padding_w = module.output_padding[1] if isinstance(module.output_padding, tuple) else module.output_padding
            out_h = (h - 1) * stride_h - 2 * padding_h + k_h + output_padding_h
            out_w = (w - 1) * stride_w - 2 * padding_w + k_w + output_padding_w
            return (batch, module.out_channels, out_h, out_w)
        elif isinstance(module, nn.Linear):
            batch = input_shape[0] if len(input_shape) > 0 else 1
            # Linear层输入会被flatten，所以只需要batch和out_features
            return (batch, module.out_features)
        elif isinstance(module, (nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d)):
            # 自适应池化通常输出1x1
            batch, c = input_shape[0], input_shape[1]
            return (batch, c, 1, 1)
        elif isinstance(module, (nn.AvgPool2d, nn.MaxPool2d)):
            batch, c, h, w = input_shape
            k_h = module.kernel_size if isinstance(module.kernel_size, int) else module.kernel_size[0]
            k_w = module.kernel_size if isinstance(module.kernel_size, int) else module.kernel_size[1]
            stride_h = module.stride if isinstance(module.stride, int) else module.stride[0]
            stride_w = module.stride if isinstance(module.stride, int) else module.stride[1]
            padding_h = module.padding if isinstance(module.padding, int) else module.padding[0]
            padding_w = module.padding if isinstance(module.padding, int) else module.padding[1]
            out_h = (h + 2 * padding_h - k_h) // stride_h + 1
            out_w = (w + 2 * padding_w - k_w) // stride_w + 1
            return (batch, c, out_h, out_w)
        elif isinstance(module, nn.BatchNorm2d):
            # BatchNorm不改变形状
            return input_shape
        elif isinstance(module, (nn.ReLU, nn.PReLU, nn.ReLU6, nn.Sigmoid, nn.Tanh)):
            # 激活函数不改变形状
            return input_shape
        else:
            # 未知层类型，假设不改变形状（保守估计）
            return input_shape
    
    def calculate_flops(module, input_shape, output_shape, module_name):
        """计算给定层的FLOPs"""
        nonlocal total_flops
        flops = 0
        
        # 检查是否是Conv2d或自定义Conv2d层（如HardBinaryConv, RBOConv等）
        is_conv2d = (
            isinstance(module, nn.Conv2d) or
            (hasattr(module, 'in_channels') and hasattr(module, 'out_channels') 
             and hasattr(module, 'kernel_size') and hasattr(module, 'stride')
             and not isinstance(module, (nn.ConvTranspose2d, nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm))
             and not hasattr(module, 'in_features'))  # 排除Linear层
        )
        
        if is_conv2d:
            # Conv2d或自定义Conv2d: 
            # FLOPs = 2 × MACs (乘法 + 加法)
            # MACs = kernel_h * kernel_w * in_channels * out_channels * out_h * out_w
            # 如果有bias，还需要加上 out_channels * out_h * out_w 次加法
            # 健壮地处理不同维度的输出形状
            if len(output_shape) >= 4:
                batch, out_c, out_h, out_w = output_shape[0], output_shape[1], output_shape[2], output_shape[3]
            elif len(output_shape) == 3:
                # 如果是3D输出，可能是 (batch, channels, spatial) 或类似格式
                batch, out_c, spatial = output_shape[0], output_shape[1], output_shape[2]
                # 尝试推断空间维度（假设是正方形）
                out_h = out_w = int(np.sqrt(spatial)) if spatial > 0 else 1
            else:
                # 如果维度不足，跳过该层
                return 0
            
            # 处理kernel_size
            k_size = module.kernel_size
            if isinstance(k_size, int):
                k_h = k_w = k_size
            elif isinstance(k_size, (tuple, list)):
                k_h, k_w = k_size[0], k_size[1] if len(k_size) > 1 else k_size[0]
            else:
                k_h = k_w = 3  # 默认值
            # 处理in_channels/out_channels（可能名称不同）
            in_c = getattr(module, 'in_channels', None) or getattr(module, 'in_chn', None)
            out_c_attr = getattr(module, 'out_channels', None) or getattr(module, 'out_chn', None)
            if in_c is None:
                # 如果无法获取，尝试从形状推断
                in_c = input_shape[1] if len(input_shape) >= 2 else 0
            if out_c_attr is not None:
                out_c = out_c_attr
            
            # MACs = 乘法运算次数
            macs = k_h * k_w * in_c * out_c * out_h * out_w
            # FLOPs = 2 × MACs (乘法 + 累加)
            flops = 2 * macs
            # 如果有bias，每个输出位置需要1次加法
            has_bias = getattr(module, 'bias', None) is not None
            if has_bias:
                flops += out_c * out_h * out_w
        # 检查是否是ConvTranspose2d或自定义反卷积层
        elif isinstance(module, nn.ConvTranspose2d) or (
            hasattr(module, 'in_channels') and hasattr(module, 'out_channels') 
            and hasattr(module, 'kernel_size') and hasattr(module, 'stride')
            and hasattr(module, 'padding') and not isinstance(module, nn.Conv2d)
            and not isinstance(module, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm, nn.LayerNorm))
            and not hasattr(module, 'in_features')
            # 检查类名或是否有output_padding属性（反卷积层特征）
            and (hasattr(module, 'output_padding') or 'transpose' in module.__class__.__name__.lower() or 'deconv' in module.__class__.__name__.lower())
        ):
            # ConvTranspose2d (转置卷积/反卷积) 或自定义反卷积层（如HardBinaryConvTranspose2d）:
            # FLOPs应该基于输入特征图大小，因为每个输入位置都会扩展成kernel大小的区域
            # FLOPs = 2 × MACs (乘法 + 加法)
            # MACs = kernel_h * kernel_w * in_channels * out_channels * input_h * input_w
            # 
            # 重要：反卷积的输入通常较小（如7x7），输出较大（如14x14）
            # 如果用输出大小计算会大大高估FLOPs！这就是为什么之前deconv层计算量显得很大的原因
            # 健壮地处理不同维度的输入形状
            if len(input_shape) >= 4:
                batch, in_c, in_h, in_w = input_shape[0], input_shape[1], input_shape[2], input_shape[3]
            elif len(input_shape) == 3:
                # 如果是3D输入，尝试推断空间维度
                batch, in_c, spatial = input_shape[0], input_shape[1], input_shape[2]
                in_h = in_w = int(np.sqrt(spatial)) if spatial > 0 else 1
            else:
                # 如果维度不足，跳过该层
                return 0
            
            k_size = module.kernel_size
            if isinstance(k_size, int):
                k_h = k_w = k_size
            elif isinstance(k_size, (tuple, list)):
                k_h, k_w = k_size[0], k_size[1] if len(k_size) > 1 else k_size[0]
            else:
                k_h = k_w = 3  # 默认值
            out_c = getattr(module, 'out_channels', None) or getattr(module, 'out_chn', None)
            if out_c is None:
                out_c = output_shape[1] if len(output_shape) >= 2 else 0
            
            # MACs = 乘法运算次数
            macs = k_h * k_w * in_c * out_c * in_h * in_w
            # FLOPs = 2 × MACs (乘法 + 累加)
            flops = 2 * macs
            # 如果有bias，需要加上输出位置数的加法（基于输出形状）
            has_bias = getattr(module, 'bias', None) is not None
            if has_bias and len(output_shape) >= 4:
                out_h = output_shape[2] if len(output_shape) >= 3 else 1
                out_w = output_shape[3] if len(output_shape) >= 4 else 1
                flops += out_c * out_h * out_w
        elif isinstance(module, nn.Linear) or (hasattr(module, 'in_features') and hasattr(module, 'out_features')):
            # Linear或Linear子类（如BiLinear）: 
            # FLOPs = 2 × MACs (乘法 + 加法)
            # MACs = in_features * out_features
            # 如果有bias，还需要加上 out_features 次加法
            # 注意：实际输入可能已经被flatten，需要计算实际输入特征数
            if len(input_shape) == 4:
                # 如果是4D输入，需要flatten
                batch, c, h, w = input_shape
                in_features = c * h * w
            elif len(input_shape) == 2:
                in_features = input_shape[1] if len(input_shape) > 1 else getattr(module, 'in_features', 0)
            else:
                # 其他情况，尝试从input_shape推断
                in_features = int(np.prod(input_shape[1:])) if len(input_shape) > 1 else getattr(module, 'in_features', 0)
            out_features = getattr(module, 'out_features', 0)
            
            # MACs = 乘法运算次数
            macs = in_features * out_features
            # FLOPs = 2 × MACs (乘法 + 累加)
            flops = 2 * macs
            # 如果有bias，每个输出需要1次加法
            has_bias = getattr(module, 'bias', None) is not None
            if has_bias:
                flops += out_features
        elif isinstance(module, (nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d)):
            # 自适应池化: kernel_size * kernel_size * channels
            if len(input_shape) >= 4:
                batch, c, h, w = input_shape[0], input_shape[1], input_shape[2], input_shape[3]
            elif len(input_shape) == 3:
                batch, c, spatial = input_shape[0], input_shape[1], input_shape[2]
                h = w = int(np.sqrt(spatial)) if spatial > 0 else 1
            else:
                return 0
            # 通常输出1x1，所以需要计算所有输入位置
            flops = h * w * c
        elif isinstance(module, (nn.AvgPool2d, nn.MaxPool2d)):
            # 池化: kernel_size * kernel_size * channels * output_size
            if len(output_shape) >= 4:
                batch, c, out_h, out_w = output_shape[0], output_shape[1], output_shape[2], output_shape[3]
            elif len(output_shape) == 3:
                batch, c, spatial = output_shape[0], output_shape[1], output_shape[2]
                out_h = out_w = int(np.sqrt(spatial)) if spatial > 0 else 1
            else:
                return 0
            k_h = module.kernel_size if isinstance(module.kernel_size, int) else module.kernel_size[0]
            k_w = module.kernel_size if isinstance(module.kernel_size, int) else module.kernel_size[1]
            flops = k_h * k_w * c * out_h * out_w
        elif isinstance(module, nn.BatchNorm2d):
            # BatchNorm: 2 * channels * height * width (mean + variance计算)
            if len(input_shape) >= 4:
                batch, c, h, w = input_shape[0], input_shape[1], input_shape[2], input_shape[3]
            elif len(input_shape) == 3:
                batch, c, spatial = input_shape[0], input_shape[1], input_shape[2]
                h = w = int(np.sqrt(spatial)) if spatial > 0 else 1
            else:
                return 0
            flops = 2 * c * h * w
        elif isinstance(module, nn.LayerNorm):
            # LayerNorm: 
            # 计算均值、方差、标准化、缩放平移
            # 对于形状[B, ..., N]，FLOPs ≈ 4 * N (均值+方差+标准化+缩放平移)
            if len(input_shape) >= 2:
                # LayerNorm的normalized_shape通常是最后一个维度的大小
                if hasattr(module, 'normalized_shape'):
                    # 获取归一化维度的大小
                    if isinstance(module.normalized_shape, (tuple, list)):
                        normalized_size = int(np.prod(module.normalized_shape))
                    else:
                        normalized_size = int(module.normalized_shape)
                else:
                    # 如果没有normalized_shape属性，使用输入的最后一个维度
                    normalized_size = int(input_shape[-1])
                # batch_size
                batch_size = int(input_shape[0])
                # 每个样本需要：均值(N) + 方差(N) + 标准化(N) + 缩放平移(N) ≈ 4*N
                flops = batch_size * 4 * normalized_size
            else:
                flops = 0
        elif isinstance(module, nn.GroupNorm):
            # GroupNorm: 类似LayerNorm，但按组归一化
            if len(input_shape) >= 2:
                batch, c, h, w = input_shape[:4] if len(input_shape) >= 4 else (input_shape[0], input_shape[1], 1, 1)
                num_groups = getattr(module, 'num_groups', c)
                channels_per_group = c // num_groups
                # 每组需要：均值 + 方差 + 标准化 + 缩放平移
                flops = batch * num_groups * 4 * channels_per_group * h * w
            else:
                flops = 0
        elif isinstance(module, nn.InstanceNorm2d):
            # InstanceNorm2d: 类似BatchNorm，但按通道归一化
            if len(input_shape) >= 4:
                batch, c, h, w = input_shape[0], input_shape[1], input_shape[2], input_shape[3]
            elif len(input_shape) == 3:
                batch, c, spatial = input_shape[0], input_shape[1], input_shape[2]
                h = w = int(np.sqrt(spatial)) if spatial > 0 else 1
            else:
                return 0
            flops = 2 * c * h * w  # mean + variance
        elif isinstance(module, (nn.PReLU, nn.LeakyReLU)):
            # PReLU/LeakyReLU: 每个元素需要判断和乘法
            # 对于x < 0: 需要1次乘法，对于x >= 0: 不需要额外计算
            # 平均约0.5 * elements的额外FLOPs
            flops = int(np.prod(input_shape)) // 2  # 简化估算
        elif isinstance(module, (nn.ReLU, nn.ReLU6)):
            # ReLU/ReLU6: 比较操作，FLOPs很少，但也可以估算
            flops = int(np.prod(input_shape))  # 每个元素1次比较
        elif isinstance(module, (nn.Sigmoid, nn.Tanh)):
            # Sigmoid/Tanh: 指数运算，计算量较大
            # 每个元素需要exp计算，约为5-10次基本运算
            flops = 5 * int(np.prod(input_shape))  # 简化估算为5次运算
        elif isinstance(module, nn.Dropout):
            # Dropout: 只是随机mask，不涉及计算（或只有比较操作）
            flops = 0  # 忽略
        else:
            # 其他层（激活函数等）通常FLOPs很少，可以忽略或估算
            flops = 0
        
        if flops > 0:
            flops_dict[module_name] = flops
            total_flops += flops
        
        return flops
    
    # 使用hook跟踪每层的输入输出
    hooks = []
    input_shapes = {}
    
    def register_hook(module, name):
        def hook(module, input, output):
            # 获取输入形状 - 更健壮地处理各种输入格式
            try:
                if isinstance(input, (tuple, list)) and len(input) > 0:
                    # 取第一个输入（通常是主要的输入tensor）
                    if hasattr(input[0], 'shape'):
                        input_shape = tuple(input[0].shape)
                    else:
                        input_shape = tuple(input[0]) if isinstance(input[0], (tuple, list)) else None
                elif hasattr(input, 'shape'):
                    input_shape = tuple(input.shape)
                else:
                    # 如果无法获取输入形状，跳过该层
                    return
                
                # 获取输出形状 - 更健壮地处理各种输出格式
                if isinstance(output, (tuple, list)) and len(output) > 0:
                    # 取第一个输出（通常是主要的输出tensor）
                    if hasattr(output[0], 'shape'):
                        output_shape = tuple(output[0].shape)
                    else:
                        output_shape = tuple(output[0]) if isinstance(output[0], (tuple, list)) else None
                elif hasattr(output, 'shape'):
                    output_shape = tuple(output.shape)
                else:
                    # 如果无法获取输出形状，跳过该层
                    return
                
                # 确保形状有效
                if input_shape is None or output_shape is None:
                    return
                if len(input_shape) == 0 or len(output_shape) == 0:
                    return
                
                input_shapes[name] = input_shape
                calculate_flops(module, input_shape, output_shape, name)
            except Exception as e:
                # 如果处理某个层时出错，跳过该层，继续处理其他层
                # print(f"警告: 处理层 {name} 时出错: {e}")
                pass
        
        # 直接注册hook，因为调用此函数时已经确认是目标层
        hooks.append(module.register_forward_hook(hook))
    
    # 注册所有相关层的hook
    # 包括自定义层（如BiLinear，它继承自nn.Linear）
    target_layer_types = (
        nn.Conv2d, nn.ConvTranspose2d, nn.Linear,
        nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d,
        nn.AvgPool2d, nn.MaxPool2d, nn.BatchNorm2d,
        nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm2d,
        nn.PReLU, nn.ReLU, nn.ReLU6, nn.LeakyReLU,
        nn.Sigmoid, nn.Tanh
    )
    
    def is_conv_layer(module):
        """检查是否是卷积层（包括自定义卷积层）"""
        # 标准Conv2d - 优先检查
        if isinstance(module, nn.Conv2d):
            return True
        # 排除已知的非卷积层类型
        if isinstance(module, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm, nn.LayerNorm, 
                               nn.ConvTranspose2d, nn.Linear, nn.Dropout)):
            return False
        # 排除Linear层（通过in_features属性）
        if hasattr(module, 'in_features'):
            return False
        # 自定义Conv2d层（如HardBinaryConv, RBOConv等）
        # 检查是否有卷积层的特征属性
        has_conv_attrs = (
            (hasattr(module, 'in_channels') or hasattr(module, 'in_chn')) and
            (hasattr(module, 'out_channels') or hasattr(module, 'out_chn')) and
            hasattr(module, 'kernel_size') and
            hasattr(module, 'stride')
        )
        if has_conv_attrs:
            # 检查是否有weight属性且形状为4D（卷积权重）或3D（1D卷积）
            if hasattr(module, 'weight'):
                try:
                    weight_shape = module.weight.shape if hasattr(module.weight, 'shape') else None
                    if weight_shape is not None and len(weight_shape) >= 3:
                        # 卷积层的权重通常是4D: [out_channels, in_channels, k_h, k_w]
                        # 或者自定义层可能有不同的形状，但至少是3D
                        return True
                except:
                    pass
        return False
    
    def is_conv_transpose_layer(module):
        """检查是否是反卷积层（包括自定义反卷积层）"""
        # 标准ConvTranspose2d
        if isinstance(module, nn.ConvTranspose2d):
            return True
        # 自定义反卷积层（如HardBinaryConvTranspose2d）
        # 检查是否有反卷积层的特征属性
        has_deconv_attrs = (
            (hasattr(module, 'in_channels') or hasattr(module, 'in_chn')) and
            (hasattr(module, 'out_channels') or hasattr(module, 'out_chn')) and
            hasattr(module, 'kernel_size') and
            hasattr(module, 'stride') and
            hasattr(module, 'padding')
        )
        if has_deconv_attrs and not isinstance(module, (nn.Conv2d, nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm, nn.LayerNorm)):
            # 排除Linear层
            if hasattr(module, 'in_features'):
                return False
            # 检查是否有weight属性且形状为4D（反卷积权重）
            if hasattr(module, 'weight'):
                weight_shape = module.weight.shape if hasattr(module.weight, 'shape') else None
                if weight_shape is not None and len(weight_shape) >= 3:
                    # 检查类名或模块名是否包含transpose或deconv
                    class_name = module.__class__.__name__.lower()
                    if 'transpose' in class_name or 'deconv' in class_name:
                        return True
                    # 或者检查是否有output_padding属性（反卷积层特有）
                    if hasattr(module, 'output_padding'):
                        return True
        return False
    
    # 统计注册的层数量与名称（用于调试/展示）
    registered_conv_count = 0
    registered_linear_count = 0
    registered_other_count = 0
    registered_names = {
        'Conv2d': [],
        'ConvTranspose2d': [],
        'Linear': [],
        'Pool': [],
        'Elementwise': [],
    }
    
    for name, module in model.named_modules():
        # 排除Dropout等不需要统计的层
        if isinstance(module, (nn.Dropout,)):
            continue
        
        # 检查是否是我们要统计的层类型（包括自定义层）
        is_target_layer = (
            isinstance(module, target_layer_types)
            # 或者检查是否是Linear的子类（如BiLinear）
            or (hasattr(module, 'in_features') and hasattr(module, 'out_features') 
                and not isinstance(module, (nn.Dropout, nn.LayerNorm)))
            # 或者检查是否是卷积层（包括自定义卷积层）
            or is_conv_layer(module)
            # 或者检查是否是反卷积层（包括自定义反卷积层）
            or is_conv_transpose_layer(module)
        )
        
        if is_target_layer:
            register_hook(module, name)
            # 统计注册的层类型与名称
            if isinstance(module, nn.Conv2d) or is_conv_layer(module):
                registered_conv_count += 1
                registered_names['Conv2d'].append(name)
            elif isinstance(module, nn.ConvTranspose2d) or is_conv_transpose_layer(module):
                registered_other_count += 1
                registered_names['ConvTranspose2d'].append(name)
            elif isinstance(module, nn.Linear) or (hasattr(module, 'in_features') and hasattr(module, 'out_features')):
                registered_linear_count += 1
                registered_names['Linear'].append(name)
            elif isinstance(module, (nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d, nn.AvgPool2d, nn.MaxPool2d)):
                registered_other_count += 1
                registered_names['Pool'].append(name)
            elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm2d,
                                      nn.PReLU, nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.Sigmoid, nn.Tanh)):
                registered_other_count += 1
                registered_names['Elementwise'].append(name)
            else:
                registered_other_count += 1
    
    # 打印注册详情（包含名称清单）
    try:
        print("Hook注册详情:")
        print(f"  Conv2d: {len(registered_names['Conv2d'])}")
        if len(registered_names['Conv2d']) > 0:
            print("    - " + "\n    - ".join(registered_names['Conv2d']))
        print(f"  ConvTranspose2d: {len(registered_names['ConvTranspose2d'])}")
        if len(registered_names['ConvTranspose2d']) > 0:
            print("    - " + "\n    - ".join(registered_names['ConvTranspose2d']))
        print(f"  Linear: {len(registered_names['Linear'])}")
        if len(registered_names['Linear']) > 0:
            print("    - " + "\n    - ".join(registered_names['Linear']))
        print(f"  Pool: {len(registered_names['Pool'])}")
        if len(registered_names['Pool']) > 0:
            print("    - " + "\n    - ".join(registered_names['Pool']))
        print(f"  Elementwise: {len(registered_names['Elementwise'])}")
        if len(registered_names['Elementwise']) > 0:
            print("    - " + "\n    - ".join(registered_names['Elementwise']))
    except Exception:
        pass

    # 运行一次forward来触发hooks
    model.eval()
    model = model.to(device)
    dummy_input = torch.randn(input_size).to(device)
    
    try:
        with torch.no_grad():
            # PyMAF模型可能需要额外的参数，但为了FLOPs计算我们只传输入
            # 如果forward失败，尝试其他方式
            if hasattr(model, 'forward'):
                # 检查forward签名
                import inspect
                sig = inspect.signature(model.forward)
                params = list(sig.parameters.keys())
                # 如果只需要x，直接传；如果需要其他参数，尝试传None
                if len(params) <= 2:  # self, x
                    result = model(dummy_input)
                elif 'J_regressor' in params:
                    result = model(dummy_input, J_regressor=None)
                else:
                    result = model(dummy_input)
                
                # 处理返回值（可能是tuple或dict，但不影响hook统计）
                # hook已经在forward过程中被触发，所以不需要处理返回值
                _ = result  # 避免未使用变量警告
    except Exception as e:
        import traceback
        error_msg = str(e)
        # 如果forward失败，仍然尝试继续（因为可能已经有一些层被统计了）
        print(f"警告: 模型forward失败: {error_msg}，FLOPs计算可能不完整")
        print(f"错误详情: {traceback.format_exc()}")
        # 注意：即使forward失败，已经触发的hook仍然会记录FLOPs
        # 所以我们可以继续使用已计算的FLOPs
        pass
    
    # 清理hooks
    for hook in hooks:
        hook.remove()
    
    # 计算thop的总FLOPs（如果可用）作为对比
    thop_total_flops = None
    thop_total_params = None
    if thop_available:
        try:
            model.eval()
            model = model.to(device)
            dummy_input = torch.randn(input_size).to(device)
            thop_flops, thop_params = profile(model, inputs=(dummy_input,), verbose=False)
            thop_total_flops = thop_flops
            thop_total_params = thop_params
        except Exception as e:
            # thop计算失败，继续使用hook结果
            pass
    
    # 检查torchstat是否可用
    try:
        from torchstat import stat
        torchstat_available = True
    except ImportError:
        torchstat_available = False
    
    # 计算torchstat的统计信息（如果可用）
    # 注意：torchstat在内部会注册hook，这些hook可能在模型forward时被触发
    # 如果模型在CUDA上，torchstat的hook会尝试将CUDA tensor转换为numpy，导致错误
    # 最安全的做法是：在独立的进程或完全隔离的模型副本上运行torchstat
    # 但由于torchstat可能使用monkey patching，即使深拷贝也可能受到影响
    # 因此，我们选择禁用torchstat，只使用hook和thop方法
    torchstat_info = None
    
    # 暂时禁用torchstat，因为它会修改模型结构并导致CUDA tensor转换错误
    # 如果需要使用torchstat，建议：
    # 1. 在单独的脚本中运行torchstat统计
    # 2. 或者确保模型始终在CPU上运行torchstat
    # 3. 或者在运行torchstat后重新加载模型
    use_torchstat = False  # 设置为False以禁用torchstat
    
    if torchstat_available and use_torchstat:
        try:
            # 保存原始设备
            original_device = next(model.parameters()).device
            
            # 创建模型的深拷贝以避免hook污染原模型
            # 注意：深拷贝可能会复制所有权重，但这是最安全的方式
            import copy
            model_cpu = copy.deepcopy(model).cpu()
            model_cpu.eval()
            
            # 确保所有参数都在CPU上
            for param in model_cpu.parameters():
                param.data = param.data.cpu()
            for buffer in model_cpu.buffers():
                buffer.data = buffer.data.cpu()
            
            # torchstat的输入尺寸格式是(channels, height, width)
            input_size_torchstat = input_size[1:] if len(input_size) > 1 else input_size
            
            # 使用torchstat统计（它会打印详细信息，我们需要捕获或使用其结果）
            # 注意：torchstat会直接打印，我们这里主要获取总体统计
            # 为了不干扰输出，我们创建一个临时的StringIO来捕获输出
            import io
            import sys
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            try:
                # 使用torchstat统计，注意torchstat会自动处理模型forward
                # 但需要确保模型在CPU上，输入也会在CPU上
                stat(model_cpu, input_size_torchstat)
                torchstat_output = sys.stdout.getvalue()
            finally:
                sys.stdout = old_stdout
            
            # 清理模型副本（释放内存）
            del model_cpu
            import gc
            gc.collect()
            
            # 从torchstat的输出中解析FLOPs和参数量
            # torchstat的输出格式通常是：
            # "Total params: XXX"
            # "Total MAdd: XXX"
            # "Total FLOPs: XXX"
            torchstat_info = {
                'output': torchstat_output,
                'flops': None,
                'madd': None,
                'params': None
            }
            
            # 尝试从输出中解析数值
            import re
            # 尝试多种可能的格式
            params_match = re.search(r'Total params[:\s]+([\d,]+)', torchstat_output, re.IGNORECASE)
            madd_match = re.search(r'Total MAdd[:\s]+([\d,]+)', torchstat_output, re.IGNORECASE)
            flops_match = re.search(r'Total FLOPs[:\s]+([\d,]+)', torchstat_output, re.IGNORECASE)
            
            if params_match:
                torchstat_info['params'] = int(params_match.group(1).replace(',', ''))
            if madd_match:
                torchstat_info['madd'] = int(madd_match.group(1).replace(',', ''))
            if flops_match:
                torchstat_info['flops'] = int(flops_match.group(1).replace(',', ''))
            
        except Exception as e:
            # torchstat计算失败，继续使用其他方法的结果
            import traceback
            print(f"警告: torchstat计算失败: {e}")
            print(f"错误详情: {traceback.format_exc()}")
            torchstat_info = None
    
    # 将结果返回，用于后续对比显示
    return total_flops, flops_dict, thop_total_flops, torchstat_info


def print_model_statistics(model, input_size=(1, 3, 224, 224), device='cpu'):
    """打印模型每层的参数量和FLOPs统计"""
    print("\n" + "="*80)
    print("模型统计信息")
    print("="*80)
    
    # 1. 参数量统计（详细到每层）
    print("\n【参数量统计 (按层)】")
    print("-" * 80)
    param_dict, total_params = count_parameters(model)
    
    # 详细显示每层参数量
    print(f"{'层名称':<60} {'参数量':<20} {'占比':<15}")
    print("-" * 80)
    sorted_params = sorted(param_dict.items(), key=lambda x: x[1], reverse=True)
    for name, params in sorted_params:
        percentage = (params / total_params * 100) if total_params > 0 else 0
        print(f"{name:<60} {params:>15,} {percentage:>10.2f}%")
    
    # 按模块分组汇总
    print("\n【参数量统计 (按模块汇总)】")
    print("-" * 80)
    module_params = {}
    for name, params in param_dict.items():
        parts = name.split('.')
        if len(parts) > 0:
            module_name = parts[0]
            if module_name not in module_params:
                module_params[module_name] = 0
            module_params[module_name] += params
    
    print(f"{'模块名称':<40} {'参数量':<20} {'占比':<15}")
    print("-" * 80)
    for module_name in sorted(module_params.keys()):
        params = module_params[module_name]
        percentage = (params / total_params * 100) if total_params > 0 else 0
        print(f"{module_name:<40} {params:>15,} {percentage:>10.2f}%")
    
    print("-" * 80)
    print(f"{'总计':<40} {total_params:>15,} {'100.00%':>15}")
    print(f"\n总参数量: {total_params:,} ({total_params/1e6:.2f}M)")
    
    # 2. FLOPs统计
    print("\n【FLOPs统计 (按层)】")
    print("-" * 80)
    total_flops, flops_dict, thop_total_flops, torchstat_info = count_flops_per_layer(model, input_size, device)
    
    if isinstance(flops_dict, dict) and len(flops_dict) > 0:
        print(f"{'层名称':<60} {'FLOPs':<20}")
        print("-" * 80)
        sorted_flops = sorted(flops_dict.items(), key=lambda x: x[1], reverse=True)
        for name, flops in sorted_flops:
            print(f"{name:<60} {flops:>15,} ({flops/1e6:.2f}M)")
        print("-" * 80)
        print(f"{'总计 (Hook方法)':<60} {total_flops:>15,} ({total_flops/1e9:.2f}G)")
    else:
        print(f"总FLOPs (Hook方法): {total_flops:,} ({total_flops/1e9:.2f}G)")
        if total_flops > 0:
            print("注意: 使用hook计算，但无法显示每层详细FLOPs")
    
    # 输出各种工具计算的总体FLOPs作为对比
    print("\n【FLOPs对比 (多种工具)】")
    print("-" * 80)
    print(f"{'方法':<30} {'FLOPs/MAdd':<30} {'说明':<20}")
    print("-" * 80)
    
    # hook方法的结果
    print(f"{'hook (逐层统计)':<30} {total_flops:>25,} ({total_flops/1e9:>8.2f}G) {'FLOPs':<20}")
    
    # thop的结果
    if thop_total_flops is not None:
        # thop返回的是MACs（乘加运算），通常FLOPs = 2 * MACs
        print(f"{'thop (MACs)':<30} {thop_total_flops:>25,} ({thop_total_flops/1e9:>8.2f}G) {'MACs (乘加运算)':<20}")
        print(f"{'thop (FLOPs≈2×MACs)':<30} {thop_total_flops*2:>25,} ({thop_total_flops*2/1e9:>8.2f}G) {'估算FLOPs':<20}")
    
    # torchstat的结果
    if torchstat_info is not None:
        if torchstat_info['flops'] is not None:
            print(f"{'torchstat (FLOPs)':<30} {torchstat_info['flops']:>25,} ({torchstat_info['flops']/1e9:>8.2f}G) {'FLOPs':<20}")
        if torchstat_info['madd'] is not None:
            print(f"{'torchstat (MAdd)':<30} {torchstat_info['madd']:>25,} ({torchstat_info['madd']/1e9:>8.2f}G) {'MAdd (乘加运算)':<20}")
        if torchstat_info['params'] is not None:
            print(f"{'torchstat (Params)':<30} {torchstat_info['params']:>25,} ({torchstat_info['params']/1e6:>8.2f}M) {'参数量':<20}")
    
    print("-" * 80)
    
    # 计算差异
    if total_flops > 0:
        if thop_total_flops is not None:
            diff_macs = abs(total_flops - thop_total_flops)
            diff_flops = abs(total_flops - thop_total_flops * 2)
            diff_macs_pct = (diff_macs / total_flops * 100) if total_flops > 0 else 0
            diff_flops_pct = (diff_flops / total_flops * 100) if total_flops > 0 else 0
            print(f"{'hook vs thop MACs差异':<30} {diff_macs:>25,} ({diff_macs_pct:>7.2f}%)")
            print(f"{'hook vs thop FLOPs差异':<30} {diff_flops:>25,} ({diff_flops_pct:>7.2f}%)")
        
        if torchstat_info is not None and torchstat_info['flops'] is not None:
            diff_torchstat = abs(total_flops - torchstat_info['flops'])
            diff_torchstat_pct = (diff_torchstat / total_flops * 100) if total_flops > 0 else 0
            print(f"{'hook vs torchstat FLOPs差异':<30} {diff_torchstat:>25,} ({diff_torchstat_pct:>7.2f}%)")
        
        if torchstat_info is not None and torchstat_info['madd'] is not None:
            diff_torchstat_madd = abs(total_flops - torchstat_info['madd'])
            diff_torchstat_madd_pct = (diff_torchstat_madd / total_flops * 100) if total_flops > 0 else 0
            print(f"{'hook vs torchstat MAdd差异':<30} {diff_torchstat_madd:>25,} ({diff_torchstat_madd_pct:>7.2f}%)")
    
    print("\n注意:")
    print("  - thop默认计算MACs（乘加运算），FLOPs通常 = 2 × MACs")
    print("  - torchstat的MAdd和FLOPs定义可能与thop不同")
    print("  - 不同工具对FLOPs的定义可能不同，以上结果仅供参考")
    
    # 如果torchstat可用，可以选择性输出详细统计
    if torchstat_info is not None and torchstat_info.get('output'):
        print("\n【torchstat详细统计】")
        print("-" * 80)
        print(torchstat_info['output'])
        print("-" * 80)
    
    print("\n" + "="*80 + "\n")


def run_ehf_eval(args):
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    # 模型
    if args.regressor == 'pymaf_net':
        model = pymaf_net(path_config.SMPL_MEAN_PARAMS, pretrained=True)
    else:
        model = hmr(path_config.SMPL_MEAN_PARAMS)
    if args.checkpoint is not None and osp.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location='cpu')
        model.load_state_dict(ckpt['model'], strict=(args.regressor != 'hmr'))
    model.eval().to(device)
    
    # 输出模型统计信息
    if args.print_stats:
        print_model_statistics(model, input_size=(1, 3, args.img_res, args.img_res), device=device)








    # SMPL用于从旋转/shape生成顶点（与PyMAF一致）
    smpl_neutral = SMPL(path_config.SMPL_MODEL_DIR, create_transl=False).to(device)

    # 转换函数（两种方向择一）
    convert_pred_smpl_to_smplx = None
    convert_gt_smplx_to_smpl = None
    if args.converter_module is not None:
        if args.convert_direction == 'smpl_to_smplx':
            convert_pred_smpl_to_smplx = load_smplx_smpl_converter(args.converter_module, args.converter_func)
        else:
            convert_gt_smplx_to_smpl = load_smplx_smpl_converter(args.converter_module, args.converter_func)
    else:
        # 默认内置：使用 PyMAFX 的权重映射，走 SMPL-X -> SMPL 方向
        from utils.smplx_smpl_convert import smplx_to_smpl
        convert_gt_smplx_to_smpl = lambda v: smplx_to_smpl(v)

    # 数据
    dataset = EHFDataset(args.ehf_root, img_res=args.img_res)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    all_mpvpe = []
    all_pa_mpvpe = []
    all_mpjpe = []
    all_pa_mpjpe = []

    # 加载 SMPL 的 H36M 关节回归器用于骨盆对齐（pelvis index = 0）
    J_regressor_h36m = torch.from_numpy(np.load(path_config.JOINT_REGRESSOR_H36M)).float()  # (17, 6890)

    with torch.no_grad():
        for batch in loader:
            images = batch['img'].to(device)
            gt_mesh_smplx = batch['mesh_gt_smplx'].numpy()  # (B,V,3)
            cam_R = batch['cam_R'].numpy()  # (B,3,3)

            # forward
            if args.regressor == 'pymaf_net':
                preds_dict, _ = model(images)
                pred_rotmat = preds_dict['smpl_out'][-1]['rotmat'].contiguous().view(-1, 24, 3, 3)
                pred_betas = preds_dict['smpl_out'][-1]['theta'][:, 3:13].contiguous()
            else:
                pred_rotmat, pred_betas, _ = model(images)

            smpl_out = smpl_neutral(
                betas=pred_betas,
                body_pose=pred_rotmat[:, 1:],
                global_orient=pred_rotmat[:, 0].unsqueeze(1),
                pose2rot=False,
            )
            pred_vertices_smpl = smpl_out.vertices  # (B, 6890, 3)

            for b in range(pred_vertices_smpl.shape[0]):
                pred_v = pred_vertices_smpl[b].detach().cpu().numpy()
                gt_v_smplx = gt_mesh_smplx[b]
                R = cam_R[b]

                # 统一拓扑后比较
                if convert_pred_smpl_to_smplx is not None:
                    pred_v_cmp = convert_pred_smpl_to_smplx(pred_v)
                    gt_v_cmp = gt_v_smplx
                elif convert_gt_smplx_to_smpl is not None:
                    gt_v_cmp = convert_gt_smplx_to_smpl(gt_v_smplx)
                    pred_v_cmp = pred_v
                else:
                    raise RuntimeError(
                        '未提供SMPL↔SMPL-X转换方法。请通过 --converter_module 与 --converter_func 指定。')

                # 将 GT 网格旋转到相机坐标系（与官方 EHF 评测一致）
                gt_v_cmp = (R @ gt_v_cmp.T).T

                # 尺寸校验
                if pred_v_cmp.shape != gt_v_cmp.shape:
                    raise RuntimeError(f'预测与GT顶点数不一致: pred {pred_v_cmp.shape}, gt {gt_v_cmp.shape}')

                # 1) PA-MPVPE（Procrustes 对齐）
                _, pa_mpvpe = compute_vertex_errors(pred_v_cmp, gt_v_cmp)

                # 2) MPVPE（非PA）：骨盆对齐（使用 H36M 17关节回归器 pelvis=0）
                # J_regressor: (17,6890); vertices: (6890,3)
                J = J_regressor_h36m.numpy()
                pelvis_pred = (J @ pred_v_cmp) [0]   # (3,)
                pelvis_gt   = (J @ gt_v_cmp)   [0]   # (3,)
                pred_v_pelvis_aligned = pred_v_cmp - pelvis_pred[None, :] + pelvis_gt[None, :]
                diff = pred_v_pelvis_aligned - gt_v_cmp
                mpvpe = float(np.sqrt((diff * diff).sum(axis=1)).mean() * 1000.0)

                all_mpvpe.append(mpvpe)
                all_pa_mpvpe.append(pa_mpvpe)

                # 3) MPJPE（非PA，根对齐）
                pred_j = J @ pred_v_cmp        # (17,3)
                gt_j   = J @ gt_v_cmp          # (17,3)
                pred_j_ra = pred_j - pred_j[0:1, :]
                gt_j_ra   = gt_j   - gt_j[0:1, :]
                mpjpe = float(np.sqrt(((pred_j_ra - gt_j_ra) ** 2).sum(axis=1)).mean() * 1000.0)
                all_mpjpe.append(mpjpe)

                # 4) PA-MPJPE（Procrustes 关节级对齐）
                pred_j_pa = rigid_align(pred_j, gt_j)
                pa_mpjpe = float(np.sqrt(((pred_j_pa - gt_j) ** 2).sum(axis=1)).mean() * 1000.0)
                all_pa_mpjpe.append(pa_mpjpe)

    mpvpe_mean = float(np.mean(all_mpvpe)) if len(all_mpvpe) > 0 else float('nan')
    pa_mpvpe_mean = float(np.mean(all_pa_mpvpe)) if len(all_pa_mpvpe) > 0 else float('nan')

    print('*** EHF 评测 (单位: mm) ***')
    print(f'MPVPE (All): {mpvpe_mean:.2f}')
    print(f'PA-MPVPE (All): {pa_mpvpe_mean:.2f}')
    if len(all_mpjpe) > 0:
        print(f'MPJPE (Body-17, pelvis aligned): {float(np.mean(all_mpjpe)):.2f}')
    if len(all_pa_mpjpe) > 0:
        print(f'PA-MPJPE (Body-17): {float(np.mean(all_pa_mpjpe)):.2f}')


def build_argparser():
    parser = argparse.ArgumentParser(description='Evaluate PyMAF on EHF (SMPL-X GT).')
    parser.add_argument('--checkpoint', type=str, default=None, help='模型权重路径')
    parser.add_argument('--regressor', type=str, choices=['hmr', 'pymaf_net'], default='pymaf_net')
    parser.add_argument('--cfg_file', type=str, default='configs/pymaf_config.yaml')

    parser.add_argument('--ehf_root', type=str, default='/data/cyj/code/PyMAFX/data/dataset/human/EHF', help='EHF根目录，包含 data/EHF.json')
    parser.add_argument('--img_res', type=int, default=224)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--misc', default=None, type=str, nargs='*', help='额外参数（与 parse_args 兼容）')

    # 转换设置：
    # 二选一：
    #  - 将SMPL预测转换为SMPL-X后与GT比较：  --convert_direction smpl_to_smplx --converter_module <module> --converter_func smpl_to_smplx
    #  - 将SMPL-X GT转换为SMPL后与预测比较： --convert_direction smplx_to_smpl --converter_module <module> --converter_func smplx_to_smpl
    parser.add_argument('--convert_direction', type=str, choices=['smpl_to_smplx', 'smplx_to_smpl'], default='smplx_to_smpl')
    parser.add_argument('--converter_module', type=str, default=None, help='转换实现的模块路径(.py文件或模块名)，默认使用内置 smplx->smpl')
    parser.add_argument('--converter_func', type=str, default=None, help='转换函数名，如 smpl_to_smplx 或 smplx_to_smpl')
    parser.add_argument('--print_stats', action='store_true', help='打印模型每层的参数量和FLOPs统计')

    return parser


if __name__ == '__main__':
    parser = build_argparser()
    args = parser.parse_args()
    parse_args(args)
    run_ehf_eval(args)


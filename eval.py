"""
# This script is borrowed and extended from https://github.com/nkolot/SPIN/blob/master/eval.py
This script can be used to evaluate a trained model on 3D pose/shape and masks/part segmentation. You first need to download the datasets and preprocess them.
Example usage:
```
python3 eval.py --checkpoint=data/model_checkpoint.pt --dataset=h36m-p1 --log_freq=20
```
Running the above command will compute the MPJPE and Reconstruction Error on the Human3.6M dataset (Protocol I). The ```--dataset``` option can take different values based on the type of evaluation you want to perform:
1. Human3.6M Protocol 1 ```--dataset=h36m-p1```
2. Human3.6M Protocol 2 ```--dataset=h36m-p2```
3. 3DPW ```--dataset=3dpw```
4. LSP ```--dataset=lsp```
5. MPI-INF-3DHP ```--dataset=mpi-inf-3dhp```
"""

import os
import cv2
import torch
import argparse
import scipy.io
import numpy as np
import torchgeometry as tgm
from tqdm import tqdm
from torch.utils.data import DataLoader
# 导入自定义二值化层（如果存在）
try:
    from models.bi_pose_resnet import HardBinaryConv, HardBinaryConvTranspose2d, RBOConv
    _HAS_HARD_BINARY_CONV = True
except ImportError:
    HardBinaryConv = None
    HardBinaryConvTranspose2d = None
    RBOConv = None
    _HAS_HARD_BINARY_CONV = False

try:
    from models.pymaf_net import BiLinear
    _HAS_BILINEAR = True
except ImportError:
    BiLinear = None
    _HAS_BILINEAR = False
from thop import profile, clever_format
import time
import builtins
try:
    # pthflops: 更细粒度的逐算子统计
    from pthflops import count_ops as pth_count_ops
except Exception:
    pth_count_ops = None

from datasets import BaseDataset
from models import hmr, SMPL, pymaf_net
from core import constants, path_config
from core.cfgs import parse_args
from utils.imutils import uncrop
from utils.uv_vis import vis_smpl_iuv
from utils.pose_utils import reconstruction_error

import logging
logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT = 'checkpoints/model_best.pt'
DEFAULT_CFG_FILE = 'configs/binparam_pymaf_res50_mix_best.yaml'
PAPER_3DPW_RESULTS = {
    'pve': 127.4,
    'mpjpe': 108.9,
    'reconstruction_error': 65.0,
}

# 定义命令行参数
parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', default=DEFAULT_CHECKPOINT, help='网络检查点的路径')
parser.add_argument('--dataset', choices=['h36m-p1', 'h36m-p2', 'h36m-p2-mosh', 'lsp', '3dpw', 'mpi-inf-3dhp', '3doh50k'],
                    default='3dpw', help='选择评估数据集')
parser.add_argument('--batch_size', default=32, type=int, help='测试的批处理大小')
parser.add_argument('--log_freq', default=50, type=int, help='打印中间结果的频率')
parser.add_argument('--regressor', type=str, choices=['hmr', 'pymaf_net'], default='pymaf_net', help='SMPL回归器的名称')
parser.add_argument('--cfg_file', type=str, default=DEFAULT_CFG_FILE, help='PyMAF的配置文件路径')
parser.add_argument('--misc', default=None, type=str, nargs="*", help='其他参数')

parser.add_argument('--shuffle', default=False, action='store_true', help='是否打乱数据')
parser.add_argument('--num_workers', default=8, type=int, help='用于数据加载的进程数')
parser.add_argument('--result_file', default=None, help='如果设置，将检测结果保存为.npz文件')
parser.add_argument('--eval_pve', default=False, action='store_true', help='评估PVE')
parser.add_argument('--vis_demo', default=False, action='store_true', help='结果可视化')
parser.add_argument('--ratio', default=1, type=int, help='可视化时的图像大小比例')
parser.add_argument('--profile_model', default=False, action='store_true', help='是否统计模型参数量和FLOPs')
parser.add_argument('--input_size', default=224, type=int, help='用于FLOPs计算的输入图像尺寸')
parser.add_argument('--skip_layer_stats', default=False, action='store_true', help='跳过逐层参数表，减少评测日志长度')
parser.add_argument('--expected_pve', default=None, type=float, help='期望PVE(mm)，用于和论文结果做一致性检查')
parser.add_argument('--expected_mpjpe', default=None, type=float, help='期望MPJPE(mm)，用于和论文结果做一致性检查')
parser.add_argument('--expected_recon_error', default=None, type=float, help='期望PA-MPJPE/Reconstruction Error(mm)，用于和论文结果做一致性检查')
parser.add_argument('--tolerance_mm', default=1.0, type=float, help='论文指标一致性检查的允许误差(mm)')
parser.add_argument('--dry_run', default=False, action='store_true', help='只加载配置、模型、checkpoint和数据集，不执行完整评测')
parser.add_argument('--max_batches', default=None, type=int, help='最多评测多少个batch，便于smoke test；默认跑完整数据集')


def count_parameters(model):
    """统计模型参数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 统计二值化参数（通过检查模块类型和名称）
    binary_params = 0
    for name, module in model.named_modules():
        if hasattr(module, 'weight') and hasattr(module, 'weight'):
            # 检查是否是二值化层（通过模块名称或类型判断）
            if any(keyword in name.lower() for keyword in ['binary', 'binarize', 'sign', 'quantize','biconv','BiLinear']):
                binary_params += module.weight.numel()
            # 也可以检查模块类型是否为自定义的二值化层
            elif hasattr(module, 'BiLinear') and module.binary:
                binary_params += module.weight.numel()
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'binary': binary_params,
        'float': total_params - binary_params
    }


def count_binary_operations(model, input_tensor):
    """统计二值化操作的数量"""
    binary_ops = 0
    float_ops = 0
    
    def count_ops_hook(module, input, output):
        nonlocal binary_ops, float_ops
        
        # 检查模块是否是二值化层
        is_binary = False
        if hasattr(module, 'weight'):
            # 通过模块名称判断
            module_name = module.__class__.__name__.lower()
            if any(keyword in module_name for keyword in ['binary', 'binarize', 'sign', 'quantize']):
                is_binary = True
            # 通过模块属性判断
            elif hasattr(module, 'binary') and module.binary:
                is_binary = True
            # 通过模块名称字符串判断
            elif hasattr(module, '_get_name'):
                name = module._get_name().lower()
                if any(keyword in name for keyword in ['binary', 'binarize', 'sign', 'quantize']):
                    is_binary = True
        
        if is_binary:
            # 二值化卷积/线性层
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                if isinstance(module, torch.nn.Conv2d):
                    # 卷积操作：输出特征图大小 * 卷积核大小 * 输入通道数
                    output_size = output.numel() // output.shape[1]
                    kernel_size = module.kernel_size[0] * module.kernel_size[1]
                    binary_ops += output_size * kernel_size * module.in_channels
                else:
                    # 线性操作：输出大小 * 输入大小
                    binary_ops += output.numel() * module.in_features
        else:
            # 浮点操作
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                if isinstance(module, torch.nn.Conv2d):
                    output_size = output.numel() // output.shape[1]
                    kernel_size = module.kernel_size[0] * module.kernel_size[1]
                    float_ops += output_size * kernel_size * module.in_channels
                else:
                    float_ops += output.numel() * module.in_features
    
    # 注册钩子
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            hook = module.register_forward_hook(count_ops_hook)
            hooks.append(hook)
    
    # 前向传播
    with torch.no_grad():
        if args.regressor == 'pymaf_net':
            model(input_tensor)
        else:
            model(input_tensor)
    
    # 移除钩子
    for hook in hooks:
        hook.remove()
    
    return binary_ops, float_ops


def _format_ops_count(num_ops):
    try:
        num_ops = float(num_ops)
    except Exception:
        return str(num_ops)
    if num_ops >= 1e12:
        return f"{num_ops/1e12:.3f}T"
    if num_ops >= 1e9:
        return f"{num_ops/1e9:.3f}G"
    if num_ops >= 1e6:
        return f"{num_ops/1e6:.3f}M"
    if num_ops >= 1e3:
        return f"{num_ops/1e3:.3f}K"
    return f"{num_ops:.0f}"


def profile_ops_with_pthflops(model, input_tensor):
    """使用 pthflops 统计 FLOPs 与 BOPs。
    规则：按用户需求，将 Conv2d（且非 onnx:: 前缀）视为二值操作(BOPs)，其余记为 FLOPs。
    返回 (flops, bops)；若失败返回 (None, None)。
    """
    if pth_count_ops is None:
        return None, None
    # 解决 FX 追踪时对 Proxy 调用内置 abs 报错的问题
    _old_abs = builtins.abs
    def _abs_proxy_safe(x):
        try:
            return torch.abs(x)
        except Exception:
            return _old_abs(x)
    builtins.abs = _abs_proxy_safe
    try:
        all_ops, all_data = pth_count_ops(model, input_tensor)
        flops, bops = 0, 0
        for op_name, ops_count in all_data.items():
            # 将 Conv2d/Linear 且不含 onnx:: 归为 BOPs
            if (('Conv2d' in op_name) or ('Linear' in op_name)) and ('onnx::' not in op_name):
                bops += ops_count
            else:
                flops += ops_count
        print("OPS统计 (pthflops):")
        print(f"  FLOPs: {_format_ops_count(flops)}")
        print(f"  BOPs: {_format_ops_count(bops)}")
        print(f"  总OPS: {_format_ops_count(flops + bops)}")
        return flops, bops
    except Exception as e:
        print(f"pthflops计算OPS失败: {e}")
        return None, None
    finally:
        builtins.abs = _old_abs


def profile_ops_runtime_hooks(model, input_tensor):
    """运行时通过前向钩子统计算子量，避免FX Proxy问题。
    约定：Conv2d/ConvTranspose2d 计入 BOPs，其余常见层计入 FLOPs。
    返回 (flops, bops)。
    """
    bops = 0
    flops = 0
    # 逐层OPS统计：name -> {ops: int, kind: 'FLOPs'|'BOPs', type: str}
    per_layer_ops = {}

    # 用于调试：记录每种类型层被注册的次数
    hook_counts = {
        'HardBinaryConv': 0,
        'RBOConv': 0,
        'HardBinaryConvTranspose2d': 0,
        'BiLinear': 0,
        'Conv1d': 0,
        'Conv2d': 0,
        'ConvTranspose1d': 0,
        'ConvTranspose2d': 0,
        'Linear': 0,
        'Pool': 0,
        'Elementwise': 0
    }

    def _accumulate_layer_ops(m, ops, kind):
        try:
            name = getattr(m, '_hook_name', None)
            if name is None:
                return
            entry = per_layer_ops.get(name)
            if entry is None:
                per_layer_ops[name] = {
                    'ops': int(ops),
                    'kind': kind,
                    'type': m.__class__.__name__
                }
            else:
                entry['ops'] += int(ops)
        except Exception:
            pass

    def hook_Fconv2d(m, inp, out):
        nonlocal bops
        # out: N, Cout, H, W
        try:
            n, cout, h, w = out.shape
        except Exception:
            return
        kh, kw = (m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size))
        cin = m.in_channels
        groups = getattr(m, 'groups', 1)
        kernel_ops = (cin // groups) * kh * kw
        ops = n * h * w * cout * kernel_ops
        bops += int(ops)
        _accumulate_layer_ops(m, ops, 'BOPs')
    def hook_conv1d(m, inp, out):
        nonlocal flops
        # out: N, Cout, L
        try:
            n, cout, l = out.shape
        except Exception:
            return
        k = (m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0])
        cin = m.in_channels
        groups = getattr(m, 'groups', 1)
        kernel_ops = (cin // groups) * k
        ops = n * l * cout * kernel_ops
        flops += int(ops)
        _accumulate_layer_ops(m, ops, 'FLOPs')
    def hook_conv2d(m, inp, out):
        nonlocal flops
        # out: N, Cout, H, W
        try:
            n, cout, h, w = out.shape
        except Exception:
            return
        kh, kw = (m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size))
        cin = m.in_channels
        groups = getattr(m, 'groups', 1)
        kernel_ops = (cin // groups) * kh * kw
        ops = n * h * w * cout * kernel_ops
        flops += int(ops)
        _accumulate_layer_ops(m, ops, 'FLOPs')
    def hook_convtranspose2d(m, inp, out):
        nonlocal flops
        try:
            n, cout, h, w = out.shape
        except Exception:
            return
        kh, kw = (m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size))
        cin = m.in_channels
        groups = getattr(m, 'groups', 1)
        kernel_ops = (cin // groups) * kh * kw
        ops = n * h * w * cout * kernel_ops
        flops += int(ops)
        _accumulate_layer_ops(m, ops, 'FLOPs')
    def hook_convtranspose1d(m, inp, out):
        nonlocal flops
        try:
            n, cout, l = out.shape
        except Exception:
            return
        k = (m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0])
        cin = m.in_channels
        groups = getattr(m, 'groups', 1)
        kernel_ops = (cin // groups) * k
        ops = n * l * cout * kernel_ops
        flops += int(ops)
    def hook_Fconvtranspose2d(m, inp, out):
        nonlocal bops
        try:
            n, cout, h, w = out.shape
        except Exception:
            return
        kh, kw = (m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size))
        cin = m.in_channels
        groups = getattr(m, 'groups', 1)
        kernel_ops = (cin // groups) * kh * kw
        ops = n * h * w * cout * kernel_ops
        bops += int(ops)
        _accumulate_layer_ops(m, ops, 'BOPs')
    def hook_Fconv1d(m, inp, out):
        nonlocal bops
        try:
            n, cout, l = out.shape
        except Exception:
            return
        k = (m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0])
        cin = m.in_channels
        groups = getattr(m, 'groups', 1)
        kernel_ops = (cin // groups) * k
        ops = n * l * cout * kernel_ops
        bops += int(ops)
        _accumulate_layer_ops(m, ops, 'BOPs')
    def hook_linear(m, inp, out):
        nonlocal flops
        try:
            batch = out.shape[0]
        except Exception:
            batch = 1
        ops = int(batch) * int(m.in_features) * int(m.out_features)
        flops += ops
        _accumulate_layer_ops(m, ops, 'FLOPs')
    def hook_Flinear(m, inp, out):
        nonlocal bops
        try:
            batch = out.shape[0]
        except Exception:
            batch = 1
        ops = int(batch) * int(m.in_features) * int(m.out_features)
        bops += ops
        _accumulate_layer_ops(m, ops, 'BOPs')

    def hook_pool_like(m, inp, out):
        nonlocal flops
        # 简化估计：每个输出元素 ~ kernel_h * kernel_w 次比较/加法
        try:
            n, c, h, w = out.shape
        except Exception:
            return
        k = getattr(m, 'kernel_size', 1)
        if isinstance(k, tuple):
            kh, kw = k
        else:
            kh, kw = (k, k)
        ops = n * c * h * w * kh * kw
        flops += int(ops)
        _accumulate_layer_ops(m, ops, 'FLOPs')

    def hook_elementwise(m, inp, out):
        nonlocal flops
        try:
            ops = out.numel()
        except Exception:
            return
        flops += int(ops)
        _accumulate_layer_ops(m, ops, 'FLOPs')

    hooks = []
    custom_binary_layer_count = 0
    # 记录已注册层的具体名称
    hook_names = {
        'HardBinaryConv': [],
        'RBOConv': [],
        'HardBinaryConvTranspose2d': [],
        'BiLinear': [],
        'Conv1d': [],
        'Conv2d': [],
        'ConvTranspose1d': [],
        'ConvTranspose2d': [],
        'Linear': [],
        'Pool': [],
        'Elementwise': []
    }
    for mod_name, mod in model.named_modules():
        # 记录模块名称，供hook中回溯
        try:
            setattr(mod, '_hook_name', mod_name)
        except Exception:
            pass
        # 先检查自定义二值化层（这些层计入BOPs）
        # 注意：需要先检查自定义层，因为BiLinear继承自torch.nn.Linear
        # 如果先检查torch.nn.Linear，BiLinear实例会被错误地统计为FLOPs
        if _HAS_HARD_BINARY_CONV:
            if HardBinaryConv is not None and isinstance(mod, HardBinaryConv):
                hooks.append(mod.register_forward_hook(hook_Fconv2d))
                custom_binary_layer_count += 1
                hook_counts['HardBinaryConv'] += 1
                hook_names['HardBinaryConv'].append(mod_name)
                continue
            if RBOConv is not None and isinstance(mod, RBOConv):
                hooks.append(mod.register_forward_hook(hook_Fconv2d))
                custom_binary_layer_count += 1
                hook_counts['RBOConv'] += 1
                hook_names['RBOConv'].append(mod_name)
                continue
            if HardBinaryConvTranspose2d is not None and isinstance(mod, HardBinaryConvTranspose2d):
                hooks.append(mod.register_forward_hook(hook_Fconvtranspose2d))
                custom_binary_layer_count += 1
                hook_counts['HardBinaryConvTranspose2d'] += 1
                hook_names['HardBinaryConvTranspose2d'].append(mod_name)
                continue
        if _HAS_BILINEAR and BiLinear is not None and isinstance(mod, BiLinear):
            hooks.append(mod.register_forward_hook(hook_Flinear))
            custom_binary_layer_count += 1
            hook_counts['BiLinear'] += 1
            hook_names['BiLinear'].append(mod_name)
            continue
        
        # 再检查标准PyTorch层（这些层计入FLOPs）
        # 注意：BiLinear继承自torch.nn.Linear，但由于上面已经continue，这里不会被捕获
        if isinstance(mod, torch.nn.Conv1d):
            hooks.append(mod.register_forward_hook(hook_conv1d))
            hook_counts['Conv1d'] += 1
            hook_names['Conv1d'].append(mod_name)
        elif isinstance(mod, torch.nn.Conv2d):
            hooks.append(mod.register_forward_hook(hook_conv2d))
            hook_counts['Conv2d'] += 1
            hook_names['Conv2d'].append(mod_name)
        elif isinstance(mod, torch.nn.ConvTranspose1d):
            hooks.append(mod.register_forward_hook(hook_convtranspose1d))
            hook_counts['ConvTranspose1d'] += 1
            hook_names['ConvTranspose1d'].append(mod_name)
        elif isinstance(mod, torch.nn.ConvTranspose2d):
            hooks.append(mod.register_forward_hook(hook_convtranspose2d))
            hook_counts['ConvTranspose2d'] += 1
            hook_names['ConvTranspose2d'].append(mod_name)
        elif isinstance(mod, torch.nn.Linear):
            # 额外检查：确保不是BiLinear（防止导入失败时出错）
            if _HAS_BILINEAR and BiLinear is not None and isinstance(mod, BiLinear):
                # 这不应该被执行到，因为上面已经continue了
                # 但为了安全起见，还是检查一下
                continue
            hooks.append(mod.register_forward_hook(hook_linear))
            hook_counts['Linear'] += 1
            hook_names['Linear'].append(mod_name)
        elif isinstance(mod, (torch.nn.AvgPool2d, torch.nn.AdaptiveAvgPool2d, torch.nn.MaxPool2d)):
            hooks.append(mod.register_forward_hook(hook_pool_like))
            hook_counts['Pool'] += 1
            hook_names['Pool'].append(mod_name)
        elif isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.ReLU, torch.nn.ReLU6, torch.nn.SiLU, torch.nn.GELU)):
            hooks.append(mod.register_forward_hook(hook_elementwise))
            hook_counts['Elementwise'] += 1
            hook_names['Elementwise'].append(mod_name)

    # 调试信息：显示注册了多少自定义层和每种类型的hook数量
    if custom_binary_layer_count >= 0:
        print(f"  检测到 {custom_binary_layer_count} 个自定义二值化层，将统计为BOPs")
        # 打印详细的hook注册信息（仅在检测到自定义层时）
        if custom_binary_layer_count >= 0:
            print(f"  Hook注册详情:")
            for layer_type, count in hook_counts.items():
                if count > 0:
                    print(f"    {layer_type}: {count}")
                    # 同时打印具体名称列表
                    try:
                        names = hook_names.get(layer_type, [])
                        if len(names) > 0:
                            # 缩进并逐项输出
                            print("      - " + "\n      - ".join(names))
                    except Exception:
                        pass

    with torch.no_grad():
        _ = model(input_tensor)

    for h in hooks:
        h.remove()

    # 输出逐层OPS（按从大到小排序）
    try:
        if len(per_layer_ops) > 0:
            print("逐层OPS统计：")
            # 排序
            sorted_items = sorted(per_layer_ops.items(), key=lambda x: x[1]['ops'], reverse=True)
            # 计算列宽
            def _fmt_ops_val(v):
                return _format_ops_count(v)
            rows = [(name, info['type'], _fmt_ops_val(info['ops']), info['kind']) for name, info in sorted_items]
            cols = [
                max(len('Layer'), *(len(r[0]) for r in rows)) if rows else len('Layer'),
                max(len('Type'), *(len(r[1]) for r in rows)) if rows else len('Type'),
                max(len('OPS'), *(len(r[2]) for r in rows)) if rows else len('OPS'),
                max(len('Kind'), *(len(r[3]) for r in rows)) if rows else len('Kind'),
            ]
            def fmt_row(a,b,c,d):
                return f"| {a.ljust(cols[0])} | {b.ljust(cols[1])} | {c.rjust(cols[2])} | {d.ljust(cols[3])} |"
            sep = f"|{'-'*(cols[0]+2)}|{'-'*(cols[1]+2)}|{'-'*(cols[2]+2)}|{'-'*(cols[3]+2)}|"
            print(fmt_row('Layer','Type','OPS','Kind'))
            print(sep)
            for r in rows:
                print(fmt_row(*r))
            print(sep)
    except Exception:
        pass

    return flops, bops


def profile_model_complexity(model, input_size=224, batch_size=1):
    """分析模型复杂度（参数量和FLOPs）"""
    device = next(model.parameters()).device
    
    # 创建输入张量
    if args.regressor == 'pymaf_net':
        # PyMAF需要224x224的输入
        input_tensor = torch.randn(batch_size, 3, input_size, input_size).to(device)
    else:
        # HMR也需要224x224的输入
        input_tensor = torch.randn(batch_size, 3, input_size, input_size).to(device)
    
    print(f"\n{'='*60}")
    print(f"模型复杂度分析")
    print(f"{'='*60}")
    
    # 1. 参数量统计
    param_stats = count_parameters(model)
    print(f"参数量统计:")
    print(f"  总参数量: {param_stats['total']:,}")
    print(f"  可训练参数: {param_stats['trainable']:,}")
    print(f"  浮点参数: {param_stats['float']:,}")
    print(f"  二值参数: {param_stats['binary']:,}")
    
    if param_stats['binary'] > 0:
        binary_ratio = param_stats['binary'] / param_stats['total'] * 100
        print(f"  二值化比例: {binary_ratio:.2f}%")
    
    # 2. FLOPs统计
    try:
        # 使用thop库计算FLOPs
        flops, params = profile(model, inputs=(input_tensor,), verbose=False)
        flops, params = clever_format([flops, params], "%.3f")
        print(f"FLOPs统计 (thop):")
        print(f"  FLOPs: {flops}")
        print(f"  参数量: {params}")
    except Exception as e:
        print(f"thop计算FLOPs失败: {e}")
    
    # 2.1 使用 pthflops 统计 FLOPs/BOPs（如可用）
    flops_pth, bops_pth = profile_ops_with_pthflops(model, input_tensor)
    # 无论 pthflops 是否成功，都使用 runtime hooks 统计 BOPs（因为 pthflops 可能无法识别自定义层）
    try:
        rt_flops, rt_bops = profile_ops_runtime_hooks(model, input_tensor)
        print("OPS统计 (runtime hooks):")
        print(f"  FLOPs: {_format_ops_count(rt_flops)}")
        print(f"  BOPs: {_format_ops_count(rt_bops)}")
        print(f"  总OPS: {_format_ops_count(rt_flops + rt_bops)}")
    except Exception as e:
        print(f"runtime hooks 统计OPS失败: {e}")

    # 3. 二值化操作统计
    # 若 pthflops 不可用，则退化为自定义的钩子统计
    if flops_pth is None and param_stats['binary'] > 0:
        binary_ops, float_ops = count_binary_operations(model, input_tensor)
        print(f"操作统计:")
        print(f"  二值操作: {binary_ops:,}")
        print(f"  浮点操作: {float_ops:,}")
        total_ops = binary_ops + float_ops
        if total_ops > 0:
            binary_ops_ratio = binary_ops / total_ops * 100
            print(f"  二值操作比例: {binary_ops_ratio:.2f}%")
    
    # 4. 推理时间测试
    print(f"推理时间测试:")
    model.eval()
    warmup_steps = 10
    test_steps = 50
    
    # 预热
    with torch.no_grad():
        for _ in range(warmup_steps):
            if args.regressor == 'pymaf_net':
                model(input_tensor)
            else:
                model(input_tensor)
    
    # 测试推理时间
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(test_steps):
            if args.regressor == 'pymaf_net':
                model(input_tensor)
            else:
                model(input_tensor)
    
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    end_time = time.time()
    
    avg_time = (end_time - start_time) / test_steps
    fps = 1.0 / avg_time
    print(f"  平均推理时间: {avg_time*1000:.2f} ms")
    print(f"  FPS: {fps:.2f}")
    
    print(f"{'='*60}\n")
    
    return {
        'params': param_stats,
        'flops': flops if 'flops' in locals() else None,
        'inference_time': avg_time,
        'fps': fps
    }


def print_model_layer_params(model):
    """按层统计并打印参数量（总参数与可训练参数），以表格形式输出。
    统计规则：参数归属其直接注册的模块（不计入祖先模块）。
    """
    # 计算每个模块直接持有的参数量
    total_params_by_module = {}
    trainable_params_by_module = {}

    for name, param in model.named_parameters(recurse=True):
        if '.' in name:
            module_name = name.rsplit('.', 1)[0]
        else:
            module_name = ''  # 根模块
        total_params_by_module[module_name] = total_params_by_module.get(module_name, 0) + param.numel()
        if param.requires_grad:
            trainable_params_by_module[module_name] = trainable_params_by_module.get(module_name, 0) + param.numel()

    # 构建表格数据，保持与 named_modules 的遍历顺序
    rows = []
    grand_total = 0
    grand_trainable = 0
    for module_name, module in model.named_modules():
        mod_total = total_params_by_module.get(module_name, 0)
        mod_trainable = trainable_params_by_module.get(module_name, 0)
        grand_total += mod_total
        grand_trainable += mod_trainable
        display_name = module_name if module_name != '' else '(root)'
        module_type = module.__class__.__name__
        rows.append((display_name, module_type, mod_total, mod_trainable))

    # 打印为 Markdown 风格表格
    print("\n参数按层统计表 (每层直接持有参数，单位: M，<1M保持原值)：")
    header = ["Layer", "Type", "Params", "Trainable"]
    # 计算列宽以对齐输出
    def _fmt_param(val):
        return f"{val:,}" if val < 1e6 else f"{(val/1e6):.3f}M"

    col_widths = [
        max(len(header[0]), *(len(r[0]) for r in rows)),
        max(len(header[1]), *(len(r[1]) for r in rows)),
        max(len(header[2]), *(len(_fmt_param(r[2])) for r in rows)),
        max(len(header[3]), *(len(_fmt_param(r[3])) for r in rows)),
    ]

    def _fmt_row(c0, c1, c2, c3):
        return f"| {str(c0).ljust(col_widths[0])} | {str(c1).ljust(col_widths[1])} | {str(c2).rjust(col_widths[2])} | {str(c3).rjust(col_widths[3])} |"

    sep = f"|{'-'*(col_widths[0]+2)}|{'-'*(col_widths[1]+2)}|{'-'*(col_widths[2]+2)}|{'-'*(col_widths[3]+2)}|"
    print(_fmt_row(*header))
    print(sep)
    for r in rows:
        print(_fmt_row(r[0], r[1], _fmt_param(r[2]), _fmt_param(r[3])))
    print(sep)
    print(_fmt_row("TOTAL", "-", _fmt_param(grand_total), _fmt_param(grand_trainable)))
    print()


def run_evaluation(model, dataset):
    """在论文中报告的数据集和指标上运行评估。 """

    # 从命令行参数中获取相关设置
    shuffle = args.shuffle
    log_freq = args.log_freq
    batch_size = args.batch_size
    dataset_name = args.dataset
    result_file = args.result_file
    num_workers = args.num_workers
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    # 将模型转移到GPU
    model.to(device)

    # 打印按层参数统计表
    if not args.skip_layer_stats:
        try:
            print_model_layer_params(model)
        except Exception as e:
            print(f"逐层参数统计失败: {e}")

    # 如果需要分析模型复杂度
    if args.profile_model:
        # 固定以 1x3x224x224 作为复杂度与OPS统计的输入尺寸
        profile_model_complexity(model, args.input_size, 1)

    # 加载SMPL模型
    smpl_neutral = SMPL(path_config.SMPL_MODEL_DIR, create_transl=False).to(device)
    smpl_male = SMPL(path_config.SMPL_MODEL_DIR, gender='male', create_transl=False).to(device)
    smpl_female = SMPL(path_config.SMPL_MODEL_DIR, gender='female', create_transl=False).to(device)

    # 初始化部分渲染器
    # renderer = PartRenderer()
    renderer = None

    # 用于H36m关节的回归器
    J_regressor = torch.from_numpy(np.load(path_config.JOINT_REGRESSOR_H36M)).float()

    # 是否保存结果
    save_results = result_file is not None
    # 如果保存结果，则禁用数据打乱
    if save_results:
        shuffle = False
    # 创建数据加载器
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

    # 初始化姿态指标
    # 非参数化和参数化形状的MPJPE和重建误差
    mpjpe = np.zeros(len(dataset))
    recon_err = np.zeros(len(dataset))
    pve = np.zeros(len(dataset))

    # 初始化遮罩和部分指标
    # 准确率
    accuracy = 0.
    parts_accuracy = 0.
    # 真阳性、假阳性、假阴性
    tp = np.zeros((2, 1))
    fp = np.zeros((2, 1))
    fn = np.zeros((2, 1))
    parts_tp = np.zeros((7, 1))
    parts_fp = np.zeros((7, 1))
    parts_fn = np.zeros((7, 1))
    # 像素计数器
    pixel_count = 0
    parts_pixel_count = 0

    # 存储SMPL参数
    smpl_pose = np.zeros((len(dataset), 72))
    smpl_betas = np.zeros((len(dataset), 10))
    smpl_camera = np.zeros((len(dataset), 3))
    pred_joints = np.zeros((len(dataset), 17, 3))
    action_idxes = {}
    idx_counter = 0
    # 对于每个动作
    act_PVE = {}
    act_MPJPE = {}
    act_paMPJPE = {}

    # 根据数据集选择适当的评估指标
    eval_pose = False
    eval_masks = False
    eval_parts = False
    if dataset_name in ['h36m-p1', 'h36m-p2', 'h36m-p2-mosh', '3dpw', 'mpi-inf-3dhp', '3doh50k']:
        eval_pose = True
    elif dataset_name == 'lsp':
        eval_masks = True
        eval_parts = True
        annot_path = path_config.DATASET_FOLDERS['upi-s1h']

    # 根据数据集选择关节映射器
    joint_mapper_h36m = constants.H36M_TO_J17 if dataset_name == 'mpi-inf-3dhp' else constants.H36M_TO_J14
    joint_mapper_gt = constants.J24_TO_J17 if dataset_name == 'mpi-inf-3dhp' else constants.J24_TO_J14

    # 遍历整个数据集
    cnt = 0
    results_dict = {'id': [], 'pred': [], 'pred_pa': [], 'gt': []}
    processed_count = 0
    for step, batch in enumerate(tqdm(data_loader, desc='Eval', total=len(data_loader))):
        # 从批处理中获取真实标注
        gt_pose = batch['pose'].to(device)
        gt_betas = batch['betas'].to(device)
        gt_smpl_out = smpl_neutral(betas=gt_betas, body_pose=gt_pose[:, 3:], global_orient=gt_pose[:, :3])
        gt_vertices_nt = gt_smpl_out.vertices
        images = batch['img'].to(device)
        gender = batch['gender'].to(device)
        curr_batch_size = images.shape[0]
        batch_start = step * batch_size
        batch_end = batch_start + curr_batch_size

        # 如果需要保存结果，则处理图像名称以获取ID
        if save_results:
            s_id = np.array([int(item.split('/')[-3][-1]) for item in batch['imgname']]) * 10000
            s_id += np.array([int(item.split('/')[-1][4:-4]) for item in batch['imgname']])
            results_dict['id'].append(s_id)

        # 如果是h36m-p2数据集，则进一步处理动作信息
        if dataset_name == 'h36m-p2':
            action = [im_path.split('/')[-1].split('.')[0].split('_')[1] for im_path in batch['imgname']]
            for act_i in range(len(action)):
                if action[act_i] in action_idxes:
                    action_idxes[action[act_i]].append(idx_counter + act_i)
                else:
                    action_idxes[action[act_i]] = [idx_counter + act_i]
            idx_counter += len(action)

        # 关闭梯度计算，因为我们这里只进行推理
        with torch.no_grad():
            # 根据选择的回归器类型调用相应的模型进行推理
            if args.regressor == 'hmr':
                # HMR模型返回的是旋转矩阵（rotmat）、Beta参数（betas）和相机参数（camera）
                pred_rotmat, pred_betas, pred_camera = model(images)
                # 输出预测结果的形状：旋转矩阵为[32, 24, 3, 3]，Beta参数为[32, 10]，相机参数为[32, 3]
            elif args.regressor == 'pymaf_net':
                # PyMAF模型返回的是一个字典，从中提取旋转矩阵、Beta参数和相机参数
                preds_dict, _ = model(images)
                pred_rotmat = preds_dict['smpl_out'][-1]['rotmat'].contiguous().view(-1, 24, 3, 3)
                pred_betas = preds_dict['smpl_out'][-1]['theta'][:, 3:13].contiguous()
                pred_camera = preds_dict['smpl_out'][-1]['theta'][:, :3].contiguous()

            # 使用预测的Beta参数、旋转矩阵和全局方向来生成SMPL中立模型的顶点
            pred_output = smpl_neutral(betas=pred_betas, body_pose=pred_rotmat[:,1:], global_orient=pred_rotmat[:,0].unsqueeze(1), pose2rot=False)
            pred_vertices = pred_output.vertices

        # 如果需要保存结果，则将预测的旋转矩阵、Beta参数和相机参数转换为numpy数组并保存
        if save_results:
            # 为旋转矩阵添加一个额外的维度以匹配后续操作
            rot_pad = torch.tensor([0,0,1], dtype=torch.float32, device=device).view(1,3,1)
            rotmat = torch.cat((pred_rotmat.view(-1, 3, 3), rot_pad.expand(curr_batch_size * 24, -1, -1)), dim=-1)
            # 将旋转矩阵转换为角度轴表示
            pred_pose = tgm.rotation_matrix_to_angle_axis(rotmat).contiguous().view(-1, 72)
            # 将预测的结果存储到numpy数组中
            smpl_pose[batch_start:batch_end, :] = pred_pose.cpu().numpy()
            smpl_betas[batch_start:batch_end, :]  = pred_betas.cpu().numpy()
            smpl_camera[batch_start:batch_end, :]  = pred_camera.cpu().numpy()

        # 评估3D姿态
        if eval_pose:
            # 广播J_regressor以匹配预测顶点的形状
            J_regressor_batch = J_regressor[None, :].expand(pred_vertices.shape[0], -1, -1).to(device)
            # 获取14个地面真实关节
            if 'h36m' in dataset_name or 'mpi-inf' in dataset_name or '3doh50k' in dataset_name:
                gt_keypoints_3d = batch['pose_3d'].to(device)
                gt_keypoints_3d = gt_keypoints_3d[:, joint_mapper_gt, :-1]
            # 对于3DPW数据集，从渲染的形状中获取14个共同关节
            else:
                gt_vertices = smpl_male(global_orient=gt_pose[:,:3], body_pose=gt_pose[:,3:], betas=gt_betas).vertices 
                gt_vertices_female = smpl_female(global_orient=gt_pose[:,:3], body_pose=gt_pose[:,3:], betas=gt_betas).vertices 
                gt_vertices[gender==1, :, :] = gt_vertices_female[gender==1, :, :]
                gt_keypoints_3d = torch.matmul(J_regressor_batch, gt_vertices)
                gt_pelvis = gt_keypoints_3d[:, [0],:].clone()
                gt_keypoints_3d = gt_keypoints_3d[:, joint_mapper_h36m, :]
                gt_keypoints_3d = gt_keypoints_3d - gt_pelvis

            # 计算每个顶点的预测误差
            if '3dpw' in dataset_name:
                per_vertex_error = torch.sqrt(((pred_vertices - gt_vertices) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy()
            else:
                per_vertex_error = torch.sqrt(((pred_vertices - gt_vertices_nt) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy()
            pve[batch_start:batch_end] = per_vertex_error

            # 从预测的顶点中获取14个预测关节
            pred_keypoints_3d = torch.matmul(J_regressor_batch, pred_vertices)
            if save_results:
                pred_joints[batch_start:batch_end, :, :]  = pred_keypoints_3d.cpu().numpy()
            pred_pelvis = pred_keypoints_3d[:, [0],:].clone()
            pred_keypoints_3d = pred_keypoints_3d[:, joint_mapper_h36m, :]
            pred_keypoints_3d = pred_keypoints_3d - pred_pelvis

            # 计算绝对误差（MPJPE）
            error = torch.sqrt(((pred_keypoints_3d - gt_keypoints_3d) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy()
            mpjpe[batch_start:batch_end] = error

            # 计算重投影误差（Reconstruction Error）
            r_error, pred_keypoints_3d_pa = reconstruction_error(pred_keypoints_3d.cpu().numpy(), gt_keypoints_3d.cpu().numpy(), reduction=None)
            recon_err[batch_start:batch_end] = r_error

            # 如果需要保存结果，则将地面真实关节、预测关节和对齐后的预测关节保存到结果字典中
            if save_results:
                results_dict['gt'].append(gt_keypoints_3d.cpu().numpy())
                results_dict['pred'].append(pred_keypoints_3d.cpu().numpy())
                results_dict['pred_pa'].append(pred_keypoints_3d_pa)

        # 如果需要可视化演示，则对预测结果进行可视化处理
        if args.vis_demo:
            # 提取图像名称以便后续保存
            imgnames = [i_n.split('/')[-1] for i_n in batch['imgname']]

            # 对于HMR模型，IUV预测结果为None
            if args.regressor == 'hmr':
                iuv_pred = None

            # 对图像进行归一化处理以便可视化
            images_vis = images * torch.tensor([0.229, 0.224, 0.225], device=images.device).reshape(1, 3, 1, 1)
            images_vis = images_vis + torch.tensor([0.485, 0.456, 0.406], device=images.device).reshape(1, 3, 1, 1)
            # 调用可视化函数生成并保存包含SMPL预测结果的图像
            vis_smpl_iuv(images_vis.cpu().numpy(), pred_camera.cpu().numpy(), pred_output.vertices.cpu().numpy(),
                        smpl_neutral.faces, iuv_pred, 100 * per_vertex_error, imgnames,
                        os.path.join('./notebooks/output/demo_results', dataset_name, args.checkpoint.split('/')[-3]), args)

        # 如果需要评估遮罩或身体部分，渲染遮罩和部分图像
        if (eval_masks or eval_parts) and (renderer is not None):
            mask, parts = renderer(pred_vertices, pred_camera)
        # 评估遮罩（针对LSP数据集）
        if eval_masks:
            # 提取图像的中心点、缩放比例和原始形状以便后续处理
            center = batch['center'].cpu().numpy()
            scale = batch['scale'].cpu().numpy()
            orig_shape = batch['orig_shape'].cpu().numpy()
            for i in range(curr_batch_size):
                # 将渲染的遮罩转换回原始图像的分辨率
                pred_mask = uncrop(mask[i].cpu().numpy(), center[i], scale[i], orig_shape[i]) > 0
                # 加载地面真实的遮罩
                gt_mask = cv2.imread(os.path.join(annot_path, batch['maskname'][i]), 0) > 0
                # 计算遮罩预测的准确性
                accuracy += (gt_mask == pred_mask).sum()
                pixel_count += np.prod(np.array(gt_mask.shape))
                # 计算每个类别的真阳性（TP）、假阳性（FP）和假阴性（FN）
                for c in range(2):
                    cgt = gt_mask == c
                    cpred = pred_mask == c
                    tp[c] += (cgt & cpred).sum()
                    fp[c] +=  (~cgt & cpred).sum()
                    fn[c] +=  (cgt & ~cpred).sum()
                # 计算F1分数
                f1 = 2 * tp / (2 * tp + fp + fn)

        # 对于LSP数据集的部分评估
        if eval_parts:
            # 从批次数据中获取中心点、缩放比例和原始图像形状，并转换为CPU上的numpy数组
            center = batch['center'].cpu().numpy()
            scale = batch['scale'].cpu().numpy()
            orig_shape = batch['orig_shape'].cpu().numpy()
            for i in range(curr_batch_size):
                # 对预测的部分进行反裁剪，恢复到原始图像尺寸
                pred_parts = uncrop(parts[i].cpu().numpy().astype(np.uint8), center[i], scale[i], orig_shape[i])
                # 根据路径加载真实的部分分割标签
                gt_parts = cv2.imread(os.path.join(annot_path, batch['partname'][i]), 0)
                # 对预测结果和真实标签进行逐类评估（共有6个部分加上背景）
                for c in range(7):
                   cgt = gt_parts == c  # 真实标签中等于当前类别的部分
                   cpred = pred_parts == c  # 预测结果中等于当前类别的部分
                   cpred[gt_parts == 255] = 0  # 忽略真实标签中值为255的部分（可能是无效区域）
                   parts_tp[c] += (cgt & cpred).sum()  # 计算True Positives
                   parts_fp[c] += (~cgt & cpred).sum()  # 计算False Positives
                   parts_fn[c] += (cgt & ~cpred).sum()  # 计算False Negatives
                gt_parts[gt_parts == 255] = 0  # 在计算整体准确率时，忽略真实标签中的无效区域
                pred_parts[pred_parts == 255] = 0  # 在计算整体准确率时，忽略预测结果中的无效区域
                # 计算每个类别的F1分数
                parts_f1 = 2 * parts_tp / (2 * parts_tp + parts_fp + parts_fn)
                # 累加预测正确的像素数
                parts_accuracy += (gt_parts == pred_parts).sum()
                # 计算总的像素数
                parts_pixel_count += np.prod(np.array(gt_parts.shape))

        # 在每个日志频率步数时打印中间结果
        if step % log_freq == log_freq - 1:
            if eval_pose:
                # 打印平均的MPJPE（毫米为单位）
                print('MPJPE: ' + str(1000 * mpjpe[:batch_end].mean()))
                # 打印重构误差的平均值（毫米为单位）
                print('Reconstruction Error: ' + str(1000 * recon_err[:batch_end].mean()))
                print()

        processed_count = batch_end
        if args.max_batches is not None and (step + 1) >= args.max_batches:
            print(f'达到 --max_batches={args.max_batches}，提前结束评测。')
            break
            if eval_masks:
                # 打印掩码的平均准确率
                print('Accuracy: ', accuracy / pixel_count)
                # 打印掩码的平均F1分数
                print('F1: ', f1.mean())
                print()
            if eval_parts:
                # 打印身体部分预测的平均准确率
                print('Parts Accuracy: ', parts_accuracy / parts_pixel_count)
                # 打印身体部分预测的平均F1分数（包括背景）
                print('Parts F1 (BG): ', parts_f1[[0,1,2,3,4,5,6]].mean())
                print()

    # 如果设置了保存结果，则将预测的关节位置、姿态、Beta参数和相机参数保存到文件中
    if save_results:
        # 使用numpy保存预测结果
        np.savez(result_file, pred_joints=pred_joints, pose=smpl_pose, betas=smpl_betas, camera=smpl_camera)
        # 将结果字典中的各项结果进行拼接
        for k in results_dict.keys():
            results_dict[k] = np.concatenate(results_dict[k])
            # 打印每个结果项的名称及其形状
            print(k, results_dict[k].shape)
        
        # 使用scipy.io保存为.mat格式文件，便于在MATLAB中使用
        scipy.io.savemat(result_file +'.mat', results_dict)

    # 打印最终评估结果
    print('*** 最终结果 ***')
    try:
        # 打印检查点路径的最后三部分以及数据集名称
        print(os.path.split(args.checkpoint)[-3:], args.dataset)
    except:
        pass
    if eval_pose:
        if processed_count == 0:
            raise RuntimeError('没有完成任何batch，无法计算评测指标。')
        pve_eval = pve[:processed_count]
        mpjpe_eval = mpjpe[:processed_count]
        recon_err_eval = recon_err[:processed_count]
        # 打印平均的PVE（毫米为单位）
        pve_mm = float(1000 * pve_eval.mean())
        mpjpe_mm = float(1000 * mpjpe_eval.mean())
        recon_err_mm = float(1000 * recon_err_eval.mean())
        print('PVE: ' + str(pve_mm))
        # 打印平均的MPJPE（毫米为单位）
        print('MPJPE: ' + str(mpjpe_mm))
        # 打印平均的重构误差（毫米为单位）
        print('Reconstruction Error: ' + str(recon_err_mm))
        print()
    else:
        pve_mm = None
        mpjpe_mm = None
        recon_err_mm = None
    if eval_masks:
        # 打印掩码的平均准确率
        print('Accuracy: ', accuracy / pixel_count)
        # 打印掩码的平均F1分数
        print('F1: ', f1.mean())
        print()
    if eval_parts:
        # 打印身体部分预测的平均准确率
        print('Parts Accuracy: ', parts_accuracy / parts_pixel_count)
        # 打印身体部分预测的平均F1分数（包括背景）
        print('Parts F1 (BG): ', parts_f1[[0,1,2,3,4,5,6]].mean())
        print()

    # 如果数据集是h36m-p2，则说明PVE不可用，并提供使用h36m-p2-mosh来评估PVE的建议
    if dataset_name == 'h36m-p2':
        print('注意: h36m-p2数据集不提供PVE评估。要评估PVE，请使用h36m-p2-mosh数据集。')
        for act in action_idxes:
            act_idx = action_idxes[act]  # 获取每个动作的索引列表
            act_pve = [pve[i] for i in act_idx]  # 提取每个动作的PVE值
            act_errors = [mpjpe[i] for i in act_idx]  # 提取每个动作的MPJPE值
            act_errors_pa = [recon_err[i] for i in act_idx]  # 提取每个动作的重构误差值

            # 计算每个动作的平均MPJPE、重构误差和PVE，并以毫米为单位
            act_errors_mean = np.mean(np.array(act_errors)) * 1000.
            act_errors_pa_mean = np.mean(np.array(act_errors_pa)) * 1000.
            act_pve_mean = np.mean(np.array(act_pve)) * 1000.
            act_MPJPE[act] = act_errors_mean
            act_paMPJPE[act] = act_errors_pa_mean
            act_PVE[act] = act_pve_mean

        act_err_info = ['动作误差']  # 初始化包含动作误差信息的列表
        act_row = [str(act_paMPJPE[act]) for act in action_idxes] + [act for act in action_idxes]  # 构造包含每个动作的平均PA MPJPE和动作名称的列表
        act_err_info.extend(act_row)  # 将动作误差信息添加到列表中
        print(act_err_info)  # 打印动作误差信息
    else:
        act_row = None  # 如果不是h36m-p2数据集，则不进行动作误差信息的打印

    return {
        'pve': pve_mm,
        'mpjpe': mpjpe_mm,
        'reconstruction_error': recon_err_mm,
        'dataset': dataset_name,
    }


def check_expected_metrics(metrics, args):
    """Compare current evaluation metrics with paper-reported values."""
    checks = [
        ('PVE', metrics.get('pve'), args.expected_pve),
        ('MPJPE', metrics.get('mpjpe'), args.expected_mpjpe),
        ('Reconstruction Error', metrics.get('reconstruction_error'), args.expected_recon_error),
    ]
    enabled = [item for item in checks if item[2] is not None]
    if not enabled:
        return

    print('*** 论文指标一致性检查 ***')
    failed = []
    for name, actual, expected in enabled:
        if actual is None:
            print(f'{name}: 当前数据集未计算该指标')
            failed.append(name)
            continue
        diff = abs(actual - expected)
        ok = diff <= args.tolerance_mm
        status = 'OK' if ok else 'FAIL'
        print(f'{name}: actual={actual:.2f}mm, expected={expected:.2f}mm, diff={diff:.2f}mm [{status}]')
        if not ok:
            failed.append(name)
    if failed:
        raise SystemExit(f'指标与论文结果差异超过 {args.tolerance_mm:.2f}mm: {", ".join(failed)}')


def load_checkpoint_state_dict(checkpoint_path):
    """Load either a training checkpoint or a pure PyTorch state_dict."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if isinstance(checkpoint, dict):
        for key in ('model', 'state_dict', 'model_state_dict'):
            if key in checkpoint:
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise TypeError(f'checkpoint格式不支持: {type(checkpoint)}')

    if all(str(key).startswith('module.') for key in checkpoint.keys()):
        checkpoint = {key[len('module.'):]: value for key, value in checkpoint.items()}
    return checkpoint

if __name__ == '__main__':
    # 解析命令行参数
    args = parser.parse_args()
    parse_args(args)

    # 根据配置选择使用pymaf_net或hmr模型
    if args.regressor == 'pymaf_net':
        model = pymaf_net(path_config.SMPL_MEAN_PARAMS, pretrained=False)
    elif args.regressor == 'hmr':
        model = hmr(path_config.SMPL_MEAN_PARAMS)

    # 如果提供了预训练模型的检查点，则加载模型参数
    if args.checkpoint is not None:
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError(f'找不到checkpoint: {args.checkpoint}')
        state_dict = load_checkpoint_state_dict(args.checkpoint)
        incompatible = model.load_state_dict(state_dict, strict=False)  # 加载模型状态字典
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        unexpected_not_allowed = [key for key in unexpected if not key.endswith('.hadamard')]
        if missing or unexpected_not_allowed:
            raise RuntimeError(
                'checkpoint结构不匹配: '
                f'missing={missing}, unexpected_not_allowed={unexpected_not_allowed}'
            )
        if unexpected:
            print(f'checkpoint加载提示: 忽略 {len(unexpected)} 个旧版Hadamard缓存key')
        print(f'已加载checkpoint: {args.checkpoint}')

    model.eval()  # 将模型设置为评估模式

    # 设置评估数据集
    dataset = BaseDataset(args, args.dataset, is_train=False)
    if args.dry_run:
        print('dry run完成:')
        print(f'  checkpoint: {args.checkpoint}')
        print(f'  cfg_file: {args.cfg_file}')
        print(f'  dataset: {args.dataset}')
        print(f'  samples: {len(dataset)}')
        raise SystemExit(0)

    # 运行评估函数
    metrics = run_evaluation(model, dataset)
    check_expected_metrics(metrics, args)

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


parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', default=DEFAULT_CHECKPOINT, help='Path to the checkpoint file')
parser.add_argument('--dataset', choices=['h36m-p1', 'h36m-p2', 'h36m-p2-mosh', 'lsp', '3dpw', 'mpi-inf-3dhp', '3doh50k'],
                    default='3dpw', help='Evaluation dataset')
parser.add_argument('--batch_size', default=32, type=int, help='Evaluation batch size')
parser.add_argument('--log_freq', default=50, type=int, help='Intermediate logging frequency')
parser.add_argument('--regressor', type=str, choices=['hmr', 'pymaf_net'], default='pymaf_net', help='SMPL regressor name')
parser.add_argument('--cfg_file', type=str, default=DEFAULT_CFG_FILE, help='Path to the PyMAF config file')
parser.add_argument('--misc', default=None, type=str, nargs="*", help='Additional config overrides')

parser.add_argument('--shuffle', default=False, action='store_true', help='Shuffle evaluation data')
parser.add_argument('--num_workers', default=8, type=int, help='Number of data loading workers')
parser.add_argument('--result_file', default=None, help='Save predictions to an .npz file when set')
parser.add_argument('--eval_pve', default=False, action='store_true', help='Evaluate PVE')
parser.add_argument('--vis_demo', default=False, action='store_true', help='Visualize results')
parser.add_argument('--ratio', default=1, type=int, help='Image scale ratio for visualization')
parser.add_argument('--profile_model', default=False, action='store_true', help='Report model parameters and FLOPs')
parser.add_argument('--input_size', default=224, type=int, help='Input image size for FLOPs calculation')
parser.add_argument('--skip_layer_stats', default=False, action='store_true', help='Skip per-layer parameter table to shorten logs')
parser.add_argument('--expected_pve', default=None, type=float, help='Expected PVE in mm for paper consistency check')
parser.add_argument('--expected_mpjpe', default=None, type=float, help='Expected MPJPE in mm for paper consistency check')
parser.add_argument('--expected_recon_error', default=None, type=float, help='Expected PA-MPJPE/Reconstruction Error in mm for paper consistency check')
parser.add_argument('--tolerance_mm', default=1.0, type=float, help='Metric tolerance in mm for paper consistency check')
parser.add_argument('--dry_run', default=False, action='store_true', help='Only load config, model, checkpoint, and dataset; skip full evaluation')
parser.add_argument('--max_batches', default=None, type=int, help='Maximum number of batches for smoke testing; default evaluates the full dataset')


def count_parameters(model):
    """Count model parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    
    binary_params = 0
    for name, module in model.named_modules():
        if hasattr(module, 'weight') and hasattr(module, 'weight'):
            
            if any(keyword in name.lower() for keyword in ['binary', 'binarize', 'sign', 'quantize','biconv','BiLinear']):
                binary_params += module.weight.numel()
            
            elif hasattr(module, 'BiLinear') and module.binary:
                binary_params += module.weight.numel()
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'binary': binary_params,
        'float': total_params - binary_params
    }


def count_binary_operations(model, input_tensor):
    """Count binary operations"""
    binary_ops = 0
    float_ops = 0
    
    def count_ops_hook(module, input, output):
        nonlocal binary_ops, float_ops
        
        
        is_binary = False
        if hasattr(module, 'weight'):
            
            module_name = module.__class__.__name__.lower()
            if any(keyword in module_name for keyword in ['binary', 'binarize', 'sign', 'quantize']):
                is_binary = True
            
            elif hasattr(module, 'binary') and module.binary:
                is_binary = True
            
            elif hasattr(module, '_get_name'):
                name = module._get_name().lower()
                if any(keyword in name for keyword in ['binary', 'binarize', 'sign', 'quantize']):
                    is_binary = True
        
        if is_binary:
            
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                if isinstance(module, torch.nn.Conv2d):
                    
                    output_size = output.numel() // output.shape[1]
                    kernel_size = module.kernel_size[0] * module.kernel_size[1]
                    binary_ops += output_size * kernel_size * module.in_channels
                else:
                    
                    binary_ops += output.numel() * module.in_features
        else:
            
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                if isinstance(module, torch.nn.Conv2d):
                    output_size = output.numel() // output.shape[1]
                    kernel_size = module.kernel_size[0] * module.kernel_size[1]
                    float_ops += output_size * kernel_size * module.in_channels
                else:
                    float_ops += output.numel() * module.in_features
    
    
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            hook = module.register_forward_hook(count_ops_hook)
            hooks.append(hook)
    
    
    with torch.no_grad():
        if args.regressor == 'pymaf_net':
            model(input_tensor)
        else:
            model(input_tensor)
    
    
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
    """Count FLOPs and BOPs with pthflops.
    Convention: Conv2d entries without the onnx:: prefix are counted as BOPs; all others are counted as FLOPs.
    Return (flops, bops); return (None, None) on failure.
    """
    if pth_count_ops is None:
        return None, None
    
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
            
            if (('Conv2d' in op_name) or ('Linear' in op_name)) and ('onnx::' not in op_name):
                bops += ops_count
            else:
                flops += ops_count
        print("OPS statistics (pthflops):")
        print(f"  FLOPs: {_format_ops_count(flops)}")
        print(f"  BOPs: {_format_ops_count(bops)}")
        print(f"  Total OPS: {_format_ops_count(flops + bops)}")
        return flops, bops
    except Exception as e:
        print(f"pthflops OPS counting failed: {e}")
        return None, None
    finally:
        builtins.abs = _old_abs


def profile_ops_runtime_hooks(model, input_tensor):
    """Count operations with runtime forward hooks to avoid FX Proxy issues.
    Convention: Conv2d/ConvTranspose2d are counted as BOPs; other common layers are counted as FLOPs.
    Return (flops, bops).
    """
    bops = 0
    flops = 0
    
    per_layer_ops = {}

    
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
        
        try:
            setattr(mod, '_hook_name', mod_name)
        except Exception:
            pass
        
        
        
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
            
            if _HAS_BILINEAR and BiLinear is not None and isinstance(mod, BiLinear):
                
                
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

    
    if custom_binary_layer_count >= 0:
        print(f"  Detected {custom_binary_layer_count} custom binary layers; they will be counted as BOPs")
        
        if custom_binary_layer_count >= 0:
            print(f"  Hook registration details:")
            for layer_type, count in hook_counts.items():
                if count > 0:
                    print(f"    {layer_type}: {count}")
                    
                    try:
                        names = hook_names.get(layer_type, [])
                        if len(names) > 0:
                            
                            print("      - " + "\n      - ".join(names))
                    except Exception:
                        pass

    with torch.no_grad():
        _ = model(input_tensor)

    for h in hooks:
        h.remove()

    
    try:
        if len(per_layer_ops) > 0:
            print("Per-layer OPS statistics:")
            
            sorted_items = sorted(per_layer_ops.items(), key=lambda x: x[1]['ops'], reverse=True)
            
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
    """Analyze model complexity (parameters and FLOPs)"""
    device = next(model.parameters()).device
    
    
    if args.regressor == 'pymaf_net':
        
        input_tensor = torch.randn(batch_size, 3, input_size, input_size).to(device)
    else:
        
        input_tensor = torch.randn(batch_size, 3, input_size, input_size).to(device)
    
    print(f"\n{'='*60}")
    print(f"Model complexity analysis")
    print(f"{'='*60}")
    
    
    param_stats = count_parameters(model)
    print(f"Parameter statistics:")
    print(f"  Total parameters: {param_stats['total']:,}")
    print(f"  Trainable parameters: {param_stats['trainable']:,}")
    print(f"  Floating-point parameters: {param_stats['float']:,}")
    print(f"  Binary parameters: {param_stats['binary']:,}")
    
    if param_stats['binary'] > 0:
        binary_ratio = param_stats['binary'] / param_stats['total'] * 100
        print(f"  Binarization ratio: {binary_ratio:.2f}%")
    
    
    try:
        
        flops, params = profile(model, inputs=(input_tensor,), verbose=False)
        flops, params = clever_format([flops, params], "%.3f")
        print(f"FLOPs statistics (thop):")
        print(f"  FLOPs: {flops}")
        print(f"  Parameters: {params}")
    except Exception as e:
        print(f"thop FLOPs counting failed: {e}")
    
    
    flops_pth, bops_pth = profile_ops_with_pthflops(model, input_tensor)
    
    try:
        rt_flops, rt_bops = profile_ops_runtime_hooks(model, input_tensor)
        print("OPS statistics (runtime hooks):")
        print(f"  FLOPs: {_format_ops_count(rt_flops)}")
        print(f"  BOPs: {_format_ops_count(rt_bops)}")
        print(f"  Total OPS: {_format_ops_count(rt_flops + rt_bops)}")
    except Exception as e:
        print(f"runtime hooks OPS counting failed: {e}")

    
    
    if flops_pth is None and param_stats['binary'] > 0:
        binary_ops, float_ops = count_binary_operations(model, input_tensor)
        print(f"Operation statistics:")
        print(f"  Binary operations: {binary_ops:,}")
        print(f"  Floating-point operations: {float_ops:,}")
        total_ops = binary_ops + float_ops
        if total_ops > 0:
            binary_ops_ratio = binary_ops / total_ops * 100
            print(f"  Binary operation ratio: {binary_ops_ratio:.2f}%")
    
    
    print(f"Inference time test:")
    model.eval()
    warmup_steps = 10
    test_steps = 50
    
    
    with torch.no_grad():
        for _ in range(warmup_steps):
            if args.regressor == 'pymaf_net':
                model(input_tensor)
            else:
                model(input_tensor)
    
    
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
    print(f"  Average inference time: {avg_time*1000:.2f} ms")
    print(f"  FPS: {fps:.2f}")
    
    print(f"{'='*60}\n")
    
    return {
        'params': param_stats,
        'flops': flops if 'flops' in locals() else None,
        'inference_time': avg_time,
        'fps': fps
    }


def print_model_layer_params(model):
    """Count and print per-layer parameters, including total and trainable parameters, as a table.
    Counting rule: parameters are assigned to the module that directly registers them, not ancestor modules.
    """
    
    total_params_by_module = {}
    trainable_params_by_module = {}

    for name, param in model.named_parameters(recurse=True):
        if '.' in name:
            module_name = name.rsplit('.', 1)[0]
        else:
            module_name = ''  
        total_params_by_module[module_name] = total_params_by_module.get(module_name, 0) + param.numel()
        if param.requires_grad:
            trainable_params_by_module[module_name] = trainable_params_by_module.get(module_name, 0) + param.numel()

    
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

    
    print("\nPer-layer parameter table (direct module parameters; M for >=1M, raw values otherwise):")
    header = ["Layer", "Type", "Params", "Trainable"]
    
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
    """Run evaluation on the datasets and metrics reported in the paper. """

    
    shuffle = args.shuffle
    log_freq = args.log_freq
    batch_size = args.batch_size
    dataset_name = args.dataset
    result_file = args.result_file
    num_workers = args.num_workers
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    
    model.to(device)

    
    if not args.skip_layer_stats:
        try:
            print_model_layer_params(model)
        except Exception as e:
            print(f"Per-layer parameter statistics failed: {e}")

    
    if args.profile_model:
        
        profile_model_complexity(model, args.input_size, 1)

    
    smpl_neutral = SMPL(path_config.SMPL_MODEL_DIR, create_transl=False).to(device)
    smpl_male = SMPL(path_config.SMPL_MODEL_DIR, gender='male', create_transl=False).to(device)
    smpl_female = SMPL(path_config.SMPL_MODEL_DIR, gender='female', create_transl=False).to(device)

    
    # renderer = PartRenderer()
    renderer = None

    
    J_regressor = torch.from_numpy(np.load(path_config.JOINT_REGRESSOR_H36M)).float()

    
    save_results = result_file is not None
    
    if save_results:
        shuffle = False
    
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

    
    
    mpjpe = np.zeros(len(dataset))
    recon_err = np.zeros(len(dataset))
    pve = np.zeros(len(dataset))

    
    
    accuracy = 0.
    parts_accuracy = 0.
    
    tp = np.zeros((2, 1))
    fp = np.zeros((2, 1))
    fn = np.zeros((2, 1))
    parts_tp = np.zeros((7, 1))
    parts_fp = np.zeros((7, 1))
    parts_fn = np.zeros((7, 1))
    
    pixel_count = 0
    parts_pixel_count = 0

    
    smpl_pose = np.zeros((len(dataset), 72))
    smpl_betas = np.zeros((len(dataset), 10))
    smpl_camera = np.zeros((len(dataset), 3))
    pred_joints = np.zeros((len(dataset), 17, 3))
    action_idxes = {}
    idx_counter = 0
    
    act_PVE = {}
    act_MPJPE = {}
    act_paMPJPE = {}

    
    eval_pose = False
    eval_masks = False
    eval_parts = False
    if dataset_name in ['h36m-p1', 'h36m-p2', 'h36m-p2-mosh', '3dpw', 'mpi-inf-3dhp', '3doh50k']:
        eval_pose = True
    elif dataset_name == 'lsp':
        eval_masks = True
        eval_parts = True
        annot_path = path_config.DATASET_FOLDERS['upi-s1h']

    
    joint_mapper_h36m = constants.H36M_TO_J17 if dataset_name == 'mpi-inf-3dhp' else constants.H36M_TO_J14
    joint_mapper_gt = constants.J24_TO_J17 if dataset_name == 'mpi-inf-3dhp' else constants.J24_TO_J14

    
    cnt = 0
    results_dict = {'id': [], 'pred': [], 'pred_pa': [], 'gt': []}
    processed_count = 0
    for step, batch in enumerate(tqdm(data_loader, desc='Eval', total=len(data_loader))):
        
        gt_pose = batch['pose'].to(device)
        gt_betas = batch['betas'].to(device)
        gt_smpl_out = smpl_neutral(betas=gt_betas, body_pose=gt_pose[:, 3:], global_orient=gt_pose[:, :3])
        gt_vertices_nt = gt_smpl_out.vertices
        images = batch['img'].to(device)
        gender = batch['gender'].to(device)
        curr_batch_size = images.shape[0]
        batch_start = step * batch_size
        batch_end = batch_start + curr_batch_size

        
        if save_results:
            s_id = np.array([int(item.split('/')[-3][-1]) for item in batch['imgname']]) * 10000
            s_id += np.array([int(item.split('/')[-1][4:-4]) for item in batch['imgname']])
            results_dict['id'].append(s_id)

        
        if dataset_name == 'h36m-p2':
            action = [im_path.split('/')[-1].split('.')[0].split('_')[1] for im_path in batch['imgname']]
            for act_i in range(len(action)):
                if action[act_i] in action_idxes:
                    action_idxes[action[act_i]].append(idx_counter + act_i)
                else:
                    action_idxes[action[act_i]] = [idx_counter + act_i]
            idx_counter += len(action)

        
        with torch.no_grad():
            
            if args.regressor == 'hmr':
                
                pred_rotmat, pred_betas, pred_camera = model(images)
                
            elif args.regressor == 'pymaf_net':
                
                preds_dict, _ = model(images)
                pred_rotmat = preds_dict['smpl_out'][-1]['rotmat'].contiguous().view(-1, 24, 3, 3)
                pred_betas = preds_dict['smpl_out'][-1]['theta'][:, 3:13].contiguous()
                pred_camera = preds_dict['smpl_out'][-1]['theta'][:, :3].contiguous()

            
            pred_output = smpl_neutral(betas=pred_betas, body_pose=pred_rotmat[:,1:], global_orient=pred_rotmat[:,0].unsqueeze(1), pose2rot=False)
            pred_vertices = pred_output.vertices

        
        if save_results:
            
            rot_pad = torch.tensor([0,0,1], dtype=torch.float32, device=device).view(1,3,1)
            rotmat = torch.cat((pred_rotmat.view(-1, 3, 3), rot_pad.expand(curr_batch_size * 24, -1, -1)), dim=-1)
            
            pred_pose = tgm.rotation_matrix_to_angle_axis(rotmat).contiguous().view(-1, 72)
            
            smpl_pose[batch_start:batch_end, :] = pred_pose.cpu().numpy()
            smpl_betas[batch_start:batch_end, :]  = pred_betas.cpu().numpy()
            smpl_camera[batch_start:batch_end, :]  = pred_camera.cpu().numpy()

        
        if eval_pose:
            
            J_regressor_batch = J_regressor[None, :].expand(pred_vertices.shape[0], -1, -1).to(device)
            
            if 'h36m' in dataset_name or 'mpi-inf' in dataset_name or '3doh50k' in dataset_name:
                gt_keypoints_3d = batch['pose_3d'].to(device)
                gt_keypoints_3d = gt_keypoints_3d[:, joint_mapper_gt, :-1]
            
            else:
                gt_vertices = smpl_male(global_orient=gt_pose[:,:3], body_pose=gt_pose[:,3:], betas=gt_betas).vertices 
                gt_vertices_female = smpl_female(global_orient=gt_pose[:,:3], body_pose=gt_pose[:,3:], betas=gt_betas).vertices 
                gt_vertices[gender==1, :, :] = gt_vertices_female[gender==1, :, :]
                gt_keypoints_3d = torch.matmul(J_regressor_batch, gt_vertices)
                gt_pelvis = gt_keypoints_3d[:, [0],:].clone()
                gt_keypoints_3d = gt_keypoints_3d[:, joint_mapper_h36m, :]
                gt_keypoints_3d = gt_keypoints_3d - gt_pelvis

            
            if '3dpw' in dataset_name:
                per_vertex_error = torch.sqrt(((pred_vertices - gt_vertices) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy()
            else:
                per_vertex_error = torch.sqrt(((pred_vertices - gt_vertices_nt) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy()
            pve[batch_start:batch_end] = per_vertex_error

            
            pred_keypoints_3d = torch.matmul(J_regressor_batch, pred_vertices)
            if save_results:
                pred_joints[batch_start:batch_end, :, :]  = pred_keypoints_3d.cpu().numpy()
            pred_pelvis = pred_keypoints_3d[:, [0],:].clone()
            pred_keypoints_3d = pred_keypoints_3d[:, joint_mapper_h36m, :]
            pred_keypoints_3d = pred_keypoints_3d - pred_pelvis

            
            error = torch.sqrt(((pred_keypoints_3d - gt_keypoints_3d) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy()
            mpjpe[batch_start:batch_end] = error

            
            r_error, pred_keypoints_3d_pa = reconstruction_error(pred_keypoints_3d.cpu().numpy(), gt_keypoints_3d.cpu().numpy(), reduction=None)
            recon_err[batch_start:batch_end] = r_error

            
            if save_results:
                results_dict['gt'].append(gt_keypoints_3d.cpu().numpy())
                results_dict['pred'].append(pred_keypoints_3d.cpu().numpy())
                results_dict['pred_pa'].append(pred_keypoints_3d_pa)

        
        if args.vis_demo:
            
            imgnames = [i_n.split('/')[-1] for i_n in batch['imgname']]

            
            if args.regressor == 'hmr':
                iuv_pred = None

            
            images_vis = images * torch.tensor([0.229, 0.224, 0.225], device=images.device).reshape(1, 3, 1, 1)
            images_vis = images_vis + torch.tensor([0.485, 0.456, 0.406], device=images.device).reshape(1, 3, 1, 1)
            
            vis_smpl_iuv(images_vis.cpu().numpy(), pred_camera.cpu().numpy(), pred_output.vertices.cpu().numpy(),
                        smpl_neutral.faces, iuv_pred, 100 * per_vertex_error, imgnames,
                        os.path.join('./notebooks/output/demo_results', dataset_name, args.checkpoint.split('/')[-3]), args)

        
        if (eval_masks or eval_parts) and (renderer is not None):
            mask, parts = renderer(pred_vertices, pred_camera)
        
        if eval_masks:
            
            center = batch['center'].cpu().numpy()
            scale = batch['scale'].cpu().numpy()
            orig_shape = batch['orig_shape'].cpu().numpy()
            for i in range(curr_batch_size):
                
                pred_mask = uncrop(mask[i].cpu().numpy(), center[i], scale[i], orig_shape[i]) > 0
                
                gt_mask = cv2.imread(os.path.join(annot_path, batch['maskname'][i]), 0) > 0
                
                accuracy += (gt_mask == pred_mask).sum()
                pixel_count += np.prod(np.array(gt_mask.shape))
                
                for c in range(2):
                    cgt = gt_mask == c
                    cpred = pred_mask == c
                    tp[c] += (cgt & cpred).sum()
                    fp[c] +=  (~cgt & cpred).sum()
                    fn[c] +=  (cgt & ~cpred).sum()
                
                f1 = 2 * tp / (2 * tp + fp + fn)

        
        if eval_parts:
            
            center = batch['center'].cpu().numpy()
            scale = batch['scale'].cpu().numpy()
            orig_shape = batch['orig_shape'].cpu().numpy()
            for i in range(curr_batch_size):
                
                pred_parts = uncrop(parts[i].cpu().numpy().astype(np.uint8), center[i], scale[i], orig_shape[i])
                
                gt_parts = cv2.imread(os.path.join(annot_path, batch['partname'][i]), 0)
                
                for c in range(7):
                   cgt = gt_parts == c  
                   cpred = pred_parts == c  
                   cpred[gt_parts == 255] = 0  
                   parts_tp[c] += (cgt & cpred).sum()  
                   parts_fp[c] += (~cgt & cpred).sum()  
                   parts_fn[c] += (cgt & ~cpred).sum()  
                gt_parts[gt_parts == 255] = 0  
                pred_parts[pred_parts == 255] = 0  
                
                parts_f1 = 2 * parts_tp / (2 * parts_tp + parts_fp + parts_fn)
                
                parts_accuracy += (gt_parts == pred_parts).sum()
                
                parts_pixel_count += np.prod(np.array(gt_parts.shape))

        
        if step % log_freq == log_freq - 1:
            if eval_pose:
                
                print('MPJPE: ' + str(1000 * mpjpe[:batch_end].mean()))
                
                print('Reconstruction Error: ' + str(1000 * recon_err[:batch_end].mean()))
                print()

        processed_count = batch_end
        if args.max_batches is not None and (step + 1) >= args.max_batches:
            print(f'Reached --max_batches={args.max_batches}; stopping evaluation early.')
            break
            if eval_masks:
                
                print('Accuracy: ', accuracy / pixel_count)
                
                print('F1: ', f1.mean())
                print()
            if eval_parts:
                
                print('Parts Accuracy: ', parts_accuracy / parts_pixel_count)
                
                print('Parts F1 (BG): ', parts_f1[[0,1,2,3,4,5,6]].mean())
                print()

    
    if save_results:
        
        np.savez(result_file, pred_joints=pred_joints, pose=smpl_pose, betas=smpl_betas, camera=smpl_camera)
        
        for k in results_dict.keys():
            results_dict[k] = np.concatenate(results_dict[k])
            
            print(k, results_dict[k].shape)
        
        
        scipy.io.savemat(result_file +'.mat', results_dict)

    
    print('*** Final Results ***')
    try:
        
        print(os.path.split(args.checkpoint)[-3:], args.dataset)
    except:
        pass
    if eval_pose:
        if processed_count == 0:
            raise RuntimeError('No batch was processed; evaluation metrics cannot be computed.')
        pve_eval = pve[:processed_count]
        mpjpe_eval = mpjpe[:processed_count]
        recon_err_eval = recon_err[:processed_count]
        
        pve_mm = float(1000 * pve_eval.mean())
        mpjpe_mm = float(1000 * mpjpe_eval.mean())
        recon_err_mm = float(1000 * recon_err_eval.mean())
        print('PVE: ' + str(pve_mm))
        
        print('MPJPE: ' + str(mpjpe_mm))
        
        print('Reconstruction Error: ' + str(recon_err_mm))
        print()
    else:
        pve_mm = None
        mpjpe_mm = None
        recon_err_mm = None
    if eval_masks:
        
        print('Accuracy: ', accuracy / pixel_count)
        
        print('F1: ', f1.mean())
        print()
    if eval_parts:
        
        print('Parts Accuracy: ', parts_accuracy / parts_pixel_count)
        
        print('Parts F1 (BG): ', parts_f1[[0,1,2,3,4,5,6]].mean())
        print()

    
    if dataset_name == 'h36m-p2':
        print('Note: h36m-p2 does not provide PVE evaluation. Use h36m-p2-mosh to evaluate PVE.')
        for act in action_idxes:
            act_idx = action_idxes[act]  
            act_pve = [pve[i] for i in act_idx]  
            act_errors = [mpjpe[i] for i in act_idx]  
            act_errors_pa = [recon_err[i] for i in act_idx]  

            
            act_errors_mean = np.mean(np.array(act_errors)) * 1000.
            act_errors_pa_mean = np.mean(np.array(act_errors_pa)) * 1000.
            act_pve_mean = np.mean(np.array(act_pve)) * 1000.
            act_MPJPE[act] = act_errors_mean
            act_paMPJPE[act] = act_errors_pa_mean
            act_PVE[act] = act_pve_mean

        act_err_info = ['Action error']  
        act_row = [str(act_paMPJPE[act]) for act in action_idxes] + [act for act in action_idxes]  
        act_err_info.extend(act_row)  
        print(act_err_info)  
    else:
        act_row = None  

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

    print('*** Paper Metric Consistency Check ***')
    failed = []
    for name, actual, expected in enabled:
        if actual is None:
            print(f'{name}: This metric is not computed for the current dataset')
            failed.append(name)
            continue
        diff = abs(actual - expected)
        ok = diff <= args.tolerance_mm
        status = 'OK' if ok else 'FAIL'
        print(f'{name}: actual={actual:.2f}mm, expected={expected:.2f}mm, diff={diff:.2f}mm [{status}]')
        if not ok:
            failed.append(name)
    if failed:
        raise SystemExit(f'Metrics differ from the paper results by more than {args.tolerance_mm:.2f}mm: {", ".join(failed)}')


def load_checkpoint_state_dict(checkpoint_path):
    """Load either a training checkpoint or a pure PyTorch state_dict."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if isinstance(checkpoint, dict):
        for key in ('model', 'state_dict', 'model_state_dict'):
            if key in checkpoint:
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise TypeError(f'Unsupported checkpoint format: {type(checkpoint)}')

    if all(str(key).startswith('module.') for key in checkpoint.keys()):
        checkpoint = {key[len('module.'):]: value for key, value in checkpoint.items()}
    return checkpoint

if __name__ == '__main__':
    
    args = parser.parse_args()
    parse_args(args)

    
    if args.regressor == 'pymaf_net':
        model = pymaf_net(path_config.SMPL_MEAN_PARAMS, pretrained=False)
    elif args.regressor == 'hmr':
        model = hmr(path_config.SMPL_MEAN_PARAMS)

    
    if args.checkpoint is not None:
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')
        state_dict = load_checkpoint_state_dict(args.checkpoint)
        incompatible = model.load_state_dict(state_dict, strict=False)  
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        unexpected_not_allowed = [key for key in unexpected if not key.endswith('.hadamard')]
        if missing or unexpected_not_allowed:
            raise RuntimeError(
                'Checkpoint structure mismatch: '
                f'missing={missing}, unexpected_not_allowed={unexpected_not_allowed}'
            )
        if unexpected:
            print(f'Checkpoint loading note: ignored {len(unexpected)} legacy Hadamard cache keys')
        print(f'Loaded checkpoint: {args.checkpoint}')

    model.eval()  

    
    dataset = BaseDataset(args, args.dataset, is_train=False)
    if args.dry_run:
        print('Dry run completed:')
        print(f'  checkpoint: {args.checkpoint}')
        print(f'  cfg_file: {args.cfg_file}')
        print(f'  dataset: {args.dataset}')
        print(f'  samples: {len(dataset)}')
        raise SystemExit(0)

    
    metrics = run_evaluation(model, dataset)
    check_expected_metrics(metrics, args)

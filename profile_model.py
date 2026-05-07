import argparse
import time
import builtins
import torch
import torch.nn as nn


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


def count_parameters(model: nn.Module):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # 简单按名称启发式统计二值化参数量（可根据项目需要微调）
    binary_params = 0
    for name, module in model.named_modules():
        if hasattr(module, 'weight'):
            name_l = name.lower()
            if any(k in name_l for k in ['binary', 'binarize', 'sign', 'quantize', 'biconv', 'bilinear']):
                binary_params += module.weight.numel()
    return {
        'total': total_params,
        'trainable': trainable_params,
        'binary': binary_params,
        'float': total_params - binary_params,
    }


def profile_ops_with_pthflops(model: nn.Module, input_tensor: torch.Tensor):
    try:
        from pthflops import count_ops as pth_count_ops
    except Exception:
        return None, None

    _old_abs = builtins.abs
    def _abs_proxy_safe(x):
        try:
            return torch.abs(x)
        except Exception:
            return _old_abs(x)
    builtins.abs = _abs_proxy_safe

    try:
        _, all_data = pth_count_ops(model, input_tensor)
        flops, bops = 0, 0
        for op_name, ops_count in all_data.items():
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


def profile_ops_runtime_hooks(model: nn.Module, input_tensor: torch.Tensor):
    bops = 0
    flops = 0

    # 自定义/二值化层（若存在）
    try:
        from models.bi_pose_resnet import HardBinaryConv, HardBinaryConvTranspose2d, RBOConv
        _HAS_HBIN = True
    except Exception:
        HardBinaryConv = None
        HardBinaryConvTranspose2d = None
        RBOConv = None
        _HAS_HBIN = False
    try:
        from models.pymaf_net import BiLinear
        _HAS_BILINEAR = True
    except Exception:
        BiLinear = None
        _HAS_BILINEAR = False

    def hook_Fconv2d(m, inp, out):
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

    def hook_conv2d(m, inp, out):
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

    def hook_linear(m, inp, out):
        nonlocal flops
        try:
            batch = out.shape[0]
        except Exception:
            batch = 1
        ops = int(batch) * int(m.in_features) * int(m.out_features)
        flops += ops

    def hook_Flinear(m, inp, out):
        nonlocal bops
        try:
            batch = out.shape[0]
        except Exception:
            batch = 1
        ops = int(batch) * int(m.in_features) * int(m.out_features)
        bops += ops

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

    def hook_elementwise(m, inp, out):
        nonlocal flops
        try:
            ops = out.numel()
        except Exception:
            return
        flops += int(ops)

    hooks = []
    for mod in model.modules():
        # 先自定义（二值化）层计入 BOPs
        if _HAS_HBIN:
            if HardBinaryConv is not None and isinstance(mod, HardBinaryConv):
                hooks.append(mod.register_forward_hook(hook_Fconv2d))
                continue
            if RBOConv is not None and isinstance(mod, RBOConv):
                hooks.append(mod.register_forward_hook(hook_Fconv2d))
                continue
            if HardBinaryConvTranspose2d is not None and isinstance(mod, HardBinaryConvTranspose2d):
                hooks.append(mod.register_forward_hook(hook_Fconvtranspose2d))
                continue
        if _HAS_BILINEAR and BiLinear is not None and isinstance(mod, BiLinear):
            hooks.append(mod.register_forward_hook(hook_Flinear))
            continue

        # 再标准层计入 FLOPs
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(hook_conv2d))
        elif isinstance(mod, nn.ConvTranspose2d):
            hooks.append(mod.register_forward_hook(hook_convtranspose2d))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(hook_linear))
        elif isinstance(mod, (nn.AvgPool2d, nn.AdaptiveAvgPool2d, nn.MaxPool2d)):
            hooks.append(mod.register_forward_hook(hook_pool_like))
        elif isinstance(mod, (nn.BatchNorm2d, nn.ReLU, nn.ReLU6, nn.SiLU, nn.GELU)):
            hooks.append(mod.register_forward_hook(hook_elementwise))

    with torch.no_grad():
        _ = model(input_tensor)

    for h in hooks:
        h.remove()

    return flops, bops


def profile_model(model: nn.Module, img_size: int = 224, batch_size: int = 1):
    device = next(model.parameters()).device
    x = torch.randn(batch_size, 3, img_size, img_size, device=device)

    # 参数量
    param_stats = count_parameters(model)
    print("参数量统计:")
    print(f"  总参数量: {param_stats['total']:,}")
    print(f"  可训练参数: {param_stats['trainable']:,}")
    print(f"  浮点参数: {param_stats['float']:,}")
    print(f"  二值参数: {param_stats['binary']:,}")

    # thop FLOPs
    try:
        from thop import profile, clever_format
        flops, params = profile(model, inputs=(x,), verbose=False)
        flops_str, params_str = clever_format([flops, params], "%.3f")
        print("FLOPs统计 (thop):")
        print(f"  FLOPs: {flops_str}")
        print(f"  参数量: {params_str}")
    except Exception as e:
        print(f"thop计算FLOPs失败: {e}")

    # pthflops（若可用）
    flops_pth, bops_pth = profile_ops_with_pthflops(model, x)

    # 回退：始终用运行时hook统计一次，确保能看到BOPs
    try:
        rt_flops, rt_bops = profile_ops_runtime_hooks(model, x)
        print("OPS统计 (runtime hooks):")
        print(f"  FLOPs: {_format_ops_count(rt_flops)}")
        print(f"  BOPs: {_format_ops_count(rt_bops)}")
        print(f"  总OPS: {_format_ops_count(rt_flops + rt_bops)}")
    except Exception as e:
        print(f"runtime hooks 统计OPS失败: {e}")

    # 简单推理时间
    print("推理时间测试:")
    model.eval()
    warmup_steps = 10
    test_steps = 30
    with torch.no_grad():
        for _ in range(warmup_steps):
            model(x)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(test_steps):
            model(x)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = (time.time() - t0) / test_steps
    print(f"  平均推理时间: {dt*1000:.2f} ms")
    print(f"  FPS: {1.0/dt:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=None, help='网络检查点的路径')
    parser.add_argument('--dataset', choices=['h36m-p1', 'h36m-p2', 'h36m-p2-mosh', 'lsp', '3dpw', 'mpi-inf-3dhp', '3doh50k'],
                        default='h36m-p2', help='选择评估数据集')
    parser.add_argument('--batch_size', default=32, type=int, help='测试的批处理大小')
    parser.add_argument('--log_freq', default=50, type=int, help='打印中间结果的频率')
    parser.add_argument('--regressor', type=str, choices=['hmr', 'pymaf_net'], default='pymaf_net', help='SMPL回归器的名称')
    parser.add_argument('--cfg_file', type=str, default='configs/pymaf_config.yaml', help='PyMAF的配置文件路径')
    parser.add_argument('--misc', default=None, type=str, nargs="*", help='其他参数')

    parser.add_argument('--shuffle', default=False, action='store_true', help='是否打乱数据')
    parser.add_argument('--num_workers', default=8, type=int, help='用于数据加载的进程数')
    parser.add_argument('--result_file', default=None, help='如果设置，将检测结果保存为.npz文件')
    parser.add_argument('--eval_pve', default=False, action='store_true', help='评估PVE')
    parser.add_argument('--vis_demo', default=False, action='store_true', help='结果可视化')
    parser.add_argument('--ratio', default=1, type=int, help='可视化时的图像大小比例')
    parser.add_argument('--profile_model', default=True, action='store_true', help='是否统计模型参数量和FLOPs')
    parser.add_argument('--input_size', default=224, type=int, help='用于FLOPs计算的输入图像尺寸')
    args = parser.parse_args()

    # 延迟导入以避免训练环境依赖
    from models import hmr, pymaf_net
    from core import path_config

    if args.regressor == 'pymaf_net':
        model = pymaf_net(path_config.SMPL_MEAN_PARAMS, pretrained=False)
    else:
        model = hmr(path_config.SMPL_MEAN_PARAMS)

    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location='cpu')
        strict = args.regressor != 'hmr'
        model.load_state_dict(ckpt['model'], strict=strict)

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model.eval().to(device)

    print(f"\n{'='*60}")
    print("模型复杂度分析")
    print(f"{'='*60}")
    profile_model(model, img_size=args.img_size, batch_size=args.batch_size)
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()



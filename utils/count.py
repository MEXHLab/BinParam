# pip install thop
import torch
import torch.nn as nn
from thop import profile

# =================== 配置 ===================
PACK_WIDTH = 64  # 二值按位并行宽度，常用 64；有人用 32
DEFAULT_WBIT = 32  # 未标注位宽的权重按全精度统计
DEFAULT_ABIT = 32  # 未标注位宽的激活按全精度统计
# 给量化层的 module 设置 .w_bit / .a_bit 即可（例如二值层 1/1，INT8 层 8/8）

# =================== 工具函数 ===================
def get_bits(m):
    wbit = getattr(m, 'w_bit', DEFAULT_WBIT)
    abit = getattr(m, 'a_bit', DEFAULT_ABIT)
    return int(wbit), int(abit)

def conv2d_macs(m: nn.Conv2d, x, y):
    # x: tuple(Tensor,), y: Tensor [B, Cout, Hout, Wout]
    Cin = m.in_channels
    Cout = m.out_channels
    Kh, Kw = (m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size))
    groups = m.groups
    Hout, Wout = y.shape[-2], y.shape[-1]
    macs = (Hout * Wout * Cout * Cin * Kh * Kw) // groups
    return macs

def convtrans_macs(m: nn.ConvTranspose2d, x, y):
    # 反卷积 MAC 计算与普通卷积等价地用输出空间 * kernel * Cin * Cout
    Cin = m.in_channels
    Cout = m.out_channels
    Kh, Kw = (m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size))
    groups = m.groups
    Hout, Wout = y.shape[-2], y.shape[-1]
    macs = (Hout * Wout * Cout * Cin * Kh * Kw) // groups
    return macs

def linear_macs(m: nn.Linear, x, y):
    Nin = m.in_features
    Nout = m.out_features
    return Nin * Nout

# =================== 计数器（注册到 THOP） ===================
# 说明：
# - 浮点层：FLOPs = 2*MACs（乘+加）
# - 量化层：BitOPs = MACs * w_bit * a_bit；E-FLOPs = BitOPs / PACK_WIDTH
# - 汇总时：Total = 浮点层FLOPs + 量化层E-FLOPs

def _accumulate(m, key, val):
    old = getattr(m, key, 0.0)
    setattr(m, key, float(old) + float(val))

def _mark_detail(m, kind, macs, wbit, abit, value):
    # 存一份明细，方便逐层打印
    m.__thop_detail__ = dict(kind=kind, macs=int(macs), wbit=wbit, abit=abit, value=float(value))

def _count_any(macs, m, x, y, kind_name):
    wbit, abit = get_bits(m)
    if wbit == 32 and abit == 32:
        flops = 2.0 * macs
        _accumulate(m, 'total_ops', flops)
        _accumulate(m, 'float_flops', flops)
        _mark_detail(m, f'float_{kind_name}', macs, wbit, abit, flops)
    else:
        bitops = float(macs) * wbit * abit
        eflops = bitops / PACK_WIDTH
        _accumulate(m, 'total_ops', eflops)
        _accumulate(m, 'quant_bitops', bitops)
        _accumulate(m, 'quant_eflops', eflops)
        _mark_detail(m, f'quant_{kind_name}', macs, wbit, abit, eflops)

def count_conv2d(m, x, y):
    macs = conv2d_macs(m, x, y)
    _count_any(macs, m, x, y, 'conv')

def count_convT2d(m, x, y):
    macs = convtrans_macs(m, x, y)
    _count_any(macs, m, x, y, 'deconv')

def count_linear(m, x, y):
    macs = linear_macs(m, x, y)
    _count_any(macs, m, x, y, 'fc')

custom_ops = {
    nn.Conv2d: count_conv2d,
    nn.ConvTranspose2d: count_convT2d,
    nn.Linear: count_linear,
}

# =================== 参数量报告 ===================
# True Params：权重“个数”（不除）
# FP32-eq Params：按位宽折算的等效参数量 = sum(params_l * w_bit_l / 32)
# Model Size (MB) = sum(params_l * w_bit_l / 8) / 1e6
def parameter_report(model):
    total_params = 0
    total_bits = 0
    per_layer_rows = []
    for name, m in model.named_modules():
        ps = [p for p in m.parameters(recurse=False)]
        if not ps:
            continue
        pcount = sum(p.numel() for p in ps)
        total_params += pcount
        wbit = getattr(m, 'w_bit', DEFAULT_WBIT)
        bits = pcount * wbit
        total_bits += bits
        per_layer_rows.append((name, m.__class__.__name__, pcount, wbit, bits/8/1e6))

    per_layer_rows.sort(key=lambda r: r[4], reverse=True)
    print(f"{'Layer':35s} {'Type':18s} {'Params':>12s} {'w_bit':>7s} {'Size(MB)':>12s}")
    for r in per_layer_rows:
        print(f"{r[0]:35s} {r[1]:18s} {r[2]:12,d} {r[3]:7d} {r[4]:12.3f}")
    print("\n==> True Params:        {:,}".format(total_params))
    print("==> Model Size (MB):    {:.3f}".format(total_bits/8/1e6))
    print("==> FP32-eq Params:     {:,}".format(int(total_bits/32)))  # 等效=总bits/32

# =================== 示例 ===================
if __name__ == "__main__":
    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 3, padding=1)          # 全精度
            self.conv2 = nn.Conv2d(64, 64, 3, padding=1)         # 二值
            self.deconv = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)  # INT8
            self.fc = nn.Linear(32*16*16, 10)                    # 全精度
            # 标注位宽（只标注需要量化的层）
            self.conv2.w_bit, self.conv2.a_bit = 1, 1
            self.deconv.w_bit, self.deconv.a_bit = 8, 8

        def forward(self, x):
            x = self.conv1(x)
            # 激活量化的逐元素代价通常忽略，这里仅示意
            x = torch.sign(x)
            x = self.conv2(x)
            x = self.deconv(x)
            x = torch.nn.functional.adaptive_avg_pool2d(x, (16, 16))
            x = x.flatten(1)
            x = self.fc(x)
            return x

    model = TinyNet()
    inp = torch.randn(1, 3, 16, 16)

    # 运行 THOP（custom_ops 生效）
    total_ops, total_params = profile(model, inputs=(inp,), custom_ops=custom_ops, verbose=False)

    # 逐层明细
    print("\n[Per-layer ops (E-FLOPs for quant / FLOPs for float)]")
    for name, m in model.named_modules():
        d = getattr(m, '__thop_detail__', None)
        if d is None: 
            continue
        tag = d['kind']
        macs, wbit, abit, val = d['macs'], d['wbit'], d['abit'], d['value']
        if tag.startswith('float'):
            print(f"{name:35s} | {tag:12s} | MACs={macs:,} | FLOPs={val:,.0f}")
        else:
            print(f"{name:35s} | {tag:12s} | MACs={macs:,} | w/a={wbit}/{abit} | E-FLOPs={val:,.0f}")

    # 汇总（与 THOP 返回的一致）
    # total_ops = 浮点层FLOPs + 量化层E-FLOPs
    print("\n==> Total Ops (Mixed):  {:,.0f}".format(total_ops))

    # 额外给出 breakdown（从各模块属性聚合）
    float_flops = 0.0
    quant_eflops = 0.0
    quant_bitops = 0.0
    for _, m in model.named_modules():
        float_flops += float(getattr(m, 'float_flops', 0.0))
        quant_eflops += float(getattr(m, 'quant_eflops', 0.0))
        quant_bitops += float(getattr(m, 'quant_bitops', 0.0))
    print("   - Float FLOPs:       {:,.0f}".format(float_flops))
    print("   - Quant E-FLOPs:     {:,.0f}  (BitOPs={:,.0f}, PACK_WIDTH={})".format(
        quant_eflops, quant_bitops, PACK_WIDTH))

    # 参数量报告：True Params / 模型大小 / 等效FP32参数量
    print("\n[Parameter report]")
    parameter_report(model)

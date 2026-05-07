from re import L
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
# from .bimlp import BiMlp, LearnableBias, PReLU, RPReLU
iter_number = 1
posedim=256
shapedim=64
camdim=64
# UPSAMPLE_METHOD='pixelshuffle'
UPSAMPLE_METHOD='transpose'
#冻结编码器的权重，（加载全精度的编码器的权重）
FEATURE_ENCODER_GRADIENT=True
# ENCODER_FEATURE_BINARIZE=True
#反卷积的量化
BINARY_DECONV=False
#编码器是否二值化
ENCODER_BINARIZE= True
# DECODER_BINARIZE=True  #解码器是否二值化
DECODER_BINARIZE_LAYER="test"
TEST_NUM=101
# TEST_NUM==41
DECODER_BINARIZE_LAYER_DEPTH=2
KEEP_LAST_LAYER_FULL_PRECISION=False
if ENCODER_BINARIZE==False:
    from .pose_resnet import get_resnet_encoder  # 导入用于获取姿势编码的ResNet编码器函数
else:
    from .bi_pose_resnet import get_resnet_encoder  # 导入用于获取姿势编码的ResNet编码器函数

from core.cfgs import cfg  # 导入配置文件模块
from utils.geometry import rot6d_to_rotmat, projection, rotation_matrix_to_angle_axis  # 导入几何变换相关的工具函数
from .maf_extractor import MAF_Extractor  # 导入MAF特征提取器类
from .smpl import SMPL, SMPL_MODEL_DIR, SMPL_MEAN_PARAMS, H36M_TO_J14  # 导入SMPL模型及其相关路径和参数
from .hmr import ResNet_Backbone  # 导入HMR中使用的ResNet骨干网络类
from .iuv_predictor import IUV_predict_layer  # 导入用于预测IUV坐标的层类

import logging
logger = logging.getLogger(__name__)  # 设置日志记录器

BN_MOMENTUM = 0.1  # 定义批量归一化的动量参数
#todo 定义的二值化全连接层类与激活-------------------------------------------------

def hadamard_transform(x):
    """
    Fast Walsh–Hadamard Transform (FWHT)
    x: [B, N], N 必须是 2 的幂 (比如 1024)
    返回: [B, N] (Hadamard 变换结果)
    """
    B, N = x.shape
    assert (N & (N - 1) == 0) and N > 0, "N 必须是 2 的幂"

    h = 1
    out = x.clone()
    while h < N:
        for i in range(0, N, h * 2):
            xi = out[:, i:i+h]
            xj = out[:, i+h:i+2*h]
            out[:, i:i+h] = xi + xj
            out[:, i+h:i+2*h] = xi - xj
        h *= 2

    # 归一化，确保正交性 (H/√N)
    return out / (N ** 0.5)
class RPReLU(nn.Module):
    def __init__(self, inplanes):
        super(RPReLU, self).__init__()
        self.pr_bias0 = LearnableBias(inplanes)
        self.pr_prelu = nn.PReLU(inplanes)
        self.pr_bias1 = LearnableBias(inplanes)

    def forward(self, x):
        x = self.pr_bias1(self.pr_prelu(self.pr_bias0(x)))
        return x

class BinaryActivation(nn.Module):
    def __init__(self):
        super(BinaryActivation, self).__init__()

    def forward(self, x):
        out_forward = torch.sign(x)
        mask1 = x < -1
        mask2 = x < 0
        mask3 = x < 1
        out1 = (-1) * mask1.type(torch.float32) + (x*x + 2*x) * (1-mask1.type(torch.float32))
        out2 = out1 * mask2.type(torch.float32) + (-x*x + 2*x) * (1-mask2.type(torch.float32))
        out3 = out2 * mask3.type(torch.float32) + 1 * (1- mask3.type(torch.float32))
        out = out_forward.detach() - out3.detach() + out3

        return out

class LearnableBias(nn.Module):
    def __init__(self, out_chn):
        super(LearnableBias, self).__init__()
        self.bias = nn.Parameter(torch.zeros(1,out_chn,1,1), requires_grad=True)

    def forward(self, x):
        out = x + self.bias.expand_as(x)
        return out
class BIConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False, groups=1, dynamic_group=1):
        super(BIConv, self).__init__()
        self.move = LearnableBias(in_channels)

        self.binary_activation = BinaryActivation()
        from .bi_pose_resnet import HardBinaryConv, RBOConv, RBONN
        self._BIConv = RBOConv if RBONN else HardBinaryConv
        self.binary_conv = self._BIConv(in_channels,
        out_channels,
        kernel_size,
        padding=(kernel_size//2),
        bias=bias)
        self.post = RPReLU(out_channels)

    def forward(self, x, t):
        out = self.move(x)
        out = self.binary_activation(out)
        out = self.binary_conv(out)
        out = self.post(out)
        out = out + x
        return out
class CustomPixelSampler(nn.Module):
    def __init__(self, in_channels, out_channels, target_h, target_w, dynamic_group=1):
        """
        通用像素采样模块：始终支持任意 in_channels → out_channels 的 2x 上采样
        规则：先用卷积将通道映射到 out_channels×scale^2，再 PixelShuffle(scale)
        这样可同时覆盖：
        - (2048,7,7) → (256,14,14)
        - (256,14,14) → (256,28,28)
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        assert target_h == target_w, "仅支持等比例缩放"
        self.scale_factor = target_h

        # 选择卷积实现（仅允许 in==out 的卷积）
        if BINARY_DECONV:
            self._BIConv = BIConv
        else:
            self._BIConv = nn.Conv2d

        group_size = out_channels * (self.scale_factor ** 2)
        if in_channels == out_channels:
            # 情况A：通道保持不变（如 256->256），使用 r^2 个并行同通道卷积 → concat → PixelShuffle(r)
            self.mode = 'same'
            self.parallel_convs = nn.ModuleList([
                self._BIConv(out_channels, out_channels, 3, 1, 1) for _ in range(self.scale_factor ** 2)
            ])
            self.ps_same = nn.PixelShuffle(self.scale_factor)
            # 可选同通道融合
            self.refine = self._BIConv(out_channels, out_channels, 1, 1, 0)
        else:
            # 情况B：通道减少（如 2048->256），按组拆分后分别 PixelShuffle，再求和融合
            assert in_channels % group_size == 0, \
                f"输入通道需满足 in_channels % (out_channels*scale^2)==0, got {in_channels} % {group_size}"
            self.mode = 'split'
            self.num_groups = in_channels // group_size
            self.group_size = group_size
            self.group_convs = nn.ModuleList([
                self._BIConv(group_size, group_size, 3, 1, 1) for _ in range(self.num_groups)
            ])
            self.ps = nn.PixelShuffle(self.scale_factor)

    def _apply_conv(self, m, x, t):
        # 兼容 BIConv(x,t) 与 Conv2d(x)
        try:
            return m(x, t)
        except TypeError:
            return m(x)

    def forward(self, x, t=None):
        if self.mode == 'same':
            feats = [self._apply_conv(m, x, t) for m in self.parallel_convs]  # r^2 个 (B,C,H,W)
            y = torch.cat(feats, dim=1)                                      # (B, C*r^2, H, W)
            y = self.ps_same(y)                                              # (B, C, H*r, W*r)
            y = self._apply_conv(self.refine, y, t)
            return y
        else:
            # 拆分为若干组，每组: conv(同通道) → PixelShuffle(2) 得到 out_channels
            splits = torch.split(x, self.group_size, dim=1)
            outs = []
            for i, part in enumerate(splits):
                z = self._apply_conv(self.group_convs[i], part, t)
                z = self.ps(z)  # (B, out_channels, H*2, W*2)
                outs.append(z)
            # 不改变通道数的融合（求和/平均）
            y = torch.stack(outs, dim=0).sum(dim=0)
            return y

# class BiLinear(torch.nn.Linear):
#     """二值化 Linear，风格对齐 BIConv：LearnableBias -> BinaryActivation -> BinaryLinear -> RPReLU (+ 残差)
#     - 不引入 dynamic_group，接口简洁；t 参数可选以与 BIConv 调用对齐
#     - 当 in_features == out_features 时启用残差
#     """
#     def __init__(self, in_features, out_features, bias=True, use_residual=False):
#         super(BiLinear, self).__init__(in_features, out_features, bias=bias)
#         self.move = LearnableBias(in_features)
#         self.bin_act = BinaryActivation()
#         self.post = RPReLU(out_features)
#         self.use_residual = use_residual and (in_features == out_features)

#     def forward(self, input, t=None):
#         identity = input
#         # 1) 可学习偏置（TaR）
#         x = self.move(input)
#         # 2) 二值激活
#         x = self.bin_act(x)
#         # 3) 二值化权重线性
#         real_weights = self.weight
#         scaling = real_weights.abs().mean(dim=1, keepdim=True).detach()
#         w_bin = scaling * real_weights.sign()
#         w = w_bin.detach() - real_weights.detach() + real_weights
#         out = F.linear(x, w, self.bias)
#         # 4) 非线性（TaA）
#         out = self.post(out)
#         # 5) 残差（形状一致才启用）
#         if self.use_residual:
#             out = out + identity
#         return out
    


    
class BiLinear(torch.nn.Linear):
    def __init__(self, in_features, out_features, bias=True, binary_act=True):
        super(BiLinear, self).__init__(in_features, out_features, bias=bias)
        self.binary_act = binary_act

    def forward(self, input):
        x = input
        out_forward = torch.sign(input)
        out_e_total = 0
        mask1 = x < -1
        mask2 = x < 0
        mask3 = x < 1
        out1 = (-1) * mask1.type(torch.float32) + (x*x + 2*x) * (1-mask1.type(torch.float32))
        out2 = out1 * mask2.type(torch.float32) + (-x*x + 2*x) * (1-mask2.type(torch.float32))
        out3 = out2 * mask3.type(torch.float32) + 1 * (1- mask3.type(torch.float32))
        input = out_forward.detach() - out3.detach() + out3
        # print(self.weight.shape)
        real_weights = self.weight
        scaling_factor = torch.mean(abs(real_weights),dim=1,keepdim=True)
        # print(scaling_factor.shape)
        scaling_factor = scaling_factor.detach()
        binary_weights_no_grad = scaling_factor * torch.sign(real_weights)
        cliped_weights = torch.clamp(real_weights, -1.0, 1.0)
        binary_weights = binary_weights_no_grad.detach() - cliped_weights.detach() + cliped_weights
        output = F.linear(input, binary_weights)
        # print(output)
        return output
def _build_hadamard_matrix(n: int, dtype=None, device=None):
    """
    生成归一化的 Hadamard 矩阵 H_n / sqrt(n)，n 需为 2 的幂。
    返回张量形状 [n, n]。
    """
    assert (n & (n - 1)) == 0 and n > 0, "Hadamard 维度必须是 2 的幂"
    base = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32)
    H = torch.tensor([[1.0]], dtype=torch.float32)
    m = 1
    while m < n:
        H = torch.cat((torch.cat((H, H), dim=1), torch.cat((H, -H), dim=1)), dim=0)
        m <<= 1
    if dtype is not None:
        H = H.to(dtype)
    if device is not None:
        H = H.to(device)
    return H / (n ** 0.5)

class HardBinaryConvTranspose2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, output_padding=0, bias=True):
        super(HardBinaryConvTranspose2d, self).__init__()
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias=bias
        # 计算权重的数量
        self.number_of_weights = in_channels * out_channels * kernel_size * kernel_size
        # 定义权重的形状
        self.shape = (out_channels, in_channels, kernel_size, kernel_size)
        # 初始化权重参数
        self.weight = nn.Parameter(torch.rand(self.shape) * 0.01, requires_grad=True)

    def forward(self, x):
        # 获取实际的权重
        real_weights = self.weight
        # 计算缩放因子，使得二值化后的权重有相同的平均幅度
        scaling_factor = torch.mean(torch.mean(torch.mean(torch.abs(real_weights), dim=3, keepdim=True), dim=2, keepdim=True), dim=1, keepdim=True)
        scaling_factor = scaling_factor.detach()
        # 计算二值化权重，不进行梯度计算
        binary_weights_no_grad = scaling_factor * torch.sign(real_weights)
        # 对权重进行裁剪，确保其在 -1 到 1 之间
        clipped_weights = torch.clamp(real_weights, -1.0, 1.0)
        # 计算最终的二值化权重，结合二值化结果和裁剪结果
        binary_weights = binary_weights_no_grad.detach() - clipped_weights.detach() + clipped_weights
        # 使用二值化的权重进行反卷积操作
        y = F.conv_transpose2d(x, binary_weights, bias=self.bias, stride=self.stride, padding=self.padding, output_padding=self.output_padding, )
        return y


def float32_to_96bit_vector(x):
    # x: [batch, 3] float32
    x_uint = x.detach().cpu().numpy().view('uint32')  # [batch, 3]
    x_uint = x_uint.astype(np.int32)  # 转为PyTorch支持的类型
    x_uint = torch.from_numpy(x_uint).to(x.device)    # 保证在同一设备
    shifts = torch.arange(31, -1, -1, dtype=torch.int64, device=x.device)
    bits = ((x_uint.unsqueeze(-1).long() >> shifts) & 1)  # [batch, 3, 32]
    bits_flat = bits.reshape(x.shape[0], -1).float() - 0.5     # 转为float32
    return bits_flat

def bits_to_float32(x_bits):
    # x_bits: [batch, 96]，内容为-0.5或0.5
    x_bits = x_bits + 0.5  # 变回0/1
    x_bits = x_bits.reshape(x_bits.shape[0], 3, 32)  # [batch, 3, 32]
    # 生成移位掩码
    shifts = torch.arange(31, -1, -1, dtype=torch.int64, device=x_bits.device)
    # 还原为int32
    x_uint = torch.sum(x_bits * (2 ** shifts), dim=-1).to(torch.int32)  # [batch, 3]
    # 转为numpy再view为float32
    x_uint_np = x_uint.cpu().numpy().astype(np.int32)
    x_float_np = x_uint_np.view('float32')
    x_float_np = x_float_np.astype(np.float32)  # 保证类型兼容
    x_float = torch.from_numpy(x_float_np).to(x_bits.device)
    return x_float
def get_fixed_orthogonal_matrix(in_dim, out_dim, device=None, dtype=torch.float32):
    """
    生成一个固定的正交矩阵（out_dim, in_dim），用于升降维。
    """
    q, _ = torch.linalg.qr(torch.randn(out_dim, in_dim, device=device, dtype=dtype))
    return q  # [out_dim, in_dim]

def cam_encode(pred_cam, A):
    """
    将3维特征升维到高维（如96维）。
    pred_cam: [batch, 3]
    A: [96, 3]
    返回: [batch, 96]
    """
    return pred_cam @ A.t()

def cam_decode(z, A):
    """
    将高维特征还原回3维。
    z: [batch, 96]
    A: [96, 3]
    返回: [batch, 3]
    """
    return z @ A    
#todo-----------------------------------------------------------------------------------------
#todo进行正交矩阵升维
class HadamardProjector(nn.Module):
    """
    对输入特征进行标准化+Hadamard升维和逆变换降维的模块。
    """
    def __init__(self, in_dim, out_dim, device=None, eps=1e-6):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.eps = eps
        # 生成Hadamard矩阵（out_dim必须为2的幂）
        assert (out_dim & (out_dim - 1) == 0) and out_dim > 0, "out_dim必须为2的幂"
        H = self._hadamard(out_dim)
        H = torch.from_numpy(H).float().to(device if device else 'cpu')
        if in_dim < out_dim:
            H = H[:, :in_dim]
        elif in_dim > out_dim:
            raise ValueError("in_dim不能大于out_dim")
        self.register_buffer('H', H)  # [out_dim, in_dim]

    def _hadamard(self, n):
        # 递归生成Hadamard矩阵，返回numpy数组
        import numpy as np
        if n == 1:
            return np.array([[1]], dtype=np.float32)
        H_n_1 = self._hadamard(n // 2)
        top = np.concatenate([H_n_1, H_n_1], axis=1)
        bottom = np.concatenate([H_n_1, -H_n_1], axis=1)
        return np.concatenate([top, bottom], axis=0)

    def encode(self, x, return_stat=False):
        # x: [B, in_dim] -> [B, out_dim]
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True) + self.eps
        x_norm = (x - mean) / std
        x_high = torch.matmul(x_norm, self.H.T)
        if return_stat:
            return x_high, mean, std
        else:
            return x_high

    def decode(self, x_high, mean=None, std=None):
        # x_high: [B, out_dim] -> [B, in_dim]
        x_rec = torch.matmul(x_high, self.H)
        if mean is not None and std is not None:
            x_rec = x_rec * std + mean
        return x_rec

class OrthogonalProjector(nn.Module):
    """
    对输入特征进行标准化+正交升维和逆变换降维的模块。
    """
    def __init__(self, in_dim, out_dim, device=None, eps=1e-6):
        super().__init__()
        # 生成固定正交矩阵
        q, _ = torch.linalg.qr(torch.randn(out_dim, in_dim, device=device if device else 'cpu'))
        self.register_buffer('Q', q)  # [out_dim, in_dim]
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.eps = eps

    def encode(self, x, return_stat=False):
        # x: [B, in_dim] -> [B, out_dim]
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True) + self.eps
        x_norm = (x - mean) / std
        x_high = torch.matmul(x_norm, self.Q.T)
        if return_stat:
            return x_high, mean, std
        else:
            return torch.matmul(x, self.Q.T)

    def decode(self, x_high, mean=None, std=None):
        # x_high: [B, out_dim] -> [B, in_dim]
        x_rec = torch.matmul(x_high, self.Q)
        # 如果提供mean/std则反标准化
        if mean is not None and std is not None:
            x_rec = x_rec * std + mean
        return x_rec

    # #todo可学习的正交矩阵
    # class LearnableOrthoBinarizer(nn.Module):
    #     def __init__(self, in_dim, out_dim):
    #         super().__init__()
    #         # 可学习的升维矩阵
    #         self.Q = nn.Parameter(torch.empty(out_dim, in_dim))
    #         nn.init.orthogonal_(self.Q)  # 初始化为正交
    #         self.in_dim = in_dim
    #         self.out_dim = out_dim

    #     def forward(self, x):
    #         # x: [B, in_dim]
    #         x_high = torch.matmul(x, self.Q.t())  # 升维
    #         x_bin = torch.sign(x_high)            # 二值化
    #         x_rec = torch.matmul(x_bin, self.Q)   # 逆变换还原
    #         return x_bin, x_rec, x_high

    #     def orth_loss(self):
    #         # 正交性损失
    #         I = torch.eye(self.in_dim, device=self.Q.device)
    #         return F.mse_loss(torch.matmul(self.Q.t(), self.Q), I)

class AdvancedOrthogonalProjector(nn.Module):
    """
    高级正交矩阵投影器，使用多种方法确保严格的正交性。
    支持可学习的正交矩阵和固定正交矩阵。
    """
    def __init__(self, dim, learnable=False, device=None, eps=1e-6, orthogonal_method='qr'):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.learnable = learnable
        self.orthogonal_method = orthogonal_method  # 'qr', 'householder', 'givens', 'auto'
        
        if learnable:
            # 可学习的正交矩阵
            self.Q = nn.Parameter(torch.empty(dim, dim))
            self._init_orthogonal()
        else:
            # 固定的正交矩阵
            q = self._generate_strict_orthogonal_matrix(dim, device)
            self.register_buffer('Q', q)
    
    def _init_orthogonal(self):
        """初始化可学习的正交矩阵"""
        nn.init.orthogonal_(self.Q)
    
    def _generate_strict_orthogonal_matrix(self, dim, device):
        """
        生成严格的正交矩阵，使用多种方法确保正交性
        优化版本：避免cuSolver错误，提高数值稳定性
        """
        if self.orthogonal_method == 'qr':
            return self._generate_qr_orthogonal(dim, device)
        elif self.orthogonal_method == 'householder':
            return self._improved_householder_orthogonal(dim, device)
        elif self.orthogonal_method == 'givens':
            return self._givens_orthogonal(dim, device)
        else:  # 'auto'
            return self._generate_auto_orthogonal(dim, device)
    
    def _generate_qr_orthogonal(self, dim, device):
        """使用QR分解生成正交矩阵"""
        try:
            A = torch.randn(dim, dim, device=device if device else 'cpu')
            Q, _ = torch.linalg.qr(A)
            
            # 验证正交性
            identity = torch.eye(dim, device=Q.device)
            qqt = torch.matmul(Q, Q.T)
            qtq = torch.matmul(Q.T, Q)
            
            # 如果QR方法不够精确，使用其他方法
            if torch.max(torch.abs(qqt - identity)) > 1e-6 or torch.max(torch.abs(qtq - identity)) > 1e-6:
                Q = self._improved_householder_orthogonal(dim, device)
            
            return Q
            
        except RuntimeError as e:
            print(f"Warning: QR decomposition failed: {e}. Using Householder transformation.")
            return self._improved_householder_orthogonal(dim, device)
    
    def _generate_auto_orthogonal(self, dim, device):
        """自动选择最佳的正交化方法"""
        methods = ['qr', 'householder', 'givens']
        
        for method in methods:
            try:
                if method == 'qr':
                    return self._generate_qr_orthogonal(dim, device)
                elif method == 'householder':
                    return self._improved_householder_orthogonal(dim, device)
                elif method == 'givens':
                    return self._givens_orthogonal(dim, device)
            except Exception as e:
                print(f"Warning: {method} method failed: {e}. Trying next method.")
                continue
        
        # 如果所有方法都失败，使用最简单的Householder变换
        return self._householder_orthogonal(dim, device)
    
    def _improved_householder_orthogonal(self, dim, device):
        """
        改进的Householder变换生成正交矩阵
        使用更稳定的数值方法
        """
        Q = torch.eye(dim, device=device)
        
        for i in range(dim - 1):
            # 生成随机向量，使用更稳定的方法
            v = torch.randn(dim - i, device=device)
            
            # 确保向量不为零
            norm_v = torch.norm(v)
            if norm_v < 1e-8:
                v = torch.randn(dim - i, device=device)
                norm_v = torch.norm(v)
            
            # 使用更稳定的Householder变换
            v[0] += torch.sign(v[0]) * norm_v
            v = v / torch.norm(v)
            
            # Householder矩阵: H = I - 2vv^T
            H = torch.eye(dim - i, device=device) - 2 * torch.outer(v, v)
            
            # 嵌入到完整矩阵中
            H_full = torch.eye(dim, device=device)
            H_full[i:, i:] = H
            
            Q = torch.matmul(Q, H_full)
        
        # 最终验证和修正
        Q = self._ensure_orthogonality(Q)
        return Q
    
    def _ensure_orthogonality(self, Q):
        """
        确保矩阵的正交性，使用Gram-Schmidt过程进行修正
        """
        dim = Q.shape[0]
        Q_ortho = torch.zeros_like(Q)
        
        for i in range(dim):
            q_i = Q[:, i].clone()
            
            # 从之前的向量中减去投影
            for j in range(i):
                q_j = Q_ortho[:, j]
                proj = torch.dot(q_i, q_j) * q_j
                q_i = q_i - proj
            
            # 归一化
            norm = torch.norm(q_i)
            if norm > 1e-8:
                q_i = q_i / norm
            else:
                # 如果向量接近零，使用随机向量
                q_i = torch.randn_like(q_i)
                q_i = q_i / torch.norm(q_i)
            
            Q_ortho[:, i] = q_i
        
        return Q_ortho
    
    def _givens_orthogonal(self, dim, device):
        """
        使用Givens旋转生成正交矩阵
        这是一种数值稳定的方法
        """
        Q = torch.eye(dim, device=device)
        
        # 使用随机Givens旋转
        for _ in range(dim * 2):  # 足够的旋转次数
            # 随机选择两个不同的行
            i, j = torch.randint(0, dim, (2,))
            if i == j:
                continue
            
            # 随机角度
            theta = torch.rand(1, device=device) * 2 * torch.pi
            
            # Givens旋转矩阵
            G = torch.eye(dim, device=device)
            G[i, i] = torch.cos(theta)
            G[i, j] = -torch.sin(theta)
            G[j, i] = torch.sin(theta)
            G[j, j] = torch.cos(theta)
            
            Q = torch.matmul(G, Q)
        
        return Q
    
    def _householder_orthogonal(self, dim, device):
        """
        使用Householder变换生成正交矩阵
        """
        Q = torch.eye(dim, device=device)
        
        for i in range(dim - 1):
            # 生成随机向量
            v = torch.randn(dim - i, device=device)
            v[0] += torch.sign(v[0]) * torch.norm(v)
            v = v / torch.norm(v)
            
            # Householder矩阵: H = I - 2vv^T
            H = torch.eye(dim - i, device=device) - 2 * torch.outer(v, v)
            
            # 嵌入到完整矩阵中
            H_full = torch.eye(dim, device=device)
            H_full[i:, i:] = H
            
            Q = torch.matmul(Q, H_full)
        
        return Q
    
    def _enforce_orthogonality(self):
        """
        强制保持正交性（用于可学习矩阵）
        使用更稳定的方法避免cuSolver错误
        """
        if not self.learnable:
            return
        
        try:
            # 使用QR分解重新正交化（更稳定）
            Q, _ = torch.linalg.qr(self.Q)
            self.Q.data = Q
        except RuntimeError as e:
            # 如果QR失败，使用Gram-Schmidt过程
            print(f"Warning: QR decomposition failed in enforce_orthogonality: {e}. Using Gram-Schmidt instead.")
            self.Q.data = self._ensure_orthogonality(self.Q)
    
    def encode(self, x, return_stat=False):
        # x: [B, dim] -> [B, dim]
        if self.learnable:
            self._enforce_orthogonality()
        
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True) + self.eps
        x_norm = (x - mean) / std
        x_encoded = torch.matmul(x_norm, self.Q.T)
        
        if return_stat:
            return x_encoded, mean, std
        else:
            return x_encoded
    
    def decode(self, x_encoded, mean=None, std=None):
        # x_encoded: [B, dim] -> [B, dim]
        if self.learnable:
            self._enforce_orthogonality()
        
        x_decoded = torch.matmul(x_encoded, self.Q)
        if mean is not None and std is not None:
            x_decoded = x_decoded * std + mean
        return x_decoded
    
    def compute_loss(self, x_encoded):
        """
        计算投影损失，包括正交性损失和分布正则化损失
        """
        # 正交性损失
        orthogonality_loss = self.get_orthogonality_error()
        
        # 分布正则化损失（使用正态分布正则项）
        distribution_loss = self.normal_distribution_regularizer(x_encoded)
        
        # 总损失
        total_loss = orthogonality_loss + 0.1 * distribution_loss
        
        return total_loss
    
    def verify_orthogonality(self):
        """验证矩阵的正交性"""
        identity = torch.eye(self.dim, device=self.Q.device)
        qqt = torch.matmul(self.Q, self.Q.T)
        qtq = torch.matmul(self.Q.T, self.Q)
        
        qqt_error = torch.max(torch.abs(qqt - identity))
        qtq_error = torch.max(torch.abs(qtq - identity))
        
        print(f"Q*Q^T 误差: {qqt_error:.2e}")
        print(f"Q^T*Q 误差: {qtq_error:.2e}")
        
        return qqt_error < 1e-6 and qtq_error < 1e-6
    
    def get_orthogonality_error(self):
        """获取正交性误差"""
        identity = torch.eye(self.dim, device=self.Q.device)
        qqt = torch.matmul(self.Q, self.Q.T)
        qtq = torch.matmul(self.Q.T, self.Q)
        
        qqt_error = torch.max(torch.abs(qqt - identity))
        qtq_error = torch.max(torch.abs(qtq - identity))
        
        return max(qqt_error.item(), qtq_error.item())
    
    def normal_distribution_regularizer(self, x_encoded, target_mean=0.0, target_std=1.0):
        """
        正态分布正则项，使得编码后的向量分布趋向于正态分布
        
        Args:
            x_encoded: 编码后的向量 [B, dim]
            target_mean: 目标均值
            target_std: 目标标准差
            
        Returns:
            loss: 正态分布正则项损失
        """
        # 计算编码后向量的统计量
        actual_mean = x_encoded.mean(dim=0)  # [dim]
        actual_std = x_encoded.std(dim=0)    # [dim]
        
        # 均值损失
        mean_loss = torch.mean((actual_mean - target_mean) ** 2)
        
        # 标准差损失
        std_loss = torch.mean((actual_std - target_std) ** 2)
        
        # 偏度损失（衡量分布的对称性）
        skewness = self._compute_skewness(x_encoded)
        skewness_loss = torch.mean(skewness ** 2)
        
        # 峰度损失（衡量分布的尖峭程度）
        kurtosis = self._compute_kurtosis(x_encoded)
        kurtosis_loss = torch.mean((kurtosis - 3.0) ** 2)  # 正态分布的峰度为3
        
        # 总损失
        total_loss = mean_loss + std_loss + 0.1 * skewness_loss + 0.1 * kurtosis_loss
        
        return total_loss
    
    def _compute_skewness(self, x):
        """
        计算偏度（衡量分布的对称性）
        正态分布的偏度为0
        """
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True) + 1e-8
        z = (x - mean) / std
        skewness = torch.mean(z ** 3, dim=0)
        return skewness
    
    def _compute_kurtosis(self, x):
        """
        计算峰度（衡量分布的尖峭程度）
        正态分布的峰度为3
        """
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True) + 1e-8
        z = (x - mean) / std
        kurtosis = torch.mean(z ** 4, dim=0)
        return kurtosis
    
    def kl_divergence_regularizer(self, x_encoded, target_mean=0.0, target_std=1.0):
        """
        使用KL散度作为正态分布正则项
        计算编码后分布与目标正态分布的KL散度
        """
        # 计算编码后向量的均值和方差
        actual_mean = x_encoded.mean(dim=0)  # [dim]
        actual_var = x_encoded.var(dim=0)    # [dim]
        
        # KL散度: KL(N(μ1,σ1²)||N(μ2,σ2²)) = log(σ2/σ1) + (σ1²+(μ1-μ2)²)/(2σ2²) - 1/2
        target_var = target_std ** 2
        
        # 避免log(0)和除零
        actual_var = torch.clamp(actual_var, min=1e-8)
        target_var = torch.clamp(torch.tensor(target_var), min=1e-8)
        
        kl_div = 0.5 * (
            torch.log(target_var / actual_var) + 
            (actual_var + (actual_mean - target_mean) ** 2) / target_var - 1
        )
        
        return torch.mean(kl_div)
    
    def wasserstein_regularizer(self, x_encoded, target_mean=0.0, target_std=1.0):
        """
        使用Wasserstein距离作为正态分布正则项
        Wasserstein距离 = sqrt(mean_diff² + var_diff²)
        """
        actual_mean = x_encoded.mean(dim=0)
        actual_var = x_encoded.var(dim=0)
        
        mean_diff = actual_mean - target_mean
        var_diff = actual_var - target_std ** 2
        
        wasserstein_dist = torch.sqrt(torch.mean(mean_diff ** 2) + torch.mean(var_diff ** 2))
        
        return wasserstein_dist
    
    def encode_with_regularization(self, x, return_stat=False, reg_weight=0.1, reg_type='normal'):
        """
        带正则化的编码方法
        
        Args:
            x: 输入向量 [B, dim]
            return_stat: 是否返回统计量
            reg_weight: 正则项权重
            reg_type: 正则项类型 ('normal', 'kl', 'wasserstein')
            
        Returns:
            encoded: 编码后的向量
            reg_loss: 正则项损失（如果return_stat=True）
        """
        # 编码
        if self.learnable:
            self._enforce_orthogonality()
        
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True) + self.eps
        x_norm = (x - mean) / std
        x_encoded = torch.matmul(x_norm, self.Q.T)
        
        # 计算正则项损失
        if reg_type == 'normal':
            reg_loss = self.normal_distribution_regularizer(x_encoded)
        elif reg_type == 'kl':
            reg_loss = self.kl_divergence_regularizer(x_encoded)
        elif reg_type == 'wasserstein':
            reg_loss = self.wasserstein_regularizer(x_encoded)
        else:
            reg_loss = torch.tensor(0.0, device=x.device)
        
        # 应用正则项（如果矩阵是可学习的）
        if self.learnable and reg_weight > 0:
            # 这里可以通过梯度更新来应用正则项
            # 或者返回损失值供外部优化器使用
            pass
        
        if return_stat:
            return x_encoded, mean, std, reg_loss
        else:
            return x_encoded

class StrictOrthogonalProjector(nn.Module):
    """
    严格意义上的正交矩阵投影器。
    生成方阵正交矩阵，满足 Q^T * Q = Q * Q^T = I
    """
    def __init__(self, dim, device=None, eps=1e-6):
        super().__init__()
        # 生成严格的正交方阵
        # 使用Householder变换或Givens旋转生成正交矩阵
        q = self._generate_orthogonal_matrix(dim, device)
        self.register_buffer('Q', q)  # [dim, dim]
        self.dim = dim
        self.eps = eps
        
    def _generate_orthogonal_matrix(self, dim, device):
        """
        生成严格的正交矩阵
        方法1: 使用QR分解
        方法2: 使用Householder变换
        方法3: 使用Givens旋转
        """
        # 方法1: QR分解生成正交矩阵
        A = torch.randn(dim, dim, device=device if device else 'cpu')
        q, _ = torch.linalg.qr(A)
        
        # 确保Q是正交的（数值稳定性）
        # 验证正交性
        identity = torch.eye(dim, device=q.device)
        qqt = torch.matmul(q, q.T)
        qtq = torch.matmul(q.T, q)
        
        # 如果数值误差太大，重新生成
        if torch.max(torch.abs(qqt - identity)) > 1e-6 or torch.max(torch.abs(qtq - identity)) > 1e-6:
            # 使用SVD确保严格正交
            u, _, vh = torch.linalg.svd(A)
            q = torch.matmul(u, vh)
            
        return q
    
    def encode(self, x, return_stat=False):
        # x: [B, dim] -> [B, dim]
        # 对于严格正交矩阵，编码和解码是对称的
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True) + self.eps
        x_norm = (x - mean) / std
        x_encoded = torch.matmul(x_norm, self.Q.T)
        if return_stat:
            return x_encoded, mean, std
        else:
            return x_encoded
    
    def decode(self, x_encoded, mean=None, std=None):
        # x_encoded: [B, dim] -> [B, dim]
        # 对于严格正交矩阵，解码是编码的逆变换
        x_decoded = torch.matmul(x_encoded, self.Q)
        if mean is not None and std is not None:
            x_decoded = x_decoded * std + mean
        return x_decoded
    
    def verify_orthogonality(self):
        """
        验证矩阵的正交性
        """
        identity = torch.eye(self.dim, device=self.Q.device)
        qqt = torch.matmul(self.Q, self.Q.T)
        qtq = torch.matmul(self.Q.T, self.Q)
        
        qqt_error = torch.max(torch.abs(qqt - identity))
        qtq_error = torch.max(torch.abs(qtq - identity))
        
        print(f"Q*Q^T 误差: {qqt_error:.2e}")
        print(f"Q^T*Q 误差: {qtq_error:.2e}")
        
        return qqt_error < 1e-6 and qtq_error < 1e-6
    
    def get_orthogonality_error(self):
        """
        获取正交性误差
        """
        identity = torch.eye(self.dim, device=self.Q.device)
        qqt = torch.matmul(self.Q, self.Q.T)
        qtq = torch.matmul(self.Q.T, self.Q)
        
        qqt_error = torch.max(torch.abs(qqt - identity))
        qtq_error = torch.max(torch.abs(qtq - identity))
        
        return max(qqt_error.item(), qtq_error.item())

#todo进行分组EMA
class GroupEMA(nn.Module):
    def __init__(self, dim,Delta=True,Scale=False,learnable=True):
        super().__init__()
        self.Delta=Delta
        self.Scale=Scale
        if Delta:
            if learnable:
                self.delta = nn.Parameter(torch.zeros(dim))
            else:
                self.delta = None
        if Scale:
            if learnable:
                self.scale = nn.Parameter(torch.ones(dim))
            else:
                self.scale = None
    # def forward(self, x):
    #     if self.delta is not None:
    #         delta_star = self.delta
    #     else:
    #         delta_star = x.median(dim=0, keepdim=True)[0]
    #     binary = torch.sign(x - delta_star)
    #     p_pos = (binary > 0).float().mean()
    #     p_neg = 1 - p_pos
    #     eps = 1e-6
    #     entropy = - (p_pos * torch.log2(p_pos + eps) + p_neg * torch.log2(p_neg + eps))
    #     return binary, entropy
    #note这里前面使得输出经过了一个sign导致输出的结果不对
    def _compute_skewness(self, x):
        """
        计算偏度（衡量分布的对称性）
        正态分布的偏度为0
        """
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True) + 1e-8
        z = (x - mean) / std
        skewness = torch.mean(z ** 3, dim=0)
        return skewness
    
    def _compute_kurtosis(self, x):
        """
        计算峰度（衡量分布的尖峭程度）
        正态分布的峰度为3
        """
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True) + 1e-8
        z = (x - mean) / std
        kurtosis = torch.mean(z ** 4, dim=0)
        return kurtosis
    def compute_loss(self, x_encoded, target_mean=0.0, target_std=1.0):
        """
        正态分布正则项，使得编码后的向量分布趋向于正态分布
        
        Args:
            x_encoded: 编码后的向量 [B, dim]
            target_mean: 目标均值
            target_std: 目标标准差
            
        Returns:
            loss: 正态分布正则项损失
        """
        # 计算编码后向量的统计量
        actual_mean = x_encoded.mean(dim=0)  # [dim]
        actual_std = x_encoded.std(dim=0)    # [dim]
        
        # 均值损失
        mean_loss = torch.mean((actual_mean - target_mean) ** 2)
        
        # 标准差损失
        std_loss = torch.mean((actual_std - target_std) ** 2)
        
        # 偏度损失（衡量分布的对称性）
        skewness = self._compute_skewness(x_encoded)
        skewness_loss = torch.mean(skewness ** 2)
        
        # 峰度损失（衡量分布的尖峭程度）
        kurtosis = self._compute_kurtosis(x_encoded)
        kurtosis_loss = torch.mean((kurtosis - 3.0) ** 2)  # 正态分布的峰度为3
        
        # 总损失
        total_loss = mean_loss + std_loss + 0.1 * skewness_loss + 0.1 * kurtosis_loss
        return total_loss
    def forward(self, x):
        entropy_delta=0
        entropy_scale=0
        if self.Scale:
            if self.scale is not None:
                scale_star = self.scale
            else:
                scale_star = x.mean(dim=0, keepdim=True)
            out = x / scale_star  # 只做缩放，不做sign
            # 正态分布的微分熵公式：0.5 * log(2πeσ^2)
            entropy_scale=self.compute_loss(out,0,1)

        if self.Delta:
            if self.delta is not None:
                delta_star = self.delta
            else:
                delta_star = x.median(dim=0, keepdim=True)[0]
            out = x - delta_star  # 只做平移，不做sign
            # 正态分布的微分熵公式：0.5 * log(2πeσ^2)
            entropy_delta=self.compute_loss(out,0,1)
        entropy=entropy_delta+entropy_scale
        return out, entropy


class SoftHistogramEntropy1D(nn.Module):
    """
    用高斯核把连续样本软分配到固定bin，得到p并计算H(p)。
    默认对输入做可微分的按通道(最后一维)标准化，避免靠放大尺度“刷熵”。
    """
    def __init__(self, n_bins=32, vmin=-4.0, vmax=4.0, sigma=0.25, eps=1e-12, standardize=True):
        super().__init__()
        self.register_buffer("bin_centers", torch.linspace(vmin, vmax, n_bins))
        self.sigma = float(sigma)
        self.eps = float(eps)
        self.standardize = bool(standardize)

    def forward(self, x: torch.Tensor):
        """
        x: [..., D]  任意前缀维度，最后一维为特征维
        返回: H (标量), p (B 个bin概率, 仅供可视化时用)
        """
        # 标准化：按最后一维（特征维）做零均值单位方差（保留梯度）
        if self.standardize:
            mean = x.mean(dim=-1, keepdim=True)
            std  = x.std(dim=-1,  keepdim=True) + 1e-6
            x = (x - mean) / std

        # 拉平成一维分布（估计边缘熵；若想估计每个通道可单独喂入）
        z = x.reshape(-1, 1)                     # [N,1]
        centers = self.bin_centers.unsqueeze(0)  # [1,B]

        # 高斯核软分配 (N,B)，对每个样本归一化
        logits = -0.5 * ((z - centers) / self.sigma) ** 2
        assign = F.softmax(logits, dim=1)        # [N,B]

        # 聚合成总体概率分布 p
        p = assign.mean(dim=0)                   # [B]
        H = -(p * (p + self.eps).log()).sum()
        return x, H, p



class Regressor(nn.Module):
    def __init__(self, feat_dim, smpl_mean_params):
        super().__init__()  # 初始化父类Module

        npose = 24 * 6  # 定义姿势参数的维度（24个人体关节，每个关节6维）
        self.drop1 = nn.Dropout()  # 第一个dropout层
        self.drop2 = nn.Dropout()  # 第二个dropout层
        # 预留 Hadamard 矩阵缓存（按需一次性构建），避免每次forward生成
        # self.register_buffer("hadamard", torch.empty(0))
        if KEEP_LAST_LAYER_FULL_PRECISION==True:
            self.fc1_ = nn.Linear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2_ = nn.Linear(1024, 1024)  # 第二个全连接层(1024, 1024)
            self.fc3_ = nn.Linear(1024, 1024) 
            self.decpose_ = nn.Linear(1024, npose)
            self.decshape_ = nn.Linear(1024, 10)
            self.deccam_ = nn.Linear(1024, 3)  
        if DECODER_BINARIZE_LAYER=="pose":
            self.fc1 = nn.Linear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = nn.Linear(1024, 1024)  # 第二个全连接层(1024, 1024)
            self.decpose = BiLinear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="shape":
            self.fc1 = nn.Linear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = nn.Linear(1024, 1024)  # 第二个全连接层(1024, 1024)
            self.decpose = nn.Linear(1024, npose)
            self.decshape = BiLinear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="cam":
            self.fc1 = nn.Linear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = nn.Linear(1024, 1024)  # 第二个全连接层(1024, 1024)
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = BiLinear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="theta":
            self.fc1 = nn.Linear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = nn.Linear(1024, 1024)  # 第二个全连接层(1024, 1024)
            self.decpose = BiLinear(1024, npose)
            self.decshape = BiLinear(1024, 10)
            self.deccam = BiLinear(1024, 3)    
        elif DECODER_BINARIZE_LAYER=="all":
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)    
        elif DECODER_BINARIZE_LAYER=="none":
            self.fc1 = nn.Linear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = nn.Linear(1024, 1024)  # 第二个全连接层(1024, 1024)
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)    
        elif DECODER_BINARIZE_LAYER=="exept_cam":
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            self.decpose = BiLinear(1024, npose)
            self.decshape = BiLinear(1024, 10)
            self.deccam = nn.Linear(1024, 3)    
        elif DECODER_BINARIZE_LAYER=="cam_512_1":
            self.fc1 = nn.Linear(feat_dim + npose + 13, 512)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = nn.Linear(512, 512)  # 第二个全连接层(1024, 1024)
            self.decpose = nn.Linear(512, npose)
            self.decshape = nn.Linear(512, 10)
            self.deccam = BiLinear(512, 3)
        elif DECODER_BINARIZE_LAYER=="cam_2048":
            self.fc1 = nn.Linear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = nn.Linear(1024, 2048)  # 第二个全连接层(1024, 1024)
            self.decpose = nn.Linear(2048, npose)
            self.decshape = nn.Linear(2048, 10)
            self.deccam = BiLinear(2048, 3)   
        elif DECODER_BINARIZE_LAYER=="cam_2048_1":
            self.fc1 = nn.Linear(feat_dim + npose + 13, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = nn.Linear(2048, 2048)  # 第二个全连接层(1024, 1024)
            self.decpose = nn.Linear(2048, npose)
            self.decshape = nn.Linear(2048, 10)
            self.deccam = BiLinear(2048, 3)   
        elif DECODER_BINARIZE_LAYER=="cam_4096_1":
            self.fc1 = nn.Linear(feat_dim + npose + 13, 4096)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = nn.Linear(4096, 4096)  # 第二个全连接层(1024, 1024)
            self.decpose = nn.Linear(4096, npose)
            self.decshape = nn.Linear(4096, 10)
            self.deccam = BiLinear(4096, 3)
        elif DECODER_BINARIZE_LAYER=="cam_3depth":
            self.fc1 = nn.Linear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = nn.Linear(1024, 1024)  # 第二个全连接层(1024, 1024)
            self.fc3 = nn.Linear(1024, 1024) 
            self.drop3 = nn.Dropout()
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = BiLinear(1024, 3)  
        elif DECODER_BINARIZE_LAYER=="cam_1depth":
            self.fc1 = nn.Linear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = BiLinear(1024, 3)  
        elif DECODER_BINARIZE_LAYER=="all_1depth_1024":
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.decpose = BiLinear(1024, npose)
            self.decshape = BiLinear(1024, 10)
            self.deccam = BiLinear(1024, 3)  
        elif DECODER_BINARIZE_LAYER=="all_1depth_2048":
            self.fc1 = BiLinear(feat_dim + npose + 13, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.decpose = BiLinear(2048, npose)
            self.decshape = BiLinear(2048, 10)
            self.deccam = BiLinear(2048, 3)  
        elif DECODER_BINARIZE_LAYER=="theta_1depth_1024":
            self.fc1 = nn.Linear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.decpose = BiLinear(1024, npose)
            self.decshape = BiLinear(1024, 10)
            self.deccam = BiLinear(1024, 3)  
        elif DECODER_BINARIZE_LAYER=="theta_1depth_2048":
            self.fc1 = nn.Linear(feat_dim + npose + 13, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.decpose = BiLinear(2048, npose)
            self.decshape = BiLinear(2048, 10)
            self.deccam = BiLinear(2048, 3)  
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==1:

            #todo
            self.fc1_pose = BiLinear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_shape = BiLinear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_cam = nn.Linear(feat_dim + npose + 13, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.drop1_pose = nn.Dropout()  # 第一个dropout层
            self.drop1_shape = nn.Dropout()  # 第一个dropout层
            self.drop1_cam = nn.Dropout()  # 第一个dropout层
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(1024, npose)
            self.decshape = BiLinear(1024, 10)
            self.deccam = nn.Linear(2048, 3)  
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==2:
            self.fc1_pose = BiLinear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_shape = BiLinear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_cam = nn.Linear(feat_dim + npose + 13, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2_pose = BiLinear(1024, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2_shape = BiLinear(1024, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2_cam = nn.Linear(2048, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.drop1_pose = nn.Dropout()  # 第一个dropout层
            self.drop1_shape = nn.Dropout()  # 第一个dropout层
            self.drop1_cam = nn.Dropout()  # 第一个dropout层
            self.drop2_pose = nn.Dropout()  # 第二个dropout层
            self.drop2_shape = nn.Dropout()  # 第二个dropout层
            self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(1024, npose)
            self.decshape = BiLinear(1024, 10)
            self.deccam = nn.Linear(2048, 3)  
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==3:
            self.fc1_pose = BiLinear(feat_dim + npose + 13, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_shape = BiLinear(feat_dim + npose + 13, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc1_cam = nn.Linear(feat_dim + npose + 13, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.drop1_pose = nn.Dropout()  # 第一个dropout层
            self.drop1_shape = nn.Dropout()  # 第一个dropout层
            self.drop1_cam = nn.Dropout()  # 第一个dropout层

            self.decpose = BiLinear(2048, npose)
            self.decshape = BiLinear(2048, 10)
            self.deccam = nn.Linear(feat_dim + npose + 13, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==4:
            self.fc1_pose = BiLinear(feat_dim + npose + 13, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_shape = BiLinear(feat_dim + npose + 13, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_cam = BiLinear(feat_dim + npose + 13, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.drop1_pose = nn.Dropout()  # 第一个dropout层
            self.drop1_shape = nn.Dropout()  # 第一个dropout层
            self.drop1_cam = nn.Dropout()  # 第一个dropout层
            #定义一个自适应权重
            self.adaptive_pose = nn.Parameter(torch.ones(1))
            self.adaptive_shape = nn.Parameter(torch.ones(1))
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(2048, npose)
            self.decshape = BiLinear(2048, 10)
            self.deccam = BiLinear(2048, 3)  
        #note 最好的一版实验，将cam分支全部量化
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==5:
            self.fc1_pose = BiLinear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_shape = BiLinear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_cam = BiLinear(feat_dim + npose + 13, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.drop1_pose = nn.Dropout()  # 第一个dropout层
            self.drop1_shape = nn.Dropout()  # 第一个dropout层
            self.drop1_cam = nn.Dropout()  # 第一个dropout层
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(1024, npose)
            self.decshape = BiLinear(1024, 10)
            self.deccam = nn.Linear(2048, 3)  
        #note 放弃迭代改用直连
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==6:
            self.fc1_pose = BiLinear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_shape = BiLinear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_cam = BiLinear(feat_dim + npose + 13, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2_pose = BiLinear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2_shape =BiLinear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2_cam = BiLinear(feat_dim + npose + 13, 2048) # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.drop1_pose = nn.Dropout()  # 第一个dropout层
            self.drop1_shape = nn.Dropout()  # 第一个dropout层
            self.drop1_cam = nn.Dropout()  # 第一个dropout层
            self.drop2_pose = nn.Dropout()  # 第二个dropout层
            self.drop2_shape = nn.Dropout()  # 第二个dropout层
            self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.de1cpose = BiLinear(1024, npose)
            self.de1cshape = BiLinear(1024, 10)
            self.de1ccam = BiLinear(2048, 3)  
            self.de2cpose = BiLinear(1024, npose)
            self.de2cshape = BiLinear(1024, 10)
            self.de2ccam = nn.Linear(2048, 3) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==7:
            self.fc1_pose = BiLinear(feat_dim + npose + 10+96, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_shape = BiLinear(feat_dim + npose + 10+96, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_cam = BiLinear(feat_dim + npose + 10+96, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.drop1_pose = nn.Dropout()  # 第一个dropout层
            self.drop1_shape = nn.Dropout()  # 第一个dropout层
            self.drop1_cam = nn.Dropout()  # 第一个dropout层
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(1024, npose)
            self.decshape = BiLinear(1024, 10)
            self.deccam = nn.Linear(2048, 96)  
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==8:
            self.fc1_pose = BiLinear(feat_dim + npose + 10+96, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_shape = BiLinear(feat_dim + npose + 10+96, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_cam = BiLinear(feat_dim + npose + 10+96, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.drop1_pose = nn.Dropout()  # 第一个dropout层
            self.drop1_shape = nn.Dropout()  # 第一个dropout层
            self.drop1_cam = nn.Dropout()  # 第一个dropout层
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(1024, npose)
            self.decshape = BiLinear(1024, 10)
            self.deccam = nn.Linear(2048, 96)  
            self.A = get_fixed_orthogonal_matrix(3, 96)  # 固定正交矩阵

        #note 这里多出一个全连接层将pose、sahpe、cam先映射到高维再和特征concat到一起，全精度
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==9:
            self.fc0 = nn.Linear(npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1 = nn.Linear(feat_dim + 1024, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = nn.Linear(1024, 1024)  # 第二个全连接层(1024, 1024)
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)  
        #note 这里多出一个全连接层将pose、sahpe、cam先映射到高维再和特征concat到一起，二值化版本
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==10:
            self.fc0 = nn.Linear(npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1 = BiLinear(feat_dim + 1024, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            self.decpose = BiLinear(1024, npose)
            self.decshape = BiLinear(1024, 10)
            self.deccam = nn.Linear(1024, 3)  
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==11:
            self.fc0 = nn.Sequential(
                        nn.Linear(npose+13, 2048),
                        nn.LayerNorm(2048),
                    )
            # self.fc0 = nn.Linear(npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1 = BiLinear(feat_dim + 2048, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            self.decpose = BiLinear(2048, npose)
            self.decshape = BiLinear(2048, 10)
            self.deccam = nn.Linear(2048, 3)  
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==12:
            self.fc0 = nn.Sequential(
                        nn.Linear(npose+13, 2048),
                        nn.LayerNorm(2048),
                    )
            # self.fc0 = nn.Linear(npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1 = nn.Linear(feat_dim + 2048, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            self.decpose = nn.Linear(2048, npose)
            self.decshape = nn.Linear(2048, 10)
            self.deccam = nn.Linear(2048, 3) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==13:
            self.fc0 = nn.Sequential(
            nn.Linear(npose+13, 2048),
            nn.LayerNorm(2048),
        )
            #todo
            self.fc1_pose = BiLinear(feat_dim + 2048, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_shape = BiLinear(feat_dim + 2048, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_cam = BiLinear(feat_dim + 2048, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.drop1_pose = nn.Dropout()  # 第一个dropout层
            self.drop1_shape = nn.Dropout()  # 第一个dropout层
            self.drop1_cam = nn.Dropout()  # 第一个dropout层
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(1024, npose)
            self.decshape = BiLinear(1024, 10)
            self.deccam = nn.Linear(2048, 3)  
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==14:
            self.fc0 = nn.Sequential(
            nn.Linear(npose+13, 2048),
            nn.LayerNorm(2048),
        )
            #todo
            self.fc1_pose = nn.Linear(feat_dim + 2048, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_shape = nn.Linear(feat_dim + 2048, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1_cam = nn.Linear(feat_dim + 2048, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.drop1_pose = nn.Dropout()  # 第一个dropout层
            self.drop1_shape = nn.Dropout()  # 第一个dropout层
            self.drop1_cam = nn.Dropout()  # 第一个dropout层
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(2048, 3)  
        #note 信息熵最大化，正则，正交投影
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==15:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, 256)
            self.shape_proj = OrthogonalProjector(10, 64)
            self.cam_proj = OrthogonalProjector(3, 64)
            self.ema_pose = GroupEMA(256)
            self.ema_shape = GroupEMA(64)
            self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                nn.Linear(256+64+64, 2048),
                nn.LayerNorm(2048),
            )
            #todo
            self.fc1 = nn.Linear(feat_dim + 2048, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(2048, 256)
            self.decshape = BiLinear(2048, 64)
            self.deccam = nn.Linear(2048, 64)  
        #note 正交投影
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==16:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, 256)
            self.shape_proj = OrthogonalProjector(10, 64)
            self.cam_proj = OrthogonalProjector(3, 128)
            # self.ema_pose = GroupEMA(256)
            # self.ema_shape = GroupEMA(64)
            # self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                nn.Linear(256+64+128, 2048),
                nn.LayerNorm(2048),
            )
            #todo
            self.fc1 = nn.Linear(feat_dim + 2048, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(2048, 256)
            self.decshape = BiLinear(2048, 64)
            self.deccam = nn.Linear(2048, 128) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==17:# ========== 新增：正交升维模块 =============
            # self.pose_proj = OrthogonalProjector(npose, 256)
            # self.shape_proj = OrthogonalProjector(10, 64)
            # self.cam_proj = OrthogonalProjector(3, 64)
            self.ema_pose = GroupEMA(npose)
            self.ema_shape = GroupEMA(10)
            self.ema_cam = GroupEMA(3)
            self.fc0 = nn.Sequential(
                nn.Linear(256+64+64, 2048),
                nn.LayerNorm(2048),
            )
            #todo
            self.fc1 = nn.Linear(feat_dim + 2048, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(2048, npose)
            self.decshape = BiLinear(2048, 10)
            self.deccam = nn.Linear(2048, 3)  
        #note 改良版正交投影，带有初始化的标准化
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==18:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, 432)
            self.shape_proj = OrthogonalProjector(10, 30)
            self.cam_proj = OrthogonalProjector(3, 9)
            # self.ema_pose = GroupEMA(256)
            # self.ema_shape = GroupEMA(64)
            # self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                nn.Linear(432+30+9, 2048),
                nn.LayerNorm(2048),
            )
            #todo
            self.fc1 = nn.Linear(feat_dim + 2048, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(2048, 432)
            self.decshape = BiLinear(2048, 30)
            self.deccam = nn.Linear(2048, 9) 
        #note 哈达玛矩阵投影，主干维度2048
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==19:# ========== 新增：正交升维模块 =============
            self.pose_proj = HadamardProjector(npose, 256)
            self.shape_proj = HadamardProjector(10, 128)
            self.cam_proj = HadamardProjector(3, 128)
            # self.ema_pose = GroupEMA(256)
            # self.ema_shape = GroupEMA(64)
            # self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                nn.Linear(256+128+128, 1024),
                nn.LayerNorm(1024),
            )
            #todo
            self.fc1 = nn.Linear(feat_dim + 1024, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(2048, 256)
            self.decshape = BiLinear(2048, 128)
            self.deccam = nn.Linear(2048, 128) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==20:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, 256)
            self.shape_proj = OrthogonalProjector(10, 64)
            self.cam_proj = OrthogonalProjector(3, 64)
            self.pose_adjust = AdjustLayer(256)
            self.shape_adjust = AdjustLayer(64)
            self.cam_adjust = AdjustLayer(64)
            self.ema_pose = GroupEMA(256)
            self.ema_shape = GroupEMA(64)
            self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                nn.Linear(256+64+64, 2048),
                nn.LayerNorm(2048),
            )
            #todo
            self.fc1 = nn.Linear(feat_dim + 2048, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(2048, 256)
            self.decshape = BiLinear(2048, 64)
            self.deccam = nn.Linear(2048, 64)  
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==21:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, 256)
            self.shape_proj = OrthogonalProjector(10, 64)
            self.cam_proj = OrthogonalProjector(3, 64)
            self.ln_pose = nn.LayerNorm(256)
            self.ln_shape = nn.LayerNorm(64)
            self.ln_cam = nn.LayerNorm(64)
            self.pose_adjust = AdjustLayer(256)
            self.shape_adjust = AdjustLayer(64)
            self.cam_adjust = AdjustLayer(64)
            self.ema_pose = GroupEMA(256)
            self.ema_shape = GroupEMA(64)
            self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                nn.Linear(256+64+64, 2048),
                nn.LayerNorm(2048),
            )
            #todo
            self.fc1 = nn.Linear(feat_dim + 2048, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(2048, 256)
            self.decshape = BiLinear(2048, 64)
            self.deccam = nn.Linear(2048, 64)  
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==22:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, 256)
            self.shape_proj = OrthogonalProjector(10, 64)
            self.cam_proj = OrthogonalProjector(3, 64)
            self.ema_pose = GroupEMA(256)
            self.ema_shape = GroupEMA(64)
            self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                nn.Linear(256+64+64, 2048),
                nn.LayerNorm(2048),
            )
            #todo
            self.fc1 = nn.Linear(feat_dim + 2048, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(2048, 256)
            self.decshape = BiLinear(2048, 64)
            self.deccam = nn.Linear(2048, 64) 
        #note 不带全连接层
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==23:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, 256)
            self.shape_proj = OrthogonalProjector(10, 64)
            self.cam_proj = OrthogonalProjector(3, 64)
            self.ema_pose = GroupEMA(256)
            self.ema_shape = GroupEMA(64)
            self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                # nn.Linear(256+64+64, 2048),
                nn.LayerNorm(256+64+64),  # 这里不需要线性层，直接使用LayerNorm
            )
            #todo
            self.fc1 = nn.Linear(feat_dim + 256+64+64, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc2 = BiLinear(2048, 2048)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(2048, 256)
            self.decshape = BiLinear(2048, 64)
            self.deccam = nn.Linear(2048, 64) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==24:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, posedim)
            self.shape_proj = OrthogonalProjector(10, shapedim)
            self.cam_proj = OrthogonalProjector(3, camdim)
            # self.ema_pose = GroupEMA(256)
            # self.ema_shape = GroupEMA(64)
            # self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                # nn.Linear(256+64+64, 2048),
                nn.LayerNorm(posedim+shapedim+camdim),  # 这里不需要线性层，直接使用LayerNorm
            )
            #todo
            self.fc1 = nn.Linear(feat_dim + posedim+shapedim+camdim, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc2 = BiLinear(2048, 2048)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(2048, posedim)
            self.decshape = BiLinear(2048, shapedim)
            self.deccam = nn.Linear(2048, camdim) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==25:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, posedim)
            self.shape_proj = OrthogonalProjector(10, shapedim)
            self.cam_proj = OrthogonalProjector(3, camdim)
            # self.ema_pose = GroupEMA(256)
            # self.ema_shape = GroupEMA(64)
            # self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                #nn.Linear(256+64+64, 2048),
                nn.LayerNorm(posedim+shapedim+camdim),  # 这里不需要线性层，直接使用LayerNorm
            )
            #todo
            self.fc1 = BiLinear(feat_dim + posedim+shapedim+camdim, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = nn.Linear(1024, posedim)
            self.decshape = nn.Linear(1024, shapedim)
            self.deccam = nn.Linear(1024, camdim) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==26:# ========== 新增：正交升维模块 =============
            # self.pose_proj = OrthogonalProjector(npose, posedim)
            # self.shape_proj = OrthogonalProjector(10, shapedim)
            # self.cam_proj = OrthogonalProjector(3, camdim)
            # self.ema_pose = GroupEMA(256)
            # self.ema_shape = GroupEMA(64)
            # self.ema_cam = GroupEMA(64)
            # self.fc0 = nn.Sequential(
            #     # nn.Linear(256+64+64, 2048),
            #     nn.LayerNorm(posedim+shapedim+camdim),  # 这里不需要线性层，直接使用LayerNorm
            # )
            # #todo
            self.fc1 = nn.Linear(feat_dim , 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = nn.Linear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = nn.Linear(1024, 144)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==27:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, 256)
            self.shape_proj = OrthogonalProjector(10, 64)
            self.cam_proj = OrthogonalProjector(3, 64)
            self.ema_pose = GroupEMA(256)
            self.ema_shape = GroupEMA(64)
            self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                # nn.Linear(256+64+64, 2048),
                nn.LayerNorm(256+64+64),  # 这里不需要线性层，直接使用LayerNorm
            )
            # #todo
            self.fc1 = nn.Linear(feat_dim+ 256+64+64 , 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = nn.Linear(1024, 256)
            self.decshape = nn.Linear(1024, 64)
            self.deccam = nn.Linear(1024, 64) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==28:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, 256)
            self.shape_proj = OrthogonalProjector(10, 64)
            self.cam_proj = OrthogonalProjector(3, 64)
            self.ema_pose = GroupEMA(256)
            self.ema_shape = GroupEMA(64)
            self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                # nn.Linear(256+64+64, 2048),
                nn.LayerNorm(256+64+64),  # 这里不需要线性层，直接使用LayerNorm
            )
            # #todo
            self.fc1 = BiLinear(feat_dim+ 256+64+64 , 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = nn.Linear(1024, 256)
            self.decshape = nn.Linear(1024, 64)
            self.deccam = nn.Linear(1024, 64) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==29:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, 256)
            self.shape_proj = OrthogonalProjector(10, 64)
            self.cam_proj = OrthogonalProjector(3, 64)
            self.ema_pose = GroupEMA(256)
            self.ema_shape = GroupEMA(64)
            self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                nn.Linear(256+64+64,1024),
                nn.LayerNorm(1024),  # 这里不需要线性层，直接使用LayerNorm
            )
            # #todo
            self.fc1 = BiLinear(feat_dim+1024 , 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = nn.Linear(1024, 256)
            self.decshape = nn.Linear(1024, 64)
            self.deccam = nn.Linear(1024, 64) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==30:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, 256)
            self.shape_proj = OrthogonalProjector(10, 64)
            self.cam_proj = OrthogonalProjector(3, 64)
            self.ema_pose = GroupEMA(256)
            self.ema_shape = GroupEMA(64)
            self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                # nn.Linear(256+64+64,1024),
                nn.LayerNorm(256+64+64),  # 这里不需要线性层，直接使用LayerNorm
            )
            # #todo
            self.fc1 = nn.Linear(feat_dim+256+64+64 , 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = nn.Linear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = nn.Linear(1024, 256)
            self.decshape = nn.Linear(1024, 64)
            self.deccam = nn.Linear(1024, 64) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==31:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, 256)
            self.shape_proj = OrthogonalProjector(10, 64)
            self.cam_proj = OrthogonalProjector(3, 64)
            self.ema_pose = GroupEMA(256)
            self.ema_shape = GroupEMA(64)
            self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                # nn.Linear(256+64+64,1024),
                nn.LayerNorm(256+64+64),  # 这里不需要线性层，直接使用LayerNorm
            )
            # #todo
            self.fc1 = BiLinear(feat_dim+256+64+64 , 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc2 = nn.Linear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = nn.Linear(1024, 256)
            self.decshape = nn.Linear(1024, 64)
            self.deccam = nn.Linear(1024, 64) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==32:
            self.fc0 = nn.Sequential(
                        nn.Linear(npose+13, 2048),
                        nn.LayerNorm(2048),
                    )
            # self.fc0 = nn.Linear(npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1 = BiLinear(feat_dim + 2048, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = BiLinear(2048, 2048)  # 第二个全连接层(1024, 1024)
            self.decpose = BiLinear(2048, npose)
            self.decshape = BiLinear(2048, 10)
            self.deccam = nn.Linear(2048, 3)  
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==33:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, 256)
            self.shape_proj = OrthogonalProjector(10, 64)
            self.cam_proj = OrthogonalProjector(3, 64)
            self.ema_pose = GroupEMA(256)
            self.ema_shape = GroupEMA(64)
            self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                # nn.Linear(256+64+64, 2048),
                nn.LayerNorm(256+64+64),  # 这里不需要线性层，直接使用LayerNorm
            )
            # #todo
            self.fc1 = BiLinear(feat_dim+ 256+64+64 , 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = BiLinear(2048, 2048)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = nn.Linear(2048, 256)
            self.decshape = nn.Linear(2048, 64)
            self.deccam = nn.Linear(2048, 64) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==34:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, 256)
            self.shape_proj = OrthogonalProjector(10, 64)
            self.cam_proj = OrthogonalProjector(3, 64)
            self.ema_pose = GroupEMA(256)
            self.ema_shape = GroupEMA(64)
            self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                # nn.Linear(256+64+64, 2048),
                nn.LayerNorm(256+64+64),
            )
            #todo
            self.fc1 = BiLinear(feat_dim + 256+64+64, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(2048, 256)
            self.decshape = BiLinear(2048, 64)
            self.deccam = nn.Linear(2048, 64) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==35:
            self.fc0 = nn.Sequential(
                        nn.Linear(npose+13, 2048),
                        nn.LayerNorm(2048),
                    )
            # self.fc0 = nn.Linear(npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1 = BiLinear(feat_dim + 2048, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = BiLinear(2048, 2048)  # 第二个全连接层(1024, 1024)
            self.decpose = BiLinear(2048, npose)
            self.decshape = BiLinear(2048, 10)
            self.deccam = nn.Linear(2048, 3)  # 第三个全连接层(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==36:# ========== 新增：正交升维模块 =============
            self.pose_proj = OrthogonalProjector(npose, 256)
            self.shape_proj = OrthogonalProjector(10, 64)
            self.cam_proj = OrthogonalProjector(3, 64)
            self.ema_pose = GroupEMA(256)
            self.ema_shape = GroupEMA(64)
            self.ema_cam = GroupEMA(64)
            self.fc0 = nn.Sequential(
                # nn.Linear(256+64+64, 2048),
                nn.LayerNorm(256+64+64),
            )
            #todo
            self.fc1 = BiLinear(feat_dim + 256+64+64, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            # self.fc2 = BiLinear(1024, 1024)  # 第二个全连接层(1024, 1024)
            # self.drop2_pose = nn.Dropout()  # 第二个dropout层
            # self.drop2_shape = nn.Dropout()  # 第二个dropout层
            # self.drop2_cam = nn.Dropout()  # 第二个dropout层
            self.decpose = BiLinear(2048, 256)
            self.decshape = BiLinear(2048, 64)
            self.deccam = nn.Linear(2048, 64) 
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==37:
            self.fc0 = nn.Sequential(
                        nn.Linear(npose+13, 2048),
                        nn.LayerNorm(2048),
                    )
            # self.fc0 = nn.Linear(npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc1 = BiLinear(feat_dim + 2048, 2048)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
            self.fc2 = BiLinear(2048, 2048)  # 第二个全连接层(1024, 1024)
            self.prelu1 = nn.PReLU()
            self.prelu2 = nn.PReLU()
            self.decpose = BiLinear(2048, npose)
            self.decshape = BiLinear(2048, 10)
            self.deccam = nn.Linear(2048, 3)  # 第三个全连接层(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==38:
            # 使用优化的正交化方法，避免cuSolver错误
            self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 2048)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            # self.fc2 = nn.Linear(2048, 2048)
            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(2048, npose)
            self.decshape = nn.Linear(2048, 10)
            self.deccam = nn.Linear(2048, 3)
            self.reg_weight = 0.1
            self.reg_type = 'normal'  # 'normal', 'kl', 'wasserstein'
            self.projection_stats = {
                'orthogonality_error': [],
                'distribution_error': [],
                'reconstruction_error': []
            }
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==39:
            # 使用优化的正交化方法，避免cuSolver错误
            # self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 2048)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            # self.fc2 = nn.Linear(2048, 2048)
            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(2048, npose)
            self.decshape = nn.Linear(2048, 10)
            self.deccam = nn.Linear(2048, 3)
            # self.reg_weight = 0.1
            # self.reg_type = 'normal'  # 'normal', 'kl', 'wasserstein'
            # self.projection_stats = {
            #     'orthogonality_error': [],
            #     'distribution_error': [],
            #     'reconstruction_error': []
            # }
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==40:
            # 使用优化的正交化方法，避免cuSolver错误
            self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            # self.fc2 = nn.Linear(2048, 2048)
            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==41:
            # 使用优化的正交化方法，避免cuSolver错误
            self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            self.fc2 = BiLinear(1024, 1024)
            self.drop2 = nn.Dropout()  # 添加缺失的dropout层
            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==42:
            # 使用优化的正交化方法，避免cuSolver错误
            # self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            self.fc2 = BiLinear(1024, 1024)
            self.drop2 = nn.Dropout()  # 添加缺失的dropout层
            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==43:
            # 使用优化的正交化方法，避免cuSolver错误
            self.proj1 = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            self.proj2 = AdvancedOrthogonalProjector(1024, learnable=False, orthogonal_method='qr')
            self.fc2 = BiLinear(1024, 1024)
            self.drop2 = nn.Dropout()  # 添加缺失的dropout层
            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==44:
            # 使用优化的正交化方法，避免cuSolver错误
            self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            self.ema = GroupEMA(1024)
            # self.proj2 = AdvancedOrthogonalProjector(1024, learnable=False, orthogonal_method='qr')
            self.fc2 = BiLinear(1024, 1024)
            self.drop2 = nn.Dropout()  # 添加缺失的dropout层
            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==45:
            # 使用优化的正交化方法，避免cuSolver错误
            self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            # self.fc2 = nn.Linear(2048, 2048)
            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==46:
            # 使用优化的正交化方法，避免cuSolver错误
            # self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            # self.fc2 = nn.Linear(2048, 2048)
            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==48:
            # 使用优化的正交化方法，避免cuSolver错误
            self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 2048)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            self.fc2 = BiLinear(2048, 2048)
            self.drop2 = nn.Dropout()  # 添加缺失的dropout层
            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(2048, npose)
            self.decshape = nn.Linear(2048, 10)
            self.deccam = nn.Linear(2048, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==49:
            # 使用优化的正交化方法，避免cuSolver错误
            self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 2048)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            self.fc2 = BiLinear(2048, 2048)
            self.drop2 = nn.Dropout()  # 添加缺失的dropout层
            self.decpose = nn.Linear(2048, npose)
            self.decshape = nn.Linear(2048, 10)
            self.deccam = nn.Linear(2048, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==52:
            # 使用优化的正交化方法，避免cuSolver错误
            self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            self.scale = nn.Parameter(torch.ones(1024))
            self.ema = GroupEMA(1024,Delta=False,Scale=True)
            self.fc2 = BiLinear(1024, 1024)
            self.drop2 = nn.Dropout()  # 添加缺失的dropout层
            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==54:
            # 使用优化的正交化方法，避免cuSolver错误
            self.ema = GroupEMA(feat_dim + npose + 13,Delta=True,Scale=False)
            # self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            # self.fc2 = nn.Linear(2048, 2048)
            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==55:
            # 使用优化的正交化方法，避免cuSolver错误
            # self.ema = GroupEMA(feat_dim + npose + 13,Delta=True,Scale=False)
            self.norm = nn.LayerNorm(feat_dim+npose+13)
            # self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            # self.fc2 = nn.Linear(2048, 2048)
            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==56:
            # 使用优化的正交化方法，避免cuSolver错误
            # self.ema = GroupEMA(feat_dim + npose + 13,Delta=True,Scale=False)
            self.norm1 = nn.LayerNorm(feat_dim+npose+13)
            self.norm2 = nn.LayerNorm(1024)
            # self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            self.fc2 = BiLinear(1024, 1024)
            self.drop2 = nn.Dropout()  # 添加缺失的dropout层
            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==58:
            # 使用优化的正交化方法，避免cuSolver错误
            # self.ema = GroupEMA(feat_dim + npose + 13,Delta=True,Scale=False)
            self.norm1 = nn.LayerNorm(feat_dim+npose+13)
            self.mlp=BiMlp(feat_dim+npose+13,1024,1024,act_layer=RPReLU,bi_method='bireal')
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==59:
            # 使用优化的正交化方法，避免cuSolver错误
            # self.ema = GroupEMA(feat_dim + npose + 13,Delta=True,Scale=False)
            self.norm1 = nn.LayerNorm(feat_dim+npose+13)
            # self.norm2 = nn.LayerNorm(1024)
            # self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            self.fc2 = BiLinear(1024, 1024)
            self.drop2 = nn.Dropout()  # 添加缺失的dropout层
            self.lamda1=nn.Parameter(torch.ones(1))
            #todo初始化为0.1
            self.lamda2 = nn.Parameter(torch.tensor(0.1))
            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==60:
            # 使用优化的正交化方法，避免cuSolver错误
            # self.ema = GroupEMA(feat_dim + npose + 13,Delta=True,Scale=False)
            self.entropy_reg = SoftHistogramEntropy1D(n_bins=64, vmin=-4.0, vmax=4.0, sigma=0.25, standardize=True)
            self.lambda_ent_xc     = 1e-3
            # self.norm2 = nn.LayerNorm(1024)
            # self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层

            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==62:
            # 使用优化的正交化方法，避免cuSolver错误
            # self.ema = GroupEMA(feat_dim + npose + 13,Delta=True,Scale=False)
            self.entropy_reg = SoftHistogramEntropy1D(n_bins=64, vmin=-4.0, vmax=4.0, sigma=0.25, standardize=True)
            self.lambda_ent_xc     = 1e-3
            # self.norm2 = nn.LayerNorm(1024)
            # self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层

            # self.prelu1 = nn.PReLU()
            # self.prelu2 = nn.PReLU()
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==63:
            self.register_buffer("hadamard", torch.empty(0))
            # 使用优化的正交化方法，避免cuSolver错误
            # self.ema = GroupEMA(feat_dim + npose + 13,Delta=True,Scale=False)
            self.entropy_reg = SoftHistogramEntropy1D(n_bins=64, vmin=-4.0, vmax=4.0, sigma=0.25, standardize=True)
            self.lambda_ent_xc     = 0.01
            # self.norm2 = nn.LayerNorm(1024)
            # self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            self.fc2 = BiLinear(1024, 1024)
            self.drop2 = nn.Dropout()  # 添加缺失的dropout层
            self.lamda1=nn.Parameter(torch.ones(1))
            #todo初始化为0.1
            self.lamda2 = nn.Parameter(torch.tensor(0.1))
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
            # 预构建并缓存 1024 维 Hadamard 矩阵，后续 forward 直接右乘
            self.hadamard = _build_hadamard_matrix(1024).to(self.fc2.weight.dtype)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==101:
            # self.register_buffer("hadamard", torch.empty(0))
            # 使用优化的正交化方法，避免cuSolver错误
            # self.ema = GroupEMA(feat_dim + npose + 13,Delta=True,Scale=False)
            self.entropy_reg = SoftHistogramEntropy1D(n_bins=64, vmin=-4.0, vmax=4.0, sigma=0.25, standardize=True)
            self.lambda_ent_xc     = 0.01
            # self.norm2 = nn.LayerNorm(1024)
            # self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            self.fc2 = BiLinear(1024, 1024)
            self.drop2 = nn.Dropout()  # 添加缺失的dropout层
            self.lamda1=nn.Parameter(torch.ones(1))
            #todo初始化为0.1
            self.lamda2 = nn.Parameter(torch.tensor(0.1))
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
            # 预构建并缓存 1024 维 Hadamard 矩阵，后续 forward 直接右乘
            # self.hadamard = _build_hadamard_matrix(1024).to(self.fc2.weight.dtype)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==64:
            # 使用优化的正交化方法，避免cuSolver错误
            # self.ema = GroupEMA(feat_dim + npose + 13,Delta=True,Scale=False)
            self.entropy_reg = SoftHistogramEntropy1D(n_bins=64, vmin=-4.0, vmax=4.0, sigma=0.25, standardize=True)
            self.lambda_ent_xc     = 1e-3
            # self.norm2 = nn.LayerNorm(1024)
            # self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            self.fc2 = BiLinear(1024, 1024)
            self.drop2 = nn.Dropout()  # 添加缺失的dropout层
            self.lamda1=nn.Parameter(torch.ones(1))
            #todo初始化为0.1
            self.lamda2 = nn.Parameter(torch.tensor(0.1))
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
        elif DECODER_BINARIZE_LAYER=="test" and TEST_NUM==65:
            self.register_buffer("hadamard", torch.empty(0))
            # 使用优化的正交化方法，避免cuSolver错误
            # self.ema = GroupEMA(feat_dim + npose + 13,Delta=True,Scale=False)
            # self.entropy_reg = SoftHistogramEntropy1D(n_bins=64, vmin=-4.0, vmax=4.0, sigma=0.25, standardize=True)
            # self.lambda_ent_xc     = 0.01
            # self.norm2 = nn.LayerNorm(1024)
            # self.proj = AdvancedOrthogonalProjector(feat_dim + npose + 13, learnable=False, orthogonal_method='qr')
            self.fc1 = BiLinear(feat_dim + npose + 13, 1024)
            self.drop1 = nn.Dropout()  # 添加缺失的dropout层
            self.fc2 = BiLinear(1024, 1024)
            self.drop2 = nn.Dropout()  # 添加缺失的dropout层
            self.lamda1=nn.Parameter(torch.ones(1))
            #todo初始化为0.1
            self.lamda2 = nn.Parameter(torch.tensor(0.1))
            self.decpose = nn.Linear(1024, npose)
            self.decshape = nn.Linear(1024, 10)
            self.deccam = nn.Linear(1024, 3)
            # 预构建并缓存 1024 维 Hadamard 矩阵，后续 forward 直接右乘
            self.hadamard = _build_hadamard_matrix(1024).to(self.fc2.weight.dtype)
        # ========== 新增 END =============
        else:
            raise ValueError("DECODER_BINARIZE_LAYER must be 'all','none','theta','pose','shape' or 'cam'.")



        # self.fc1 = nn.Linear(feat_dim + npose + 13, 1024)  # 第一个全连接层，输入维度为特征维度+姿势维度+13
        # self.drop1 = nn.Dropout()  # 第一个dropout层
        # self.fc2 = nn.Linear(1024, 1024)  # 第二个全连接层
        # self.drop2 = nn.Dropout()  # 第二个dropout层

        # # 定义用于解码姿势、形状和相机参数的全连接层
        # self.decpose = nn.Linear(1024, npose)
        # self.decshape = nn.Linear(1024, 10)
        # self.deccam = nn.Linear(1024, 3)

        # 使用xavier_uniform初始化解码层的权重
        if DECODER_BINARIZE_LAYER=="test" and TEST_NUM==6:
            nn.init.xavier_uniform_(self.de1cpose.weight, gain=0.01)
            nn.init.xavier_uniform_(self.de1cshape.weight, gain=0.01)
            nn.init.xavier_uniform_(self.de1ccam.weight, gain=0.01)
            nn.init.xavier_uniform_(self.de2cpose.weight, gain=0.01)
            nn.init.xavier_uniform_(self.de2cshape.weight, gain=0.01)
            nn.init.xavier_uniform_(self.de2ccam.weight, gain=0.01)
        else:
            nn.init.xavier_uniform_(self.decpose.weight, gain=0.01)
            nn.init.xavier_uniform_(self.decshape.weight, gain=0.01)
            nn.init.xavier_uniform_(self.deccam.weight, gain=0.01)

        # 初始化SMPL模型
        self.smpl = SMPL(
            SMPL_MODEL_DIR,  # SMPL模型文件的目录
            batch_size=64,  # 批处理大小
            create_transl=False  # 不创建平移参数
        )

        # 加载SMPL模型的平均参数
        mean_params = np.load(smpl_mean_params)
        init_pose = torch.from_numpy(mean_params['pose'][:]).unsqueeze(0)  # 初始化姿势参数
        init_shape = torch.from_numpy(mean_params['shape'][:].astype('float32')).unsqueeze(0)  # 初始化形状参数
        init_cam = torch.from_numpy(mean_params['cam']).unsqueeze(0)  # 初始化相机参数

        # 注册缓冲区，这些参数在训练过程中不会被视为模型参数
        self.register_buffer('init_pose', init_pose)
        self.register_buffer('init_shape', init_shape)
        self.register_buffer('init_cam', init_cam)

    def forward(self, x, init_pose=None, init_shape=None, init_cam=None, n_iter=iter_number, J_regressor=None):
        batch_size = x.shape[0]  # 获取输入特征的批处理大小

        # 如果初始化参数未提供，则使用默认的平均参数
        if init_pose is None:
            init_pose = self.init_pose.expand(batch_size, -1)
        if init_shape is None:
            init_shape = self.init_shape.expand(batch_size, -1)
        if init_cam is None:
            init_cam = self.init_cam.expand(batch_size, -1)

        # 初始化预测的姿势、形状和相机参数
        pred_pose = init_pose
        pred_shape = init_shape
        pred_cam = init_cam
        # if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==7:
        #     pred_cam = float32_to_96bit_vector(init_cam)
        #todo  -----------test  best
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==1:
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc_pose = self.fc1_pose(xc)  # 通过第一个全连接层
                xc_pose= self.drop1(xc_pose)  # 应用第一个dropout层
                xc_shape = self.fc1_shape(xc)  # 通过第一个全连接层
                xc_shape= self.drop1(xc_shape)  # 应用第一个dropout层
                xc_cam = self.fc1_cam(xc)  # 通过第一个全连接层
                xc_cam= self.drop1(xc_cam)  # 应用第一个dropout层
                pred_pose = self.decpose(xc_pose) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc_shape) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc_cam) + pred_cam  # 更新预测的相机参数
                #记录输出的分布
                # with open('output.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write(f"Iteration {i+1}:\n")  # 写入当前迭代次数
                #     f.write("x") 
                #     np.savetxt(f, x.cpu().numpy())  # 将 xc 转换为 NumPy 数组并写入文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     f.write("xc_pose") 
                #     np.savetxt(f, xc_pose.cpu().numpy())  # 将 xc_pose 转换为 NumPy 数组并写入文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     f.write("xc_shape") 
                #     np.savetxt(f, xc_shape.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     f.write("xc_cam") 
                #     np.savetxt(f, xc_cam.cpu().numpy())  # 将 xc_cam 转换为 NumPy 数组并写入文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     f.write("pred_pose") 
                #     np.savetxt(f, pred_pose.cpu().numpy())  # 将 pred_pose 转换为 NumPy 数组并写入文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     f.write("pred_shape") 
                #     np.savetxt(f, pred_shape.cpu().numpy())  # 将 pred_shape 转换为 NumPy 数组并写入文件 
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     f.write("pred_cam") 
                #     np.savetxt(f, pred_cam.cpu().numpy())  # 将 pred_cam 转换为 NumPy 数组并写入文件 
                #     f.write("-------------------------------------------------------------------")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, xc.cpu().numpy())  # 将 xc 转换为 NumPy 数组并写入文件
                #     f.write("\n============================================================================")  # 写入空行以分隔不同迭代的输出
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==2:
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc_pose = self.fc1_pose(xc)  # 通过第一个全连接层
                xc_pose= self.drop1(xc_pose)  # 应用第一个dropout层
                xc_shape = self.fc1_shape(xc)  # 通过第一个全连接层
                xc_shape= self.drop1(xc_shape)  # 应用第一个dropout层
                xc_cam = self.fc1_cam(xc)  # 通过第一个全连接层
                xc_cam= self.drop1(xc_cam)  # 应用第一个dropout层

                xc_pose = self.fc2_pose(xc_pose)  # 通过第一个全连接层
                xc_pose= self.drop2(xc_pose)  # 应用第一个dropout层
                xc_shape = self.fc2_shape(xc_shape)  # 通过第一个全连接层
                xc_shape= self.drop2(xc_shape)  # 应用第一个dropout层
                xc_cam = self.fc2_cam(xc_cam)  # 通过第一个全连接层
                xc_cam= self.drop2(xc_cam)  # 应用第一个dropout层

                pred_pose = self.decpose(xc_pose) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc_shape) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc_cam) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==3:
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc_pose = self.fc1_pose(xc)  # 通过第一个全连接层
                xc_pose= self.drop1_pose(xc_pose)  # 应用第一个dropout层
                xc_shape = self.fc1_shape(xc)  # 通过第一个全连接层
                xc_shape= self.drop1_shape(xc_shape)  # 应用第一个dropout层   
                pred_pose = self.decpose(xc_pose) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc_shape) + pred_shape  # 更新预测的形状参数

                xc_new = torch.cat([x, pred_pose, pred_shape, pred_cam], 1) 
                xc_cam= self.drop1_cam(xc_new)  # 应该应用第一个dropout层
                xc_cam=xc_new
                pred_cam = self.deccam(xc_cam) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==4:
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc_pose = self.fc1_pose(xc)  # 通过第一个全连接层
                xc_pose= self.drop1_pose(xc_pose)  # 应用第一个dropout层
                xc_shape = self.fc1_shape(xc)  # 通过第一个全连接层
                xc_shape= self.drop1_shape(xc_shape)  # 应用第一个dropout层
                xc_cam = self.fc1_cam(xc)  # 通过第一个全连接层
                xc_cam = xc_cam + xc_pose*self.adaptive_pose + xc_shape*self.adaptive_shape  # 相机参数融合
                xc_cam= self.drop1_cam(xc_cam)  # 应用第一个dropout层
                pred_pose = self.decpose(xc_pose) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc_shape) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc_cam) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==5:
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc_pose = self.fc1_pose(xc)  # 通过第一个全连接层
                xc_pose= self.drop1_pose(xc_pose)  # 应用第一个dropout层
                xc_shape = self.fc1_shape(xc)  # 通过第一个全连接层
                xc_shape= self.drop1_shape(xc_shape)  # 应用第一个dropout层
                xc_cam = self.fc1_cam(xc)  # 通过第一个全连接层
                xc_cam= self.drop1_cam(xc_cam)  # 应用第一个dropout层
                pred_pose = self.decpose(xc_pose) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc_shape) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc_cam) + pred_cam  # 更新预测的相机参数
                # with open('output1.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write(f"Iteration {i+1}:\n")  # 写入当前迭代次数
                #     f.write("x") 
                #     np.savetxt(f, x.cpu().numpy())  # 将 xc 转换为 NumPy 数组并写入文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     f.write("xc_pose") 
                #     np.savetxt(f, xc_pose.cpu().numpy())  # 将 xc_pose 转换为 NumPy 数组并写入文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     f.write("xc_shape") 
                #     np.savetxt(f, xc_shape.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     f.write("xc_cam") 
                #     np.savetxt(f, xc_cam.cpu().numpy())  # 将 xc_cam 转换为 NumPy 数组并写入文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     f.write("pred_pose") 
                #     np.savetxt(f, pred_pose.cpu().numpy())  # 将 pred_pose 转换为 NumPy 数组并写入文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     f.write("pred_shape") 
                #     np.savetxt(f, pred_shape.cpu().numpy())  # 将 pred_shape 转换为 NumPy 数组并写入文件 
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     f.write("pred_cam") 
                #     np.savetxt(f, pred_cam.cpu().numpy())  # 将 pred_cam 转换为 NumPy 数组并写入文件 
                #     f.write("-------------------------------------------------------------------")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, xc.cpu().numpy())  # 将 xc 转换为 NumPy 数组并写入文件
                #     f.write("\n============================================================================")  # 写入空行以分隔不同迭代的输出
            #todo将迭代的共享层思想转变为不共享权重
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==6:
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc_pose = self.fc1_pose(xc)  # 通过第一个全连接层
                xc_pose= self.drop1_pose(xc_pose)  # 应用第一个dropout层
                xc_shape = self.fc1_shape(xc)  # 通过第一个全连接层
                xc_shape= self.drop1_shape(xc_shape)  # 应用第一个dropout层
                xc_cam = self.fc1_cam(xc)  # 通过第一个全连接层
                xc_cam= self.drop1_cam(xc_cam)  # 应用第一个dropout层
                pred_pose = self.de1cpose(xc_pose) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.de1cshape(xc_shape) + pred_shape  # 更新预测的形状参数
                pred_cam = self.de1ccam(xc_cam) + pred_cam  # 更新预测的相机参数
                xc2 = torch.cat([x, pred_pose, pred_shape, pred_cam], 1) 
                xc_pose = self.fc2_pose(xc2)  # 通过第一个全连接层
                xc_pose= self.drop2_pose(xc_pose)  # 应用第一个dropout层
                xc_shape = self.fc2_shape(xc2)  # 通过第一个全连接层
                xc_shape= self.drop2_shape(xc_shape)  # 应用第一个dropout层
                xc_cam = self.fc2_cam(xc2)  # 通过第一个全连接层
                xc_cam= self.drop2_cam(xc_cam)  # 应用第一个dropout层
                pred_pose = self.de2cpose(xc_pose) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.de2cshape(xc_shape) + pred_shape  # 更新预测的形状参数
                pred_cam = self.de2ccam(xc_cam) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==7:
            for i in range(n_iter):
                pred_cam_bi=float32_to_96bit_vector(pred_cam).to(pred_cam.device)
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam_bi], 1)  # 将输入特征与预测参数拼接
                xc_pose = self.fc1_pose(xc)  # 通过第一个全连接层
                xc_pose= self.drop1_pose(xc_pose)  # 应用第一个dropout层
                xc_shape = self.fc1_shape(xc)  # 通过第一个全连接层
                xc_shape= self.drop1_shape(xc_shape)  # 应用第一个dropout层
                xc_cam = self.fc1_cam(xc)  # 通过第一个全连接层
                xc_cam= self.drop1_cam(xc_cam)  # 应用第一个dropout层
                pred_pose = self.decpose(xc_pose) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc_shape) + pred_shape  # 更新预测的形状参数
                # pred_cam = self.deccam(xc_cam) + pred_cam  # 更新预测的相机参数
                pred_cam = self.deccam(xc_cam) + pred_cam_bi  # 更新预测的相机参数
                pred_cam=bits_to_float32(pred_cam).to(pred_cam.device)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==8:
            for i in range(n_iter):

                pred_cam_bi=cam_encode(pred_cam, self.A.to(pred_cam.device))
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam_bi], 1)  # 将输入特征与预测参数拼接
                xc_pose = self.fc1_pose(xc)  # 通过第一个全连接层
                xc_pose= self.drop1_pose(xc_pose)  # 应用第一个dropout层
                xc_shape = self.fc1_shape(xc)  # 通过第一个全连接层
                xc_shape= self.drop1_shape(xc_shape)  # 应用第一个dropout层
                xc_cam = self.fc1_cam(xc)  # 通过第一个全连接层
                xc_cam= self.drop1_cam(xc_cam)  # 应用第一个dropout层
                pred_pose = self.decpose(xc_pose) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc_shape) + pred_shape  # 更新预测的形状参数
                # pred_cam = self.deccam(xc_cam) + pred_cam  # 更新预测的相机参数
                pred_cam = self.deccam(xc_cam) + pred_cam_bi  # 更新预测的相机参数
                pred_cam=cam_decode(pred_cam, self.A.to(pred_cam.device))
#note定义一个预处理pose、shape、cam的全连接层，先将其映射到高维当中，保持其全精度，该模型为全精度模型baseline
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==9:
            for i in range(n_iter):
                # print(x.shape, pred_pose.shape, pred_shape.shape, pred_cam.shape)
                token=self.fc0(torch.cat([pred_pose, pred_shape, pred_cam], 1))
                xc = torch.cat([x, token], 1)  # 将输入特征与预测参数拼接
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                xc = self.fc2(xc)  # 通过第二个全连接层
                xc = self.drop2(xc)  # 应用第二个dropout层
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==10:
            for i in range(n_iter):
                # print(x.shape, pred_pose.shape, pred_shape.shape, pred_cam.shape)
                token=self.fc0(torch.cat([pred_pose, pred_shape, pred_cam], 1))
                xc = torch.cat([x, token], 1)  # 将输入特征与预测参数拼接
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                xc = self.fc2(xc)  # 通过第二个全连接层
                xc = self.drop2(xc)  # 应用第二个dropout层
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
    #note对token进行归一化 降低网络层数，拓展节点数           
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==11:
            for i in range(n_iter):
                # print(x.shape, pred_pose.shape, pred_shape.shape, pred_cam.shape)
                token=self.fc0(torch.cat([pred_pose, pred_shape, pred_cam], 1))
                xc = torch.cat([x, token], 1)  # 将输入特征与预测参数拼接
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
    #note，量化版本
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==12:
            for i in range(n_iter):
                # print(x.shape, pred_pose.shape, pred_shape.shape, pred_cam.shape)
                token=self.fc0(torch.cat([pred_pose, pred_shape, pred_cam], 1))
                xc = torch.cat([x, token], 1)  # 将输入特征与预测参数拼接
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==13:
            for i in range(n_iter):
                token=self.fc0(torch.cat([pred_pose, pred_shape, pred_cam], 1))
                xc = torch.cat([x, token], 1)  # 将输入特征与预测参数拼接
                xc_pose = self.fc1_pose(xc)  # 通过第一个全连接层
                xc_pose= self.drop1(xc_pose)  # 应用第一个dropout层
                xc_shape = self.fc1_shape(xc)  # 通过第一个全连接层
                xc_shape= self.drop1(xc_shape)  # 应用第一个dropout层
                xc_cam = self.fc1_cam(xc)  # 通过第一个全连接层
                xc_cam= self.drop1(xc_cam)  # 应用第一个dropout层
                pred_pose = self.decpose(xc_pose) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc_shape) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc_cam) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==14:
            for i in range(n_iter):
                token=self.fc0(torch.cat([pred_pose, pred_shape, pred_cam], 1))
                xc = torch.cat([x, token], 1)  # 将输入特征与预测参数拼接
                xc_pose = self.fc1_pose(xc)  # 通过第一个全连接层
                xc_pose= self.drop1(xc_pose)  # 应用第一个dropout层
                xc_shape = self.fc1_shape(xc)  # 通过第一个全连接层
                xc_shape= self.drop1(xc_shape)  # 应用第一个dropout层
                xc_cam = self.fc1_cam(xc)  # 通过第一个全连接层
                xc_cam= self.drop1(xc_cam)  # 应用第一个dropout层
                pred_pose = self.decpose(xc_pose) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc_shape) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc_cam) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==15:
            for i in range(n_iter):
                pose_high = self.pose_proj.encode(pred_pose)
                shape_high = self.shape_proj.encode(pred_shape)
                cam_high = self.cam_proj.encode(pred_cam)
                # 分组EMA
                pose_bin, entropy_pose = self.ema_pose(pose_high)
                shape_bin, entropy_shape = self.ema_shape(shape_high)
                cam_bin, entropy_cam = self.ema_cam(cam_high)
                # 保存熵，便于外部loss调用
                self.last_entropy_pose = entropy_pose
                self.last_entropy_shape = entropy_shape
                self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_bin, shape_bin, cam_bin], 1))
                xc = torch.cat([x, token], 1)
                pc=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
                #记录输出的分布
                # with open('output.txt', 'a') as f:  # 以追加模式打开文件
                #     np.savetxt(f, pc.cpu().numpy())  # 将 xc 转换为 NumPy 数组并写入文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                    # f.write("\n============================================================================")
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==16:
            for i in range(n_iter):
                pose_high = self.pose_proj.encode(pred_pose)
                shape_high = self.shape_proj.encode(pred_shape)
                cam_high = self.cam_proj.encode(pred_cam)
                token = self.fc0(torch.cat([pose_high, shape_high, cam_high], 1))
                xc = torch.cat([x, token], 1)
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==17:
            for i in range(n_iter):
                # pose_high = self.pose_proj.encode(pred_pose)
                # shape_high = self.shape_proj.encode(pred_shape)
                # cam_high = self.cam_proj.encode(pred_cam)
                # # 分组EMA
                pose_bin, entropy_pose = self.ema_pose(pred_pose)
                shape_bin, entropy_shape = self.ema_shape(pred_shape)
                cam_bin, entropy_cam = self.ema_cam(pred_cam)
                # 保存熵，便于外部loss调用
                self.last_entropy_pose = entropy_pose
                self.last_entropy_shape = entropy_shape
                self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_bin, shape_bin, cam_bin], 1))
                xc = torch.cat([x, token], 1)
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                pred_pose = self.decpose(xc) + pred_pose
                pred_shape = self.decshape(xc) + pred_shape
                pred_cam = self.deccam(xc) + pred_cam
                # pred_pose = self.pose_proj.decode(pred_pose_high)
                # pred_shape = self.shape_proj.decode(pred_shape_high)
                # pred_cam = self.cam_proj.decode(pred_cam_high)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==18:
            for i in range(n_iter):
                pose_high, pose_mean, pose_std = self.pose_proj.encode(pred_pose, return_stat=True)
                shape_high, shape_mean, shape_std = self.shape_proj.encode(pred_shape, return_stat=True)
                cam_high, cam_mean, cam_std = self.cam_proj.encode(pred_cam, return_stat=True)
                token = self.fc0(torch.cat([pose_high, shape_high, cam_high], 1))
                xc = torch.cat([x, token], 1)
                xc = self.fc1(xc)
                xc = self.drop1(xc)
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high, mean=pose_mean, std=pose_std)
                pred_shape = self.shape_proj.decode(pred_shape_high, mean=shape_mean, std=shape_std)
                pred_cam = self.cam_proj.decode(pred_cam_high, mean=cam_mean, std=cam_std)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==19:
            for i in range(n_iter):
                pose_high = self.pose_proj.encode(pred_pose)
                shape_high = self.shape_proj.encode(pred_shape)
                cam_high = self.cam_proj.encode(pred_cam)
                # 分组EMA
                # pose_bin, entropy_pose = self.ema_pose(pose_high)
                # shape_bin, entropy_shape = self.ema_shape(shape_high)
                # cam_bin, entropy_cam = self.ema_cam(cam_high)
                # 保存熵，便于外部loss调用
                # self.last_entropy_pose = entropy_pose
                # self.last_entropy_shape = entropy_shape
                # self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_high, shape_high, cam_high], 1))
                xc = torch.cat([x, token], 1)
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==20:
            for i in range(n_iter):
                pose_high = self.pose_adjust(self.pose_proj.encode(pred_pose))
                shape_high = self.shape_adjust(self.shape_proj.encode(pred_shape))
                cam_high = self.cam_adjust(self.cam_proj.encode(pred_cam))
                # 分组EMA
                pose_bin, entropy_pose = self.ema_pose(pose_high)
                shape_bin, entropy_shape = self.ema_shape(shape_high)
                cam_bin, entropy_cam = self.ema_cam(cam_high)
                # 保存熵，便于外部loss调用
                self.last_entropy_pose = entropy_pose
                self.last_entropy_shape = entropy_shape
                self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_bin, shape_bin, cam_bin], 1))
                xc = torch.cat([x, token], 1)
                # pc=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
                # #记录输出的分布
                # with open('output.txt', 'a') as f:  # 以追加模式打开文件
                #     np.savetxt(f, pc.cpu().numpy())  # 将 xc 转换为 NumPy 数组并写入文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==21:
            for i in range(n_iter):
                pose_high = self.pose_adjust(self.pose_proj.encode(pred_pose))
                shape_high = self.shape_adjust(self.shape_proj.encode(pred_shape))
                cam_high = self.cam_adjust(self.cam_proj.encode(pred_cam))
                # 分组EMA
                pose_bin, entropy_pose = self.ema_pose(pose_high)
                shape_bin, entropy_shape = self.ema_shape(shape_high)
                cam_bin, entropy_cam = self.ema_cam(cam_high)
                pose_bin = self.ln_pose(pose_bin)
                shape_bin = self.ln_shape(shape_bin)
                cam_bin = self.ln_cam(cam_bin)
                # 保存熵，便于外部loss调用
                self.last_entropy_pose = entropy_pose
                self.last_entropy_shape = entropy_shape
                self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_bin, shape_bin, cam_bin], 1))
                xc = torch.cat([x, token], 1)
                # pc=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
                # #记录输出的分布
                # with open('output.txt', 'a') as f:  # 以追加模式打开文件
                #     np.savetxt(f, pc.cpu().numpy())  # 将 xc 转换为 NumPy 数组并写入文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==22:
            for i in range(n_iter):
                pose_high = self.pose_proj.encode(pred_pose)
                shape_high = self.shape_proj.encode(pred_shape)
                cam_high = self.cam_proj.encode(pred_cam)
                # 分组EMA
                pose_bin, entropy_pose = self.ema_pose(pose_high)
                shape_bin, entropy_shape = self.ema_shape(shape_high)
                cam_bin, entropy_cam = self.ema_cam(cam_high)
                pose_bin = torch.clamp(pose_bin, -1, 1)
                shape_bin = torch.clamp(shape_bin, -1, 1)
                cam_bin = torch.clamp(cam_bin, -1, 1)
                # 保存熵，便于外部loss调用
                self.last_entropy_pose = entropy_pose
                self.last_entropy_shape = entropy_shape
                self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_bin, shape_bin, cam_bin], 1))
                xc = torch.cat([x, token], 1)
                pc=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==23:
            for i in range(n_iter):
                pose_high = self.pose_proj.encode(pred_pose)
                shape_high = self.shape_proj.encode(pred_shape)
                cam_high = self.cam_proj.encode(pred_cam)
                # 分组EMA
                pose_bin, entropy_pose = self.ema_pose(pose_high)
                shape_bin, entropy_shape = self.ema_shape(shape_high)
                cam_bin, entropy_cam = self.ema_cam(cam_high)
                pose_bin = torch.clamp(pose_bin, -1, 1)
                shape_bin = torch.clamp(shape_bin, -1, 1)
                cam_bin = torch.clamp(cam_bin, -1, 1)
                # 保存熵，便于外部loss调用
                self.last_entropy_pose = entropy_pose
                self.last_entropy_shape = entropy_shape
                self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_bin, shape_bin, cam_bin], 1))
                xc = torch.cat([x, token], 1)
                pc=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                # xc = self.fc2(xc)  # 通过第一个全连接层
                # xc = self.drop2(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==24:
            for i in range(n_iter):
                pose_high = self.pose_proj.encode(pred_pose)
                shape_high = self.shape_proj.encode(pred_shape)
                cam_high = self.cam_proj.encode(pred_cam)
                # 分组EMA
                # pose_bin, entropy_pose = self.ema_pose(pose_high)
                # shape_bin, entropy_shape = self.ema_shape(shape_high)
                # cam_bin, entropy_cam = self.ema_cam(cam_high)
                pose_high = torch.clamp(pose_high, -1, 1)
                shape_high = torch.clamp(shape_high, -1, 1)
                cam_high = torch.clamp(cam_high, -1, 1)
                # 保存熵，便于外部loss调用
                # self.last_entropy_pose = entropy_pose
                # self.last_entropy_shape = entropy_shape
                # self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_high, shape_high, cam_high], 1))
                xc = torch.cat([x, token], 1)
                pc=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                # xc = self.fc2(xc)  # 通过第一个全连接层
                # xc = self.drop2(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==25:
            for i in range(n_iter):
                pose_high = self.pose_proj.encode(pred_pose)
                shape_high = self.shape_proj.encode(pred_shape)
                cam_high = self.cam_proj.encode(pred_cam)
                # 分组EMA
                # pose_bin, entropy_pose = self.ema_pose(pose_high)
                # shape_bin, entropy_shape = self.ema_shape(shape_high)
                # cam_bin, entropy_cam = self.ema_cam(cam_high)
                pose_high = torch.clamp(pose_high, -1, 1)
                shape_high = torch.clamp(shape_high, -1, 1)
                cam_high = torch.clamp(cam_high, -1, 1)
                # 保存熵，便于外部loss调用
                # self.last_entropy_pose = entropy_pose
                # self.last_entropy_shape = entropy_shape
                # self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_high, shape_high, cam_high], 1))
                xc = torch.cat([x, token], 1)
                pc=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                xc = self.fc2(xc)  # 通过第一个全连接层
                xc = self.drop2(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
        #todo 取消concat结构
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==26:
            for i in range(n_iter):
                # pose_high = self.pose_proj.encode(pred_pose)
                # shape_high = self.shape_proj.encode(pred_shape)
                # cam_high = self.cam_proj.encode(pred_cam)
                # 分组EMA
                # pose_bin, entropy_pose = self.ema_pose(pose_high)
                # shape_bin, entropy_shape = self.ema_shape(shape_high)
                # cam_bin, entropy_cam = self.ema_cam(cam_high)
                # pose_high = torch.clamp(pose_high, -1, 1)
                # shape_high = torch.clamp(shape_high, -1, 1)
                # cam_high = torch.clamp(cam_high, -1, 1)
                # 保存熵，便于外部loss调用
                # self.last_entropy_pose = entropy_pose
                # self.last_entropy_shape = entropy_shape
                # self.last_entropy_cam = entropy_cam
                # token = self.fc0(torch.cat([pose_high, shape_high, cam_high], 1))

                xc = self.fc1(x)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                xc = self.fc2(xc)  # 通过第一个全连接层
                xc = self.drop2(xc)  # 应用第一个dropout层
                pred_pose= self.decpose(xc) + pred_pose
                pred_shape= self.decshape(xc) + pred_shape
                pred_cam= self.deccam(xc) + pred_cam
                # pred_pose = self.pose_proj.decode(pred_pose_high)
                # pred_shape = self.shape_proj.decode(pred_shape_high)
                # pred_cam = self.cam_proj.decode(pred_cam_high)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==27:
            for i in range(n_iter):
                pose_high = self.pose_proj.encode(pred_pose)
                shape_high = self.shape_proj.encode(pred_shape)
                cam_high = self.cam_proj.encode(pred_cam)
                # 分组EMA
                pose_bin, entropy_pose = self.ema_pose(pose_high)
                shape_bin, entropy_shape = self.ema_shape(shape_high)
                cam_bin, entropy_cam = self.ema_cam(cam_high)
                pose_high = torch.clamp(pose_high, -1, 1)
                shape_high = torch.clamp(shape_high, -1, 1)
                cam_high = torch.clamp(cam_high, -1, 1)
                # 保存熵，便于外部loss调用
                self.last_entropy_pose = entropy_pose
                self.last_entropy_shape = entropy_shape
                self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_high, shape_high, cam_high], 1))
                xc = torch.cat([x, token], 1)
                pc=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                xc = self.fc2(xc)  # 通过第一个全连接层
                xc = self.drop2(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==28:
            for i in range(n_iter):
                pose_high = self.pose_proj.encode(pred_pose)
                shape_high = self.shape_proj.encode(pred_shape)
                cam_high = self.cam_proj.encode(pred_cam)
                # 分组EMA
                pose_bin, entropy_pose = self.ema_pose(pose_high)
                shape_bin, entropy_shape = self.ema_shape(shape_high)
                cam_bin, entropy_cam = self.ema_cam(cam_high)
                pose_high = torch.clamp(pose_high, -1, 1)
                shape_high = torch.clamp(shape_high, -1, 1)
                cam_high = torch.clamp(cam_high, -1, 1)
                # 保存熵，便于外部loss调用
                self.last_entropy_pose = entropy_pose
                self.last_entropy_shape = entropy_shape
                self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_high, shape_high, cam_high], 1))
                xc = torch.cat([x, token], 1)
                pc=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                xc = self.fc2(xc)  # 通过第一个全连接层
                xc = self.drop2(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==29:
            for i in range(n_iter):
                pose_high = self.pose_proj.encode(pred_pose)
                shape_high = self.shape_proj.encode(pred_shape)
                cam_high = self.cam_proj.encode(pred_cam)
                # 分组EMA
                pose_bin, entropy_pose = self.ema_pose(pose_high)
                shape_bin, entropy_shape = self.ema_shape(shape_high)
                cam_bin, entropy_cam = self.ema_cam(cam_high)
                pose_high = torch.clamp(pose_high, -1, 1)
                shape_high = torch.clamp(shape_high, -1, 1)
                cam_high = torch.clamp(cam_high, -1, 1)
                # 保存熵，便于外部loss调用
                self.last_entropy_pose = entropy_pose
                self.last_entropy_shape = entropy_shape
                self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_high, shape_high, cam_high], 1))
                xc = torch.cat([x, token], 1)
                pc=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                xc = self.fc2(xc)  # 通过第一个全连接层
                xc = self.drop2(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==30:
            for i in range(n_iter):
                pose_high = self.pose_proj.encode(pred_pose)
                shape_high = self.shape_proj.encode(pred_shape)
                cam_high = self.cam_proj.encode(pred_cam)
                # 分组EMA
                pose_bin, entropy_pose = self.ema_pose(pose_high)
                shape_bin, entropy_shape = self.ema_shape(shape_high)
                cam_bin, entropy_cam = self.ema_cam(cam_high)
                pose_high = torch.clamp(pose_high, -1, 1)
                shape_high = torch.clamp(shape_high, -1, 1)
                cam_high = torch.clamp(cam_high, -1, 1)
                # 保存熵，便于外部loss调用
                self.last_entropy_pose = entropy_pose
                self.last_entropy_shape = entropy_shape
                self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_high, shape_high, cam_high], 1))
                xc = torch.cat([x, token], 1)
                pc=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                xc = self.fc2(xc)  # 通过第一个全连接层
                xc = self.drop2(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==31:
            for i in range(n_iter):
                pose_high = self.pose_proj.encode(pred_pose)
                shape_high = self.shape_proj.encode(pred_shape)
                cam_high = self.cam_proj.encode(pred_cam)
                # 分组EMA
                pose_bin, entropy_pose = self.ema_pose(pose_high)
                shape_bin, entropy_shape = self.ema_shape(shape_high)
                cam_bin, entropy_cam = self.ema_cam(cam_high)
                pose_high = torch.clamp(pose_high, -1, 1)
                shape_high = torch.clamp(shape_high, -1, 1)
                cam_high = torch.clamp(cam_high, -1, 1)
                # 保存熵，便于外部loss调用
                self.last_entropy_pose = entropy_pose
                self.last_entropy_shape = entropy_shape
                self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_high, shape_high, cam_high], 1))
                xc = torch.cat([x, token], 1)
                pc=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                # xc = self.fc2(xc)  # 通过第一个全连接层
                # xc = self.drop2(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==32:
            for i in range(n_iter):
                # print(x.shape, pred_pose.shape, pred_shape.shape, pred_cam.shape)
                token=self.fc0(torch.cat([pred_pose, pred_shape, pred_cam], 1))
                xc = torch.cat([x, token], 1)  # 将输入特征与预测参数拼接
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                xc = self.fc2(xc)  # 通过第一个全连接层
                xc = self.drop2(xc)  # 应用第一个dropout层
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==33:
            for i in range(n_iter):
                pose_high = self.pose_proj.encode(pred_pose)
                shape_high = self.shape_proj.encode(pred_shape)
                cam_high = self.cam_proj.encode(pred_cam)
                # 分组EMA
                pose_bin, entropy_pose = self.ema_pose(pose_high)
                shape_bin, entropy_shape = self.ema_shape(shape_high)
                cam_bin, entropy_cam = self.ema_cam(cam_high)
                pose_high = torch.clamp(pose_high, -1, 1)
                shape_high = torch.clamp(shape_high, -1, 1)
                cam_high = torch.clamp(cam_high, -1, 1)
                # 保存熵，便于外部loss调用
                self.last_entropy_pose = entropy_pose
                self.last_entropy_shape = entropy_shape
                self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_high, shape_high, cam_high], 1))
                xc = torch.cat([x, token], 1)
                pc=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                xc = self.fc2(xc)  # 通过第一个全连接层
                xc = self.drop2(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==34:
            for i in range(n_iter):
                pose_high = self.pose_proj.encode(pred_pose)
                shape_high = self.shape_proj.encode(pred_shape)
                cam_high = self.cam_proj.encode(pred_cam)
                # 分组EMA
                pose_bin, entropy_pose = self.ema_pose(pose_high)
                shape_bin, entropy_shape = self.ema_shape(shape_high)
                cam_bin, entropy_cam = self.ema_cam(cam_high)
                pose_bin = torch.clamp(pose_bin, -1, 1)
                shape_bin = torch.clamp(shape_bin, -1, 1)
                cam_bin = torch.clamp(cam_bin, -1, 1)
                # 保存熵，便于外部loss调用
                self.last_entropy_pose = entropy_pose
                self.last_entropy_shape = entropy_shape
                self.last_entropy_cam = entropy_cam
                token = self.fc0(torch.cat([pose_bin, shape_bin, cam_bin], 1))
                xc = torch.cat([x, token], 1)
                pc=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                pred_pose_high = self.decpose(xc) + pose_high
                pred_shape_high = self.decshape(xc) + shape_high
                pred_cam_high = self.deccam(xc) + cam_high
                pred_pose = self.pose_proj.decode(pred_pose_high)
                pred_shape = self.shape_proj.decode(pred_shape_high)
                pred_cam = self.cam_proj.decode(pred_cam_high)
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==35:
            for i in range(n_iter):
                # print(x.shape, pred_pose.shape, pred_shape.shape, pred_cam.shape)
                token=self.fc0(torch.cat([pred_pose, pred_shape, pred_cam], 1))
                xc = torch.cat([x, token], 1)  # 将输入特征与预测参数拼接
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                xc = self.fc2(xc)  # 通过第一个全连接层
                xc = self.drop2(xc)  # 应用第一个dropout层
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==37:
            for i in range(n_iter):
                # print(x.shape, pred_pose.shape, pred_shape.shape, pred_cam.shape)
                token=self.fc0(torch.cat([pred_pose, pred_shape, pred_cam], 1))
                xc = torch.cat([x, token], 1)  # 将输入特征与预测参数拼接
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                xc = self.prelu1(xc)
                xc = self.fc2(xc)  # 通过第一个全连接层
                xc = self.drop2(xc)  # 应用第一个dropout层
                xc = self.prelu2(xc)
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==38:
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc_encoded = self.proj.encode(xc)  # 使用encode方法而不是直接调用
                self.olproj_loss = self.proj.compute_loss(xc_encoded)
                xc = self.fc1(xc_encoded)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                # xc = self.proj(xc)  # 通过投影层
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==39:
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                # xc_encoded = self.proj.encode(xc)  # 使用encode方法而不是直接调用
                # self.olproj_loss = self.proj.compute_loss(xc_encoded)
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                # xc = self.proj(xc)  # 通过投影层
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==40:
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc_encoded = self.proj.encode(xc)  # 使用encode方法而不是直接调用

                self.olproj_loss = self.proj.compute_loss(xc_encoded)
                out = xc_encoded
                xc = self.fc1(xc_encoded)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                # test40act1=xc
                # xc = self.proj(xc)  # 通过投影层
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
                # with open('test40out.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, out.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('test40act1.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, test40act1.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==41:
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc_encoded = self.proj.encode(xc)  # 使用encode方法而不是直接调用
                self.olproj_loss = self.proj.compute_loss(xc_encoded)
                out=xc_encoded
                xc = self.fc1(xc_encoded)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                test41act1=xc
                xc = self.fc2(xc)  # 通过第二个全连接层
                xc = self.drop2(xc)  # 应用第二个dropout层
                test41act2=xc
                # xc = self.proj(xc)  # 通过投影层  
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
                # with open('test41out.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, out.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('test41act1.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, test41act1.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('test41act2.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, test41act2.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==42:
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                # xc_encoded = self.proj.encode(xc)  # 使用encode方法而不是直接调用
                # self.olproj_loss = self.proj.compute_loss(xc_encoded)
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                xc = self.fc2(xc)  # 通过第二个全连接层
                xc = self.drop2(xc)  # 应用第二个dropout层
                # xc = self.proj(xc)  # 通过投影层  
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==43:
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc= self.proj1.encode(xc)  # 使用encode方法而不是直接调用
                self.olproj_loss = self.proj1.compute_loss(xc_encoded)#note这里存在问题，需要进一步区分
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                xc= self.proj2.encode(xc)  # 使用encode方法而不是直接调用
                xc = self.fc2(xc)  # 通过第二个全连接层
                xc = self.drop2(xc)  # 应用第二个dropout层
                # xc = self.proj(xc)  # 通过投影层  
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==44:
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc= self.proj.encode(xc)  # 使用encode方法而不是直接调用
                self.olproj_loss = self.proj.compute_loss(xc)
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                
                xc , loss = self.ema(xc)
                self.last_entropy_loss = loss
                xc = self.fc2(xc)  # 通过第二个全连接层
                xc = self.drop2(xc)  # 应用第二个dropout层
                # xc = self.proj(xc)  # 通过投影层  
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
                
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==45:
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc= self.proj.encode(xc)  # 使用encode方法而不是直接调用
                # self.olproj_loss = self.proj.compute_loss(xc)
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                # xc , loss = self.ema(xc)
                # self.last_entropy_loss = loss
                # xc = self.fc2(xc)  # 通过第二个全连接层
                # xc = self.drop2(xc)  # 应用第二个dropout层
                # xc = self.proj(xc)  # 通过投影层  
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
        
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==46:
            for i in range(n_iter):

                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                mean = xc.mean(dim=-1, keepdim=True)
                std = xc.std(dim=-1,keepdim=True)
                xc = (xc - mean) / (std + 1e-6)
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
                # with open('test46out0.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, out0.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('test46out1.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, out1.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('test46act1.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, act1.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==48:
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc_encoded = self.proj.encode(xc)  # 使用encode方法而不是直接调用
                self.olproj_loss = self.proj.compute_loss(xc_encoded)
                out=xc_encoded
                xc = self.fc1(xc_encoded)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                # test41act1=xc
                xc = self.fc2(xc)  # 通过第二个全连接层
                xc = self.drop2(xc)  # 应用第二个dropout层
                # test41act2=xc
                # xc = self.proj(xc)  # 通过投影层  
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==52:
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                # xc1=xc
                xc_encoded = self.proj.encode(xc)  # 使用encode方法而不是直接调用
                # xc2=xc_encoded
                self.olproj_loss = self.proj.compute_loss(xc_encoded)
                # out=xc_encoded
                xc = self.fc1(xc_encoded)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                # fc1=xc
                xc , loss = self.ema(xc)
                fc1_ema=xc
                self.last_entropy_loss = loss
                xc = self.fc2(xc)  # 通过第二个全连接层
                xc = self.drop2(xc)  # 应用第二个dropout层
                fc2=xc
                # test41act2=xc
                # xc = self.proj(xc)  # 通过投影层  
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
                # with open('test52xc1.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, xc1.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('test52xc2.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, xc2.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('test52fc1.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, fc1.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('test52fc1_ema.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, fc1_ema.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('test52fc2.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, fc2.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件

        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==54:
            for i in range(n_iter):

                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                # xc1=xc
                xc ,loss = self.ema(xc)
                # xc2=xc
                self.last_entropy_loss = loss
                mean = xc.mean(dim=-1, keepdim=True)
                std = xc.std(dim=-1,keepdim=True)
                xc = (xc - mean) / (std + 1e-6)
                xc3=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                # fc1=xc
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
                # with open('test54xc3.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, xc3.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('test54xc1.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, xc1.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('test54xc2.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, xc2.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('test54fc1.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, fc1.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==55:
            for i in range(n_iter):

                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc = self.norm(xc)  # 应用ActNorm层
                # xc1=xc
                # xc ,loss = self.ema(xc)
                # xc2=xc
                # self.last_entropy_loss = loss
                mean = xc.mean(dim=-1, keepdim=True)
                std = xc.std(dim=-1,keepdim=True)
                xc = (xc - mean) / (std + 1e-6)
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                # fc1=xc
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==56:
            for i in range(n_iter):

                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc = self.norm1(xc)  # 应用ActNorm层
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                xc = self.norm2(xc)  # 应用ActNorm层
                xc = self.fc2(xc)  # 通过第二个全连接层
                xc = self.drop2(xc)  # 应用第二个dropout层
                # fc1=xc
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
                # fc1=xc
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数

        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==58:
            for i in range(n_iter):
                # print(x.shape)
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc = self.norm1(xc)  # 应用ActNorm层
                xc = self.mlp(xc)  # 通过第一个全连接层
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
                # fc1=xc
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==59:
            for i in range(n_iter):

                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc = self.norm1(xc)  # 应用ActNorm层
                xc1 = self.fc1(xc)  # 通过第一个全连接层
                xc1 = self.drop1(xc1)  # 应用第一个dropout层
                # xc = self.norm2(xc)  # 应用ActNorm层
                xc2 = self.fc2(xc1)  # 通过第二个全连接层
                xc2 = self.drop2(xc2)  # 应用第二个dropout层

                xc = self.lamda1 * xc1 + self.lamda2 * xc2

                # fc1=xc
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数

        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==60:
            ent_loss = 0.0 
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc ,H_xc,_ =self.entropy_reg(xc)
                xc1 = self.fc1(xc)  # 通过第一个全连接层
                xc1 = self.drop1(xc1)  # 应用第一个dropout层

                # fc1=xc
                pred_pose = self.decpose(xc1) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc1) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc1) + pred_cam  # 更新预测的相机参数
                self.ent_loss = ent_loss - self.lambda_ent_xc    * H_xc 
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==101:
            ent_loss = 0.0 
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼
                # xc ,H_xc,_ =self.entropy_reg(xc)
                xc1 = self.fc1(xc)  # 通过第一个全连接层
                xc1 = self.drop1(xc1)  # 应用第一个dropout层
                # xc = self.norm2(xc)  # 应用ActNorm层
                xc2 = self.fc2(xc1)  # 通过第二个全连接层
                xc2 = self.drop2(xc2)  # 应用第二个dropout层
                
                # 直接使用预先缓存的 Hadamard 矩阵，避免每次构建/迭代FWHT
                xc = xc1  +  xc2
                # fc1=xc
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
                # self.ent_loss = ent_loss - self.lambda_ent_xc    * H_xc 
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==63:
            ent_loss = 0.0 
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                out0=xc
                xc ,H_xc,_ =self.entropy_reg(xc)
                out=xc
                xc1 = self.fc1(xc)  # 通过第一个全连接层
                xc1 = self.drop1(xc1)  # 应用第一个dropout层
                # xc = self.norm2(xc)  # 应用ActNorm层
                xc2 = self.fc2(xc1)  # 通过第二个全连接层
                xc2 = self.drop2(xc2)  # 应用第二个dropout层
                
                # 直接使用预先缓存的 Hadamard 矩阵，避免每次构建/迭代FWHT
                xc = self.lamda1 * (xc1 @ self.hadamard) + self.lamda2 * xc2
                l1=self.lamda1* (xc1 @ self.hadamard)
                l2=self.lamda2* xc2
                x1=xc1
                x1h=xc1 @ self.hadamard
                x2=xc2
                mix=xc
                # fc1=xc
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
                self.ent_loss = ent_loss - self.lambda_ent_xc    * H_xc 
                # with open('rbonnp_l1.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, l1.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('rbonnp_l2.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, l2.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('rbonnp_x1.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, x1.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('rbonnp_x1h.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, x1h.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('rbonnp_x2.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, x2.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('rbonnp_xc00.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, out0.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('rbonnp_xc0.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, out.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('rbonnp_mix.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, mix.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==64:
            ent_loss = 0.0 
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                xc ,H_xc,_ =self.entropy_reg(xc)
                xc1 = self.fc1(xc)  # 通过第一个全连接层
                xc1 = self.drop1(xc1)  # 应用第一个dropout层
                # xc = self.norm2(xc)  # 应用ActNorm层
                xc2 = self.fc2(xc1)  # 通过第二个全连接层
                xc2 = self.drop2(xc2)  # 应用第二个dropout层

                xc = self.lamda1 * xc1 + self.lamda2 * xc2

                # fc1=xc
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
                self.ent_loss = ent_loss - self.lambda_ent_xc    * H_xc 
        if DECODER_BINARIZE_LAYER=="test"and TEST_NUM==65:
            ent_loss = 0.0 
            for i in range(n_iter):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                out0 = xc
                # xc ,H_xc,_ =self.entropy_reg(xc)
                xc1 = self.fc1(xc)  # 通过第一个全连接层
                xc1 = self.drop1(xc1)  # 应用第一个dropout层
                # xc = self.norm2(xc)  # 应用ActNorm层
                xc2 = self.fc2(xc1)  # 通过第二个全连接层
                xc2 = self.drop2(xc2)  # 应用第二个dropout层

                # 直接使用预先缓存的 Hadamard 矩阵，避免每次构建/迭代FWHT
                xc = self.lamda1 * (xc1 @ self.hadamard) + self.lamda2 * xc2
                out1 = xc
                # fc1=xc
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
                # with open('react_xc0.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, out0.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('react_mix.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, out1.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # # self.ent_loss = ent_loss - self.lambda_ent_xc    * H_xc 
        #todo --------------------------------------
        if KEEP_LAST_LAYER_FULL_PRECISION==False and DECODER_BINARIZE_LAYER!="test":
        # 迭代更新预测参数
            for i in range(n_iter):
                # print(x.shape, pred_pose.shape, pred_shape.shape, pred_cam.shape)
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                out=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                # xc1=xc
                xc = self.drop1(xc)  # 应用第一个dropout层
                if DECODER_BINARIZE_LAYER_DEPTH==3:
                    xc = self.fc3(xc)  # 通过第三个全连接层
                    xc = self.drop3(xc)  # 应用第三个dropout层
                if DECODER_BINARIZE_LAYER_DEPTH!=1:
                    xc = self.fc2(xc)  # 通过第二个全连接层
                    xc2=xc
                    xc = self.drop2(xc)  # 应用第二个dropout层
                mix=xc
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
                # with open('BI_FP_xc0.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, out.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # with open('BI_FP_mix.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, mix.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
                # # with open('biencoder_out.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, out.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
            #             # f.write("xc_shape") 
            #         # 获取fc1层的权重
            #             # np.savetxt(f, xc_pose.cpu().numpy())  # 将 xc_pose 转换为 NumPy 数组并写入文件
            #             # f.write("\n")  # 写入空行以分隔不同迭代的输出
            #             # f.write("xc_shape") 
            #             # np.savetxt(f, xc_shape.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
            #             # f.write("\n")  # 写入空行以分隔不同迭代的输出
            #             # f.write("xc_cam") 
            #             # np.savetxt(f, xc_cam.cpu().numpy())  # 将 xc_cam 转换为 NumPy 数组并写入文件
            #             # f.write("\n")  # 写入空行以分隔不同迭代的输出
            #         f.write(f"regret {i+1}:\n")  # 写入当前迭代次数
            #         f.write("\n")  # 写入空行以分隔不同迭代的输出
            #         f.write("x") 
            #         f.write("\n")  # 写入空行以分隔不同迭代的输出
            #         np.savetxt(f, x.cpu().numpy())  # 将 pred_pose 转换为 NumPy 数组并写入文件
            #         f.write("\n")  # 写入空行以分隔不同迭代的输出    
            #         f.write("pred_pose")
            #         f.write("\n")  # 写入空行以分隔不同迭代的输出 
            #         np.savetxt(f, pred_pose.cpu().numpy())  # 将 pred_pose 转换为 NumPy 数组并写入文件
            #         f.write("\n")  # 写入空行以分隔不同迭代的输出
            #         f.write("pred_shape") 
            #         f.write("\n")  # 写入空行以分隔不同迭代的输出
            #         np.savetxt(f, pred_shape.cpu().numpy())  # 将 pred_shape 转换为 NumPy 数组并写入文件 
            #         f.write("\n")  # 写入空行以分隔不同迭代的输出
            #         f.write("pred_cam") 
            #         f.write("\n")  # 写入空行以分隔不同迭代的输出
            #         np.savetxt(f, pred_cam.cpu().numpy())  # 将 pred_cam 转换为 NumPy 数组并写入文件 
            #         f.write("\n")  # 写入空行以分隔不同迭代的输出
            #         # f.write("-------------------------------------------------------------------")  # 写入空行以分隔不同迭代的输出
            #         # np.savetxt(f, xc.cpu().numpy())  # 将 xc 转换为 NumPy 数组并写入文件
            #         f.write("---------------------------------------------------------------\n")  # 写入空行以分隔不同迭代的输出
            # with open('pose_fc1.txt', 'a') as f:  # 以追加模式打开文件
            #     f.write("==========================================================\n")  # 写入空行以分隔不同迭代的输出
            # # print(pred_cam)    

        elif KEEP_LAST_LAYER_FULL_PRECISION==True and DECODER_BINARIZE_LAYER!="test" :
#todo 保持最后一层全连接层为全精度------------------------------------------------------------
            for i in range(n_iter-1):
                xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
                # out=xc
                xc = self.fc1(xc)  # 通过第一个全连接层
                xc = self.drop1(xc)  # 应用第一个dropout层
                if DECODER_BINARIZE_LAYER=="cam_3depth":
                    xc = self.fc3(xc)  # 通过第三个全连接层
                    xc = self.drop3(xc)  # 应用第三个dropout层
                xc = self.fc2(xc)  # 通过第二个全连接层
                xc = self.drop2(xc)  # 应用第二个dropout层
                pred_pose = self.decpose(xc) + pred_pose  # 更新预测的姿势参数
                pred_shape = self.decshape(xc) + pred_shape  # 更新预测的形状参数
                pred_cam = self.deccam(xc) + pred_cam  # 更新预测的相机参数
                # with open('FP_out.txt', 'a') as f:  # 以追加模式打开文件
                #     f.write("\n")  # 写入空行以分隔不同迭代的输出
                #     np.savetxt(f, out.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
            xc = torch.cat([x, pred_pose, pred_shape, pred_cam], 1)  # 将输入特征与预测参数拼接
            # out=xc
            xc = self.fc1(xc)  # 通过第一个全连接层
            xc = self.drop1(xc)  # 应用第一个dropout层
            if DECODER_BINARIZE_LAYER_DEPTH==3:
                xc = self.fc3(xc)  # 通过第三个全连接层
                xc = self.drop3(xc)  # 应用第三个dropout层
            if DECODER_BINARIZE_LAYER_DEPTH!=1:
                xc = self.fc2_(xc)  # 通过第二个全连接层
                xc = self.drop2(xc)  # 应用第二个dropout层
            pred_pose = self.decpose_(xc) + pred_pose  # 更新预测的姿势参数
            pred_shape = self.decshape_(xc) + pred_shape  # 更新预测的形状参数
            pred_cam = self.deccam_(xc) + pred_cam  # 更新预测的相机参数
            # with open('FP_out.txt', 'a') as f:  # 以追加模式打开文件
            #     f.write("\n")  # 写入空行以分隔不同迭代的输出
            #     np.savetxt(f, out.cpu().numpy())  # 将 xc_shape 转换为 NumPy 数组并写入文件
#todo-----------------------------------------------------------------------------------------------

        # 将6维的旋转表示转换为3x3的旋转矩阵
        pred_rotmat = rot6d_to_rotmat(pred_pose).view(batch_size, 24, 3, 3)

        # 使用SMPL模型生成预测的顶点、关节等信息
        pred_output = self.smpl(
            betas=pred_shape,  # 形状参数
            body_pose=pred_rotmat[:, 1:],  # 身体姿势参数
            global_orient=pred_rotmat[:, 0].unsqueeze(1),  # 全局方向参数
            pose2rot=False  # 由于输入已经是旋转矩阵，不需要转换
        )

        # 提取预测的顶点、关节、SMPL关节和2D关键点
        pred_vertices = pred_output.vertices
        pred_joints = pred_output.joints
        pred_smpl_joints = pred_output.smpl_joints
        pred_keypoints_2d = projection(pred_joints, pred_cam)  # 通过投影函数将3D关节转换为2D关键点

        # 将旋转矩阵转换为角度轴表示
        pose = rotation_matrix_to_angle_axis(pred_rotmat.reshape(-1, 3, 3)).reshape(-1, 72)

        # 如果提供了J_regressor，则使用它来计算14个关键点
        if J_regressor is not None:
            pred_joints = torch.matmul(J_regressor, pred_vertices)  # 计算关键点
            pred_pelvis = pred_joints[:, [0], :].clone()  # 获取骨盆位置
            pred_joints = pred_joints[:, H36M_TO_J14, :]  # 提取14个关键点
            pred_joints = pred_joints - pred_pelvis  # 将关键点相对于骨盆进行归一化

        # 构建输出字典
        output = {
            'theta': torch.cat([pred_cam, pred_shape, pose], dim=1),  # 预测的相机、形状和姿势参数
            'verts': pred_vertices,  # 预测的顶点
            'kp_2d': pred_keypoints_2d,  # 预测的2D关键点
            'kp_3d': pred_joints,  # 预测的3D关键点
            'smpl_kp_3d': pred_smpl_joints,  # 预测的SMPL关节
            'rotmat': pred_rotmat,  # 预测的旋转矩阵
            'pred_cam': pred_cam,  # 预测的相机参数
            'pred_shape': pred_shape,  # 预测的形状参数
            'pred_pose': pred_pose,  # 预测的姿势参数
        }
        return output

    def forward_init(self, x, init_pose=None, init_shape=None, init_cam=None, n_iter=1, J_regressor=None):
        batch_size = x.shape[0]  # 获取输入特征的批处理大小

        # 如果初始化参数未提供，则使用默认的平均参数
        if init_pose is None:
            init_pose = self.init_pose.expand(batch_size, -1)
        if init_shape is None:
            init_shape = self.init_shape.expand(batch_size, -1)
        if init_cam is None:
            init_cam = self.init_cam.expand(batch_size, -1)

        # 初始化预测的姿势、形状和相机参数
        pred_pose = init_pose
        pred_shape = init_shape
        pred_cam = init_cam

        # 将6维的旋转表示转换为3x3的旋转矩阵
        pred_rotmat = rot6d_to_rotmat(pred_pose.contiguous()).view(batch_size, 24, 3, 3)

        # 使用SMPL模型生成预测的顶点、关节等信息
        pred_output = self.smpl(
            betas=pred_shape,  # 形状参数
            body_pose=pred_rotmat[:, 1:],  # 身体姿势参数
            global_orient=pred_rotmat[:, 0].unsqueeze(1),  # 全局方向参数
            pose2rot=False  # 由于输入已经是旋转矩阵，不需要转换
        )

        # 提取预测的顶点、关节、SMPL关节和2D关键点
        pred_vertices = pred_output.vertices
        pred_joints = pred_output.joints
        pred_smpl_joints = pred_output.smpl_joints
        pred_keypoints_2d = projection(pred_joints, pred_cam)  # 通过投影函数将3D关节转换为2D关键点

        # 将旋转矩阵转换为角度轴表示
        pose = rotation_matrix_to_angle_axis(pred_rotmat.reshape(-1, 3, 3)).reshape(-1, 72)

        # 如果提供了J_regressor，则使用它来计算14个关键点
        if J_regressor is not None:
            pred_joints = torch.matmul(J_regressor, pred_vertices)  # 计算关键点
            pred_pelvis = pred_joints[:, [0], :].clone()  # 获取骨盆位置
            pred_joints = pred_joints[:, H36M_TO_J14, :]  # 提取14个关键点
            pred_joints = pred_joints - pred_pelvis  # 将关键点相对于骨盆进行归一化

        # 构建输出字典
        output = {
            'theta': torch.cat([pred_cam, pred_shape, pose], dim=1),  # 预测的相机、形状和姿势参数
            'verts': pred_vertices,  # 预测的顶点
            'kp_2d': pred_keypoints_2d,  # 预测的2D关键点
            'kp_3d': pred_joints,  # 预测的3D关键点
            'smpl_kp_3d': pred_smpl_joints,  # 预测的SMPL关节
            'rotmat': pred_rotmat,  # 预测的旋转矩阵
            'pred_cam': pred_cam,  # 预测的相机参数
            'pred_shape': pred_shape,  # 预测的形状参数
            'pred_pose': pred_pose,  # 预测的姿势参数
        }
        return output

class PyMAF(nn.Module):
    """ PyMAF 基于的深度回归器，用于人体网格恢复
    PyMAF: 3D人体姿态和形状回归与金字塔网格对齐反馈循环，在ICCV，2021
    """

    def __init__(self, smpl_mean_params=SMPL_MEAN_PARAMS, pretrained=True):
        super().__init__()
        self.global_mode = not cfg.MODEL.PyMAF.MAF_ON  # 全局模式判断，决定是否开启MAF（Mesh Alignment Feedback Loop）
        self.feature_extractor = get_resnet_encoder(cfg, global_mode=self.global_mode)  # 获取ResNet特征提取器
        #todo这里这么设置可以冻结编码器的权重=================
        if FEATURE_ENCODER_GRADIENT==True:
            print("freeze feature extractor")
            for param in self.feature_extractor.parameters():
                param.requires_grad = False
            #todo==========================================
        # deconv layers
        self.inplanes = self.feature_extractor.inplanes  # 初始化输入通道数
        self.deconv_with_bias = cfg.RES_MODEL.DECONV_WITH_BIAS  # 是否使用偏置
        self.deconv_layers = self._make_deconv_layer(
            cfg.RES_MODEL.NUM_DECONV_LAYERS,
            cfg.RES_MODEL.NUM_DECONV_FILTERS,
            cfg.RES_MODEL.NUM_DECONV_KERNELS,
        )  # 创建反卷积层

        self.maf_extractor = nn.ModuleList()  # 创建MAF提取器列表
        for _ in range(cfg.MODEL.PyMAF.N_ITER):  # 根据配置中的迭代次数添加MAF提取器
            self.maf_extractor.append(MAF_Extractor())
        ma_feat_len = self.maf_extractor[-1].Dmap.shape[0] * cfg.MODEL.PyMAF.MLP_DIM[-1]  # 计算MAF提取器的特征长度
        
        grid_size = 21  # 定义网格大小
        xv, yv = torch.meshgrid([torch.linspace(-1, 1, grid_size), torch.linspace(-1, 1, grid_size)])  # 生成x和y方向的网格点
        points_grid = torch.stack([xv.reshape(-1), yv.reshape(-1)]).unsqueeze(0)  # 将网格点堆叠并转换为合适的尺寸
        self.register_buffer('points_grid', points_grid)  # 注册网格点为缓冲区，不参与训练
        grid_feat_len = grid_size * grid_size * cfg.MODEL.PyMAF.MLP_DIM[-1]  # 计算网格特征的长度

        self.regressor = nn.ModuleList()  # 创建回归器列表
        for i in range(cfg.MODEL.PyMAF.N_ITER):  # 根据配置中的迭代次数添加回归器
            if i == 0:
                ref_infeat_dim = grid_feat_len  # 第一次迭代使用网格特征长度作为输入特征维度
            else:
                ref_infeat_dim = ma_feat_len  # 后续迭代使用MAF特征长度作为输入特征维度
            self.regressor.append(Regressor(feat_dim=ref_infeat_dim, smpl_mean_params=smpl_mean_params))

        dp_feat_dim = 256  # 定义深度预测特征维度
        self.with_uv = cfg.LOSS.POINT_REGRESSION_WEIGHTS > 0  # 根据配置判断是否开启UV点回归损失
        if cfg.MODEL.PyMAF.AUX_SUPV_ON:  # 如果开启辅助监督
            self.dp_head = IUV_predict_layer(feat_dim=dp_feat_dim)  # 创建IUV预测层

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:  # 如果步长不为1或输入通道数与输出通道数不匹配
            downsample = nn.Sequential(  # 创建下采样层
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))  # 添加第一层
        self.inplanes = planes * block.expansion  # 更新输入通道数
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))  # 添加剩余层

        return nn.Sequential(*layers)

    def _make_deconv_layer(self, num_layers, num_filters, num_kernels, 
                        upsample_method=UPSAMPLE_METHOD): # <-- 新增参数，用于选择上采样方法
        """
        创建上采样层。
        可以选择 'transpose' (转置卷积) 或 'pixelshuffle' (亚像素卷积)。
        """
        assert num_layers == len(num_filters), \
            'ERROR: num_deconv_layers与len(num_deconv_filters)不同'
        
        # 'num_kernels' 参数仅在转置卷积时需要
        if upsample_method == 'transpose':
            assert num_layers == len(num_kernels), \
                'ERROR: num_deconv_layers与len(num_deconv_kernels)不同'

        def _get_deconv_cfg(deconv_kernel, index):
            # 这个辅助函数只对 'transpose' 方法有效
            if deconv_kernel == 4:
                padding = 1
                output_padding = 0
            elif deconv_kernel == 3:
                padding = 1
                output_padding = 1
            elif deconv_kernel == 2:
                padding = 0
                output_padding = 0
            return deconv_kernel, padding, output_padding

        layers = []
        for i in range(num_layers):
            planes = num_filters[i]

            tiaoshi=self.inplanes
            # --- 根据上采样方法选择不同的分支 ---
            if upsample_method == 'transpose':
                kernel, padding, output_padding = _get_deconv_cfg(num_kernels[i], i)
                
                if BINARY_DECONV:
                    upsample_layer = HardBinaryConvTranspose2d(
                        in_channels=self.inplanes,
                        out_channels=planes,
                        kernel_size=kernel,
                        stride=2,
                        padding=padding,
                        output_padding=output_padding,
                        bias=self.deconv_with_bias)
                else:
                    upsample_layer = nn.ConvTranspose2d(
                        in_channels=self.inplanes,
                        out_channels=planes,
                        kernel_size=kernel,
                        stride=2,
                        padding=padding,
                        output_padding=output_padding,
                        bias=self.deconv_with_bias)
                
                layers.append(upsample_layer)
                layers.append(nn.BatchNorm2d(planes, momentum=BN_MOMENTUM))
                layers.append(nn.ReLU(inplace=True))
            elif upsample_method == 'pixelshuffle':
                # 目标：与 transpose 分支保持一致的维度变化
                # 规则：Conv2d(in=self.inplanes, out=planes*4, k=3,s=1,p=1) → PixelShuffle(2)
                # 结果：通道数=planes，空间尺寸×2（7→14→28→56）
                upscale_factor = 2
                layers.append(CustomPixelSampler(self.inplanes, planes, upscale_factor,upscale_factor))
                # 加入两个空层（占位，不改变张量）
                layers.append(nn.Identity())
                layers.append(nn.Identity())
                
            else:
                raise ValueError(f"不支持的上采样方法: {upsample_method}")
                    # --- 公共层：BatchNorm 和 ReLU ---
            # 注意：BatchNorm 的通道数总是最终的输出通道数 planes

            self.inplanes = planes  # 更新下一层的输入通道数

        return nn.Sequential(*layers)

    def forward(self, x, J_regressor=None):
        """
        定义PyMAF模型的前向传播过程
        """
        # print(x.shape)
        batch_size = x.shape[0]  # 获取输入批次大小

        # spatial features and global features
        s_feat, g_feat = self.feature_extractor(x)  # 提取空间特征和全局特征

        assert cfg.MODEL.PyMAF.N_ITER >= 0 and cfg.MODEL.PyMAF.N_ITER <= 3  # 确保迭代次数在0到3之间
        if cfg.MODEL.PyMAF.N_ITER == 1:
            deconv_blocks = [self.deconv_layers]  # 如果迭代次数为1，整个反卷积层作为一块
        elif cfg.MODEL.PyMAF.N_ITER == 2:
            deconv_blocks = [self.deconv_layers[0:6], self.deconv_layers[6:9]]  # 如果迭代次数为2，分为两块
        elif cfg.MODEL.PyMAF.N_ITER == 3:
            deconv_blocks = [self.deconv_layers[0:3], self.deconv_layers[3:6], self.deconv_layers[6:9]]  # 如果迭代次数为3，分为三块

        out_list = {}

        # 初始参数
        # 通过预先生成初始网格来加速：smpl_output = self.init_smpl
    # def init_mesh(self, batch_size, J_regressor=None, rw_cam={}):
    #     """ initialize the mesh model with default poses and shapes
    #     """
    #     if self.init_mesh_output is None or self.batch_size != batch_size:
    #         self.init_mesh_output = self.regressor[0](torch.zeros(batch_size), J_regressor=J_regressor, rw_cam=rw_cam, init_mode=True)
    #         self.batch_size = batch_size
    #     return self.init_mesh_output
            # smpl_output = self.regressor[rf_i](ref_feature, pred_pose, pred_shape, pred_cam, n_iter=1, J_regressor=J_regressor) 
        # print(g_feat.shape)
        smpl_output = self.regressor[0].forward_init(g_feat, J_regressor=J_regressor)  # 初始参数预测
        # print(smpl_output)
        # print(smpl_output['theta'])
        out_list['smpl_out'] = [smpl_output]  # 存储SMPL输出
        out_list['dp_out'] = []

        # 用于可视化
        vis_feat_list = [s_feat.detach()]  # 存储空间特征副本以用于可视化

        # 参数预测
        for rf_i in range(cfg.MODEL.PyMAF.N_ITER):
            pred_cam = smpl_output['pred_cam']  # 获取预测的相机参数
            pred_shape = smpl_output['pred_shape']  # 获取预测的形状参数
            pred_pose = smpl_output['pred_pose']  # 获取预测的姿态参数

            pred_cam = pred_cam.detach()  # 分离相机参数以避免梯度计算
            pred_shape = pred_shape.detach()  # 分离形状参数以避免梯度计算
            pred_pose = pred_pose.detach()  # 分离姿态参数以避免梯度计算

            s_feat_i = deconv_blocks[rf_i](s_feat)  # 应用反卷积层
            s_feat = s_feat_i  # 更新空间特征
            vis_feat_list.append(s_feat_i.detach())  # 存储空间特征副本以用于可视化
#note这里定义了maf上采样强制对齐
            self.maf_extractor[rf_i].im_feat = s_feat_i  # 设置MAF提取器的图像特征
            self.maf_extractor[rf_i].cam = pred_cam  # 设置MAF提取器的相机参数

            if rf_i == 0:
                sample_points = torch.transpose(self.points_grid.expand(batch_size, -1, -1), 1, 2)  # 展开并转置网格点
                ref_feature = self.maf_extractor[rf_i].sampling(sample_points)  # 使用网格点进行采样
            else:
                pred_smpl_verts = smpl_output['verts'].detach()  # 获取预测的SMPL顶点
                # TODO: 使用更稀疏的SMPL实现（包含431个顶点）以加速
                pred_smpl_verts_ds = torch.matmul(self.maf_extractor[rf_i].Dmap.unsqueeze(0), pred_smpl_verts) # [B, 431, 3] 通过下采样矩阵进行降采样
                ref_feature = self.maf_extractor[rf_i](pred_smpl_verts_ds) # [B, 431 * n_feat] 通过MAF提取器进行特征提取

            smpl_output = self.regressor[rf_i](ref_feature, pred_pose, pred_shape, pred_cam, n_iter=iter_number, J_regressor=J_regressor)  # 使用回归器进行参数预测
            out_list['smpl_out'].append(smpl_output)  # 存储预测结果

        if cfg.MODEL.PyMAF.AUX_SUPV_ON:  # 如果开启辅助监督
            iuv_out_dict = self.dp_head(s_feat)  # 使用IUV预测层进行预测
            out_list['dp_out'].append(iuv_out_dict)  # 存储IUV预测结果

        return out_list, vis_feat_list  # 返回预测结果和可视化特征列表

def pymaf_net(smpl_mean_params, pretrained=True):
    """ 构建一个使用ResNet50骨干网络的PyMAF模型。
    Args:
        pretrained (bool): 如果为True，返回在ImageNet预训练的模型
    """
    model = PyMAF(smpl_mean_params, pretrained)  # 实例化PyMAF模型
            #todo这里加载全精度模型冻结的编码器权重
    if FEATURE_ENCODER_GRADIENT==True:
        if ENCODER_BINARIZE==True:
            encoder_weights_path = '/data/cyj/code/PyMAF/logs/bi_encoder_weights_RBONN.pth'
        elif ENCODER_BINARIZE==False:
            encoder_weights_path = '/data/cyj/code/PyMAF/logs/FP_encoder_weights2.pth'
        model.feature_extractor.load_state_dict(torch.load(encoder_weights_path))
        #todo=============================================================================
    return model  # 返回模型实例

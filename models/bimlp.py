import torch
import torch.nn as nn
import torch.nn.functional as F
from .biconv import QuanConv  # 你的量化1x1模块

# ========== 基础组件：仅支持 2D [B, D] ==========

class LearnableBias(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(dim))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, D]
        return x + self.bias
# ParamPReLU = nn.PReLU  # 你的 PReLU
class PReLU(nn.Module):
    def __init__(self, dim: int, init: float = 0.25):
        super().__init__()
        self.w = nn.Parameter(torch.ones(dim) * init)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # F.prelu 支持 [B, D] + [D]
        return F.prelu(x, self.w)

class RPReLU(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.move1 = LearnableBias(dim)
        self.act   = PReLU(dim)
        self.move2 = LearnableBias(dim)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.move2(self.act(self.move1(x)))

# ========== 量化“线性”层（对外 2D 接口，内部调用 QuanConv） ==========

class QuanLinear1x1(nn.Module):
    """
    用 QuanConv(1x1) 实现的量化线性层。对外纯 2D：[B, D_in] -> [B, D_out]
    """
    def __init__(self, in_features: int, out_features: int,
                 quan_name_w='xnor', quan_name_a='xnor',
                 nbit_w=1, nbit_a=1, bias=False):
        super().__init__()
        self.qconv = QuanConv(in_features, out_features,
                              kernel_size=1, bias=bias,
                              quan_name_w=quan_name_w, quan_name_a=quan_name_a,
                              nbit_w=nbit_w, nbit_a=nbit_a)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 临时变形以复用 1x1： [B,D] -> [B,D,1,1] -> [B,D_out,1,1] -> [B,D_out]
        x4 = x.unsqueeze(2).unsqueeze(3)
        y4 = self.qconv(x4)
        y  = y4.squeeze(3).squeeze(2)
        return y

# ========== HMR 用二值 MLP（纯 2D） ==========

class BiMlp(nn.Module):
    """
    纯 2D 的二值 MLP，适配 HMR 解码器：
      - 结构：Pre-Act (Norm->Act->Linear) × 2
      - 二层间加入组尺度/偏置门控（可学习阈值）
      - 维度不匹配时用线性残差投影（可选量化）
      - 第二层可设成 ternary（nbit=2）做消融
    """
    def __init__(self,
                 in_features: int,
                 hidden_features: int = None,
                 out_features: int = None,
                 drop: float = 0.0,
                 act_layer = RPReLU,         # 你的 RPReLU
                 norm_type: str = 'bn',      # 'ln' | 'bn' | 'none'（推荐 ln）
                 bi_method: str = 'xnor',
                 nbit_w1: int = 1, nbit_a1: int = 1,
                 nbit_w2: int = 1, nbit_a2: int = 1,
                 proj_residual_quant: bool = False):
        super().__init__()
        out_features    = out_features    or in_features
        hidden_features = hidden_features or in_features

        self.in_features  = in_features
        self.hid_features = hidden_features
        self.out_features = out_features

        # 归一化（纯 2D）
        norm_type = (norm_type or 'none').lower()
        if norm_type == 'ln':
            self.norm1 = nn.LayerNorm(in_features)
            self.norm2 = nn.LayerNorm(hidden_features)
        elif norm_type == 'bn':
            self.norm1 = nn.BatchNorm1d(in_features)
            self.norm2 = nn.BatchNorm1d(hidden_features)
        else:
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()

        # Pre-Act 偏置与激活
        self.move_in  = LearnableBias(in_features)
        self.act1     = act_layer(in_features)

        # 第一层量化线性
        self.fc1 = QuanLinear1x1(
            in_features, hidden_features,
            quan_name_w=bi_method, quan_name_a=bi_method,
            nbit_w=nbit_w1, nbit_a=nbit_a1, bias=False
        )

        # 二层间组门控（可学习阈值/尺度）
        groups = max(1, hidden_features // 32)
        assert hidden_features % groups == 0, "hidden_features 应能整除 groups"
        self.groups  = groups
        self.g_alpha = nn.Parameter(torch.ones(groups))
        self.g_beta  = nn.Parameter(torch.zeros(groups))

        # 第二层 Pre-Act & 量化线性
        self.move_mid = LearnableBias(hidden_features)
        self.act2     = act_layer(hidden_features)
        self.fc2 = QuanLinear1x1(
            hidden_features, out_features,
            quan_name_w=bi_method, quan_name_a=bi_method,
            nbit_w=nbit_w2, nbit_a=nbit_a2, bias=False
        )

        # 残差投影（线性），可选换成量化投影
        self.proj1 = None
        if hidden_features != in_features:
            if proj_residual_quant:
                self.proj1 = QuanLinear1x1(in_features, hidden_features,
                                           quan_name_w=bi_method, quan_name_a=bi_method,
                                           nbit_w=1, nbit_a=1, bias=False)
            else:
                self.proj1 = nn.Linear(in_features, hidden_features, bias=False)

        self.proj2 = None
        if out_features != hidden_features:
            if proj_residual_quant:
                self.proj2 = QuanLinear1x1(hidden_features, out_features,
                                           quan_name_w=bi_method, quan_name_a=bi_method,
                                           nbit_w=1, nbit_a=1, bias=False)
            else:
                self.proj2 = nn.Linear(hidden_features, out_features, bias=False)

        self.drop = nn.Dropout(drop)

    def _group_affine(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H]
        B, C = x.shape
        G = self.groups
        x = x.view(B, G, C // G)
        x = x * self.g_alpha.view(1, G, 1) + self.g_beta.view(1, G, 1)
        return x.view(B, C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, D]
        # ---- 第一层（Pre-Act -> 量化线性）----
        y = self.move_in(x)
        y = self.norm1(y)
        y = self.act1(y)
        y = self.fc1(y)

        # 残差 1
        # res1 = x if self.proj1 is None else self.proj1(x)
        # y = y + res1

        # 组门控（稳住进入第二层的分布）
        y = self._group_affine(y)

        # ---- 第二层（Pre-Act -> 量化线性）----
        y2 = self.move_mid(y)
        y2 = self.norm2(y2)
        y2 = self.act2(y2)
        z  = self.fc2(y2)

        # 残差 2
        # res2 = y if self.proj2 is None else self.proj2(y)
        # z = z + res2


        z = self.drop(z)
        return z
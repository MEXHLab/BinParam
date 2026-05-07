import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class Quantizer(nn.Module):
    """
    take a real value x in alpha*[0,1] or alpha*[-1,1]
    output a discrete-valued x in alpha*{0, 1/(2^k-1), ..., (2^k-1)/(2^k-1)} or likeness
    where k is nbit
    """

    def __init__(self):
        super(Quantizer, self).__init__()

    def forward(self, inp, nbit, alpha=None, offset=None):
        scale = (2**nbit - 1) if alpha is None else (2 **
                                                     nbit - 1) / float(alpha)

        return (
            torch.round(inp * scale) / scale
            if offset is None
            else (torch.round(inp * scale) + torch.round(offset)) / scale
        )


# standard sign with STE
class Signer(nn.Module):
    """
    take a real value x
    output sign(x)
    """

    def __init__(self):
        super(Signer, self).__init__()

    def forward(self, inp):
        return torch.sign(inp)


# sign in xnor-net for weights
class XnorM(nn.Module):
    """
    take a real value x
    output sign(x_c) * E(|x_c|)
    """

    def forward(self, inp):
        return torch.sign(inp) * torch.mean(torch.abs(inp), dim=1, keepdim=True)


# sign in dorefa-net for weights
class ScaleSigner(nn.Module):
    """
    take a real value x
    output sign(x) * E(|x|)
    """

    def __init__(self):
        super(ScaleSigner, self).__init__()

    def forward(self, inp):
        return torch.sign(inp) * torch.mean(torch.abs(inp))


def binary_w(w, *args, **kwargs):
    return Signer()(torch.clamp(w, min=-1, max=1))


def dorefa_w(w, nbit_w, *args, **kwargs):
    if nbit_w == 1:
        w = ScaleSigner()(w)
    else:
        w = torch.tanh(w)
        w = w / (2 * torch.max(torch.abs(w))) + 0.5
        w = 2 * Quantizer()(w, nbit_w) - 1
    return w


def wrpn_w(w, nbit_w, *args, **kwargs):
    if nbit_w == 1:
        w = ScaleSigner()(w)
    else:
        w = Quantizer()(
            torch.clamp(w, min=-1, max=1), nbit_w - 1
        )
    return w


def xnor_w(w, nbit_w, *args, **kwargs):
    if nbit_w != 1:
        raise ValueError("nbit_w must be 1 in XNOR-Net.")
    return XnorM()(w)


def bireal_w(w, nbit_w, *args, **kwargs):
    if nbit_w != 1:
        raise ValueError("nbit_w must be 1 in Bi-Real-Net.")
    return Signer()(w) * torch.mean(torch.abs(w.clone().detach()))


def binary_a(inp, *args, **kwargs):
    return Signer()(torch.clamp(inp, min=-1, max=1))


# dorefa quantize for activations
def dorefa_a(inp, nbit_a, *args, **kwargs):
    return Quantizer()(
        torch.clamp(inp, min=-1, max=1),
        nbit_a,
        *args,
        **kwargs
    )


# PACT quantize for activations
def pact_a(inp, nbit_a, alpha, *args, **kwargs):
    x = 0.5 * (torch.abs(inp) - torch.abs(inp - alpha) + alpha)
    return Quantizer()(x, nbit_a, alpha, *args, **kwargs)


# bi-real sign for activations
class BirealActivation(nn.Module):
    """
    take a real value x
    output sign(x)
    """

    def __init__(self):
        super(BirealActivation, self).__init__()

    def forward(self, inp, nbit_a=1):
        return torch.sign(torch.clamp(inp, min=-1, max=1))


def bireal_a(inp, nbit_a, *args, **kwargs):
    return BirealActivation()(inp)


# new sigmoid
class TSigmoid(nn.Module):
    """
    forward: sigmoid(T*x)
    """

    def __init__(self):
        super(TSigmoid, self).__init__()

    def forward(self, inp, T):
        return torch.sigmoid(T * inp)


def t_sigmoid(inp, T, *args, **kwargs):
    return torch.sigmoid(inp * T)


def quan_net_w(inp, alpha, beta, bias, T, training):
    if training:
        return 2 * alpha * t_sigmoid(beta * inp - bias, T) - 1
    return 2 * alpha * (beta * inp - bias > 0).float() - 1


def quan_net_a(inp, alpha, beta, bias, T, training):
    if training:
        return alpha * (t_sigmoid(beta * inp - bias, T))
    return alpha * (beta * inp - bias > 0).float()


def step(x, b):
    """The step function in test stage."""
    y = torch.zeros_like(x)
    mask = x - b > 0.0
    y[mask] = 1.0
    return y


def laplace_boundary(p, m, b):
    return m - b * torch.sign(p - 0.5) * torch.log(1 - 2 * torch.abs(p - 0.5))


class QuanConv(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, quan_name_w='dorefa',
                 quan_name_a='dorefa', nbit_w=1, nbit_a=1,
                 stride=1, padding=0, dilation=1, groups=1, bias=False):
        super(QuanConv, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.nbit_w = nbit_w
        self.nbit_a = nbit_a
        self.quan_name_w = quan_name_w
        self.quan_name_a = quan_name_a

        name_w_dict = {
            "bnn": binary_w,
            "dorefa": dorefa_w,
            "pact": dorefa_w,
            "wrpn": wrpn_w,
            "xnor": xnor_w,
            "bireal": bireal_w,
        }
        name_a_dict = {
            "bnn": binary_a,
            "dorefa": dorefa_a,
            "pact": pact_a,
            "wrpn": dorefa_a,
            "xnor": dorefa_a,
            "bireal": bireal_a,
        }
        self.quan_w = name_w_dict[quan_name_w]
        self.quan_a = name_a_dict[quan_name_a]

        diff_channels = self.out_channels - self.in_channels
        # 使用PyTorch的padding方式
        self.channel_pad = diff_channels

    def forward(self, inp):
        if self.nbit_w == 0 or self.nbit_a == 0:
            if self.stride == 2 or self.stride == (2, 2):
                x = inp[:, :, ::2, ::2]
                # 进行通道填充
                if self.channel_pad > 0:
                    pad_left = self.channel_pad // 2
                    pad_right = self.channel_pad - pad_left
                    x = F.pad(x, (0, 0, 0, 0, pad_left, pad_right), mode='constant', value=0)
                return x
            # 进行通道填充
            if self.channel_pad > 0:
                pad_left = self.channel_pad // 2
                pad_right = self.channel_pad - pad_left
                x = F.pad(inp, (0, 0, 0, 0, pad_left, pad_right), mode='constant', value=0)
                return x
            return inp

        # w quan
        if self.nbit_w < 32:
            w = self.quan_w(self.weight, self.nbit_w)
        else:
            w = self.weight
        # a quan
        if self.nbit_a < 32:
            x = self.quan_a(inp, self.nbit_a)
        else:
            x = F.relu(inp)
        x = F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return x
# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# Written by Bin Xiao (Bin.Xiao@microsoft.com)
# ------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
RBONN = True
import os
import logging
import collections
from collections.abc import Iterable
from itertools import repeat
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.conv import _ConvNd

BN_MOMENTUM = 0.1
BINARY_ACTIVATION = True
BINARY_DECONV = True

logger = logging.getLogger(__name__)


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(
        in_planes, out_planes, kernel_size=3, stride=stride,
        
        padding=1, bias=False
    )

def conv1x1(in_planes, out_planes, stride=1):
    """1x1卷积层"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

def binaryconv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return HardBinaryConv(in_planes, out_planes, kernel_size=3, stride=stride, padding=1)


def binaryconv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return HardBinaryConv(in_planes, out_planes, kernel_size=1, stride=stride, padding=0)


class BinaryActivation(nn.Module):
    def __init__(self):
        super(BinaryActivation, self).__init__()

    
    def forward(self, x):
        
        out_forward = torch.sign(x)
        
        out_e_total = 0
        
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
        
        self.bias = nn.Parameter(torch.zeros(1, out_chn, 1, 1), requires_grad=True)

    
    def forward(self, x):
        
        out = x + self.bias.expand_as(x)
        return out


def _ntuple(n):
    def parse(x):
        if isinstance(x, Iterable):
            return x
        return tuple(repeat(x, n))
    return parse

_pair = _ntuple(2)

class Bilinear_binarization(torch.autograd.Function):

    @staticmethod
    def forward(ctx, weight, scale_factor):
        
        bin = 0.02
        
        weight_bin = torch.sign(weight) * bin

        output = weight_bin * scale_factor

        ctx.save_for_backward(weight, scale_factor)
        
        return output

    @staticmethod
    def backward(ctx, gradOutput):
        weight, scale_factor = ctx.saved_tensors
        
        para_loss = 1e-4

        bin = 0.02

        weight_bin = torch.sign(weight) * bin
        
        gradweight = para_loss * (weight - weight_bin * scale_factor) + (gradOutput * scale_factor)
        
        grad_scale_1 = torch.sum(torch.sum(torch.sum(gradOutput * weight,keepdim=True,dim=3),keepdim=True, dim=2),keepdim=True,dim=1)
        
        grad_scale_2 = torch.sum(torch.sum(torch.sum((weight - weight_bin * scale_factor) * weight_bin ,keepdim=True,dim=3),keepdim=True, dim=2),keepdim=True,dim=1)

        gradscale = grad_scale_1 - para_loss * grad_scale_2

        return gradweight, gradscale

class RBOConv(_ConvNd):
    '''
    Baee layer class for modulated convolution
    '''

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1,
                 bias=True, padding_mode='zeros'):
        
        kernel_size = _pair(kernel_size)
        stride = _pair(stride)
        padding = _pair(padding)
        dilation = _pair(dilation)
        super(RBOConv, self).__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            False, _pair(0), groups, bias,padding_mode='zeros')

        self.generate_scale_factor()
        self.Bilinear_binarization = Bilinear_binarization.apply
        self.out_channels = out_channels
        self.u = nn.Parameter(0.2 * torch.ones(self.out_channels, 1, 1, 1))
        self.thre = 0.6
        
    def generate_scale_factor(self):
        self.scale_factor = nn.Parameter(torch.randn(self.out_channels, 1, 1, 1))

    def recurrent_module(self, alpha, w):
        backtrack_varible = w.grad.clone()
        weight = w - self.u * self.drelu(alpha, w, backtrack_varible)
        return weight

    def drelu(self, alpha, w, backtrack_varible):
        _, idx = torch.sort(alpha, dim=0, descending=False, out=None)
        indicator = (torch.sign(idx.detach() - int(self.out_channels * (1 - self.thre)) + 0.5) - 1).detach()/ (-2)
        return backtrack_varible * indicator

    def forward(self, x):

        scale_factor = torch.abs(self.scale_factor)

        if (self.weight.grad is not None) and (self.training):
            weight = self.recurrent_module(scale_factor, self.weight)
        else:
            weight = self.weight

        new_weight = self.Bilinear_binarization(weight, scale_factor)

        return F.conv2d(x, new_weight, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)
class HardBinaryConv(nn.Module):
    def __init__(self, in_chn, out_chn, kernel_size=3, stride=1, padding=1):
        super(HardBinaryConv, self).__init__()
        self.stride = stride
        self.padding = padding
        
        self.number_of_weights = in_chn * out_chn * kernel_size * kernel_size
        
        self.shape = (out_chn, in_chn, kernel_size, kernel_size)
        
        self.weight = nn.Parameter(torch.rand((self.shape)) * 0.001, requires_grad=True)

    
    def forward(self, x):
        
        real_weights = self.weight
        
        scaling_factor = torch.mean(torch.mean(torch.mean(abs(real_weights),dim=3,keepdim=True),dim=2,keepdim=True),dim=1,keepdim=True)
        scaling_factor = scaling_factor.detach()
        
        binary_weights_no_grad = scaling_factor * torch.sign(real_weights)
        
        cliped_weights = torch.clamp(real_weights, -1.0, 1.0)
        
        binary_weights = binary_weights_no_grad.detach() - cliped_weights.detach() + cliped_weights
        
        y = F.conv2d(x, binary_weights, stride=self.stride, padding=self.padding)

        return y
    
class HardBinaryConvTranspose2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(HardBinaryConvTranspose2d, self).__init__()
        self.stride = stride
        self.padding = padding
        
        self.number_of_weights = in_channels * out_channels * kernel_size * kernel_size
        
        self.shape = (out_channels, in_channels, kernel_size, kernel_size)
        
        self.weight = nn.Parameter(torch.rand(self.shape) * 0.01, requires_grad=True)

    def forward(self, x):
        
        real_weights = self.weight
        
        scaling_factor = torch.mean(torch.mean(torch.mean(torch.abs(real_weights), dim=3, keepdim=True), dim=2, keepdim=True), dim=1, keepdim=True)
        scaling_factor = scaling_factor.detach()
        
        binary_weights_no_grad = scaling_factor * torch.sign(real_weights)
        
        clipped_weights = torch.clamp(real_weights, -1.0, 1.0)
        
        binary_weights = binary_weights_no_grad.detach() - clipped_weights.detach() + clipped_weights
        
        y = F.conv_transpose2d(x, binary_weights, stride=self.stride, padding=self.padding)
        return y

def deconv(in_channels,out_channels,kernel_size,stride,padding,output_padding,bias):
    if BINARY_ACTIVATION==True and BINARY_DECONV==True:
        return HardBinaryConvTranspose2d(in_channels,out_channels,kernel_size,stride,padding,output_padding,bias)
    else:
        return nn.ConvTranspose2d(in_channels,out_channels,kernel_size,stride,padding,output_padding,bias)
    
# def conv(in_channels,out_channels,kernel_size,stride,padding,bias):
#     if BINARY_ACTIVATION==True:
#         return HardBinaryConv(in_channels,out_channels,kernel_size,stride,padding,bias)
#     else:
#         return nn.Conv2d(in_channels,out_channels,kernel_size,stride,padding,bias)
    

class BasicBlock(nn.Module):
    
    expansion = 1

    
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        
        self.binary_activation = BinaryActivation()

        
        self.conv1 = conv3x3(inplanes, planes, stride)
        
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = conv3x3(planes, planes)
        
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        
        self.downsample = downsample
        
        self.stride = stride

    
    def forward(self, x):
        
        residual = x
        
        out = self.move0(x)
        
        out = self.binary_activation(out)
        
        out = self.conv1(x)
        
        out = self.bn1(out)
        
        out = self.relu(out)

        
        out = self.conv2(out)
        
        out = self.bn2(out)

        
        if self.downsample is not None:
            residual = self.downsample(x)

        
        out += residual
        
        out = self.relu(out)

        
        return out



class Bottleneck(nn.Module):
    
    expansion = 4

    
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        norm_layer = nn.BatchNorm2d
        self.binary_activation = BinaryActivation()
        self.move11 = LearnableBias(inplanes)
        self.move12 = LearnableBias(planes)
        self.move13 = LearnableBias(planes)

        self.move21 = LearnableBias(planes)
        self.move22 = LearnableBias(planes)
        self.move23 = LearnableBias(planes)

        self.move31 = LearnableBias(planes)
        self.move32 = LearnableBias(planes * self.expansion)
        self.move33 = LearnableBias(planes * self.expansion)

        self.prelu1 = nn.PReLU(planes)
        self.prelu2 = nn.PReLU(planes)
        self.prelu3 = nn.PReLU(planes * self.expansion)

        # self.bn1 = nn.BatchNorm2d(inplanes, momentum=BN_MOMENTUM)
        
        # self.bn2 = nn.BatchNorm2d(inplanes, momentum=BN_MOMENTUM)
        
        # self.bn3 = nn.BatchNorm2d(planes * self.expansion,
        #                           momentum=BN_MOMENTUM)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion,
                            momentum=BN_MOMENTUM)
        
        if BINARY_ACTIVATION==False:
            self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)

            
            self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                                padding=1, bias=False)
            
            self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1,
                            bias=False)
        else:
            
            if RBONN==True:
                self.conv1 = RBOConv(inplanes, planes, kernel_size=1, stride=1, padding=0)
                self.conv2 = RBOConv(planes, planes, kernel_size=3, stride=stride, padding=1)
                self.conv3 = RBOConv(planes, planes * self.expansion, kernel_size=1, stride=1, padding=0)
            else:
                self.conv1 = HardBinaryConv(inplanes, planes, kernel_size=1, stride=1, padding=0)
                self.conv2 = HardBinaryConv(planes, planes, kernel_size=3, stride=stride, padding=1)
                self.conv3 = HardBinaryConv(planes, planes * self.expansion, kernel_size=1, stride=1, padding=0)

        
        self.downsample = downsample
        
        self.stride = stride
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        
        residual = x
        # print(x.shape)
        out1 = self.move11(x)
        out1 = self.binary_activation(out1)
        out1 = self.conv1(out1)
        # print(out1.shape)
        out1 = self.bn1(out1)
        out1 = self.move12(out1)
        out1 = self.prelu1(out1)
        out1 = self.move13(out1)

        out2 = self.move21(out1)
        out2 = self.binary_activation(out2)
        out2 = self.conv2(out2)
        # print(out2.shape)
        out2 = self.bn2(out2)
        out2 = self.move22(out2)
        out2 = self.prelu2(out2)
        out2 = self.move23(out2)

        out3 = self.move31(out2)
        out3 = self.binary_activation(out3)
        out3 = self.conv3(out3)
        out3 = self.bn3(out3)

        if self.downsample is not None:
            residual = self.downsample(x)
        # print(residual.shape)
        # print(out3.shape)
        out3 += residual
        out3 = self.move32(out3)
        out3 = self.prelu3(out3)
        out3 = self.move33(out3)

        
        return out3
        
        # residual = x
        # print(x.shape)
        
        # out = self.conv1(x)
        # print(out.shape)
        
        # out = self.bn1(out)
        
        # out = self.relu(out)

        
        # out = self.conv2(out)
        # print(out.shape)
        
        # out = self.bn2(out)
        
        # out = self.relu(out)

        
        # out = self.conv3(out)
        # print(out.shape)
        
        # out = self.bn3(out)

        
        # if self.downsample is not None:
        #     residual = self.downsample(x)
        # print(residual.shape)
        # print(out.shape)
        
        # out += residual
        
        # out = self.relu(out)

        
        # return out
class PoseResNet(nn.Module):

    def __init__(self, block, layers, cfg, global_mode, **kwargs):
        self.inplanes = 64  
        extra = cfg.POSE_RES_MODEL.EXTRA  
        self.extra = extra
        self.deconv_with_bias = extra.DECONV_WITH_BIAS  

        super(PoseResNet, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        
        self.bn1 = nn.BatchNorm2d(64, momentum=BN_MOMENTUM)
        
        # self.relu = nn.ReLU(inplace=True)
        
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        # self.layers = nn.ModuleList()
        # #stage1
        # self.layers.append(Bottleneck(64, 256, stride=1, is_downsample=True, is_first_block=True))
        # for i in range(1, stage_repeat[0]):
        #     self.layers.append(Bottleneck(256, 256))

        # #stage2
        # self.layers.append(Bottleneck(256, 512, stride=2, is_downsample=True))
        # for i in range(1, stage_repeat[1]):
        #     self.layers.append(Bottleneck(512, 512))

        # #stage3
        # self.layers.append(Bottleneck(512, 1024, stride=2, is_downsample=True))
        # for i in range(1, stage_repeat[2]):
        #     self.layers.append(Bottleneck(1024, 1024))

        # #stage4
        # self.layers.append(Bottleneck(1024, 2048, stride=2, is_downsample=True))
        # for i in range(1, stage_repeat[3]):
        #     self.layers.append(Bottleneck(2048, 2048))

        self.global_mode = global_mode  
        if self.global_mode:
            
            self.avgpool = nn.AvgPool2d(7, stride=1)
            self.deconv_layers = None  
        else:
            
            self.deconv_layers = self._make_deconv_layer(
                extra.NUM_DECONV_LAYERS,
                extra.NUM_DECONV_FILTERS,
                extra.NUM_DECONV_KERNELS,
            )

        
        self.final_layer = None

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                # nn.AvgPool2d(kernel_size=2, stride=stride),
                # conv1x1(self.inplanes, planes * block.expansion),
                # nn.BatchNorm2d(planes * block.expansion),
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=BN_MOMENTUM),
            )

        layers = []
        
        layers.append(block(self.inplanes, planes, stride, downsample))
        
        self.inplanes = planes * block.expansion
        
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)  

    def _get_deconv_cfg(self, deconv_kernel, index):
        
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

    def _make_deconv_layer(self, num_layers, num_filters, num_kernels):
        
        assert num_layers == len(num_filters),\
            'ERROR: num_deconv_layers is different len(num_deconv_filters)'
        assert num_layers == len(num_kernels),\
            'ERROR: num_deconv_layers is different len(num_deconv_filters)'

        layers = []
        for i in range(num_layers):
            
            kernel, padding, output_padding =\
                self._get_deconv_cfg(num_kernels[i], i)

            planes = num_filters[i]
            
            layers.append(
                
                deconv(
                    in_channels=self.inplanes,
                    out_channels=planes,
                    kernel_size=kernel,
                    stride=2,
                    padding=padding,
                    output_padding=output_padding,
                    bias=self.deconv_with_bias))
            
            layers.append(nn.BatchNorm2d(planes, momentum=BN_MOMENTUM))
            
            layers.append(nn.ReLU(inplace=True))
            
            self.inplanes = planes

        return nn.Sequential(*layers)  

    def forward(self, x):
        
        x = self.conv1(x)
        x = self.bn1(x)
        # x = self.relu(x)
        x = self.maxpool(x)
        # x1 = self.maxpool(x)
        # x2 = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        # for i, block in enumerate(self.layers):
        #     x1, x2 = block(x1, x2)
        # x=x2
        
        if self.global_mode:
            
            g_feat = self.avgpool(x)
            g_feat = g_feat.view(g_feat.size(0), -1)
            s_feat_list = x
        else:
            g_feat = None
            if self.extra.NUM_DECONV_LAYERS == 3:
                
                deconv_blocks = [self.deconv_layers[0:3], self.deconv_layers[3:6], self.deconv_layers[6:9]]

            s_feat_list = []
            s_feat = x
            
            for i in range(self.extra.NUM_DECONV_LAYERS):
                s_feat = deconv_blocks[i](s_feat)
                s_feat_list.append(s_feat)

        return s_feat_list, g_feat  

    def init_weights(self, pretrained=''):
        
        if os.path.isfile(pretrained):
            if self.deconv_layers is not None:
                
                for name, m in self.deconv_layers.named_modules():
                    if isinstance(m, nn.ConvTranspose2d):
                        nn.init.normal_(m.weight, std=0.001)
                        if self.deconv_with_bias:
                            nn.init.constant_(m.bias, 0)
                    elif isinstance(m, nn.BatchNorm2d):
                        nn.init.constant_(m.weight, 1)
                        nn.init.constant_(m.bias, 0)
            if self.final_layer is not None:
                
                for m in self.final_layer.modules():
                    if isinstance(m, nn.Conv2d):
                        nn.init.normal_(m.weight, std=0.001)
                        nn.init.constant_(m.bias, 0)

            
            pretrained_state_dict = torch.load(pretrained)
            self.load_state_dict(pretrained_state_dict, strict=False)
        elif pretrained:
            logger.error('=> please download pre-trained models first!')
            raise ValueError('{} is not exist!'.format(pretrained))
        else:
            
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, std=0.001)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.ConvTranspose2d):
                    nn.init.normal_(m.weight, std=0.001)
                    if self.deconv_with_bias:
                        nn.init.constant_(m.bias, 0)

resnet_spec = {
    18: (BasicBlock, [2, 2, 2, 2]),  
    34: (BasicBlock, [3, 4, 6, 3]),  
    50: (Bottleneck, [3, 4, 6, 3]),  
    101: (Bottleneck, [3, 4, 23, 3]),  
    152: (Bottleneck, [3, 8, 36, 3])  
}

def get_resnet_encoder(cfg, is_train=True, global_mode=False, **kwargs):
    num_layers = cfg.POSE_RES_MODEL.EXTRA.NUM_LAYERS  

    block_class, layers = resnet_spec[num_layers]  

    model = PoseResNet(block_class, layers, cfg, global_mode, **kwargs)  

    if is_train and cfg.POSE_RES_MODEL.INIT_WEIGHTS:
        
        if num_layers == 50:
            if cfg.POSE_RES_MODEL.PRETR_SET in ['imagenet']:
                
                model.init_weights(cfg.POSE_RES_MODEL.PRETRAINED_IM)
            elif cfg.POSE_RES_MODEL.PRETR_SET in ['coco']:
                
                model.init_weights(cfg.POSE_RES_MODEL.PRETRAINED_COCO)
        else:
            raise NotImplementedError  

    return model  

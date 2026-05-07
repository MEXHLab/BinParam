# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# Written by Bin Xiao (Bin.Xiao@microsoft.com)
# ------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import logging

import torch
import torch.nn as nn

# 定义批量归一化层的动量参数
BN_MOMENTUM = 0.1
# 创建一个日志记录器
logger = logging.getLogger(__name__)


# 定义一个3x3卷积层的辅助函数，带有填充
def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(
        in_planes, out_planes, kernel_size=3, stride=stride,
        # 使用padding=1使得输出的空间维度与输入相同（假设stride=1）
        padding=1, bias=False
    )


# 定义ResNet中的基础块（BasicBlock），继承自nn.Module
class BasicBlock(nn.Module):
    # 基础块的扩展因子，对于BasicBlock，扩展因子为1
    expansion = 1

    # 初始化函数，接受输入维度、输出维度、步幅和下采样层作为参数
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        # 第一个卷积层：从inplanes到planes的3x3卷积
        self.conv1 = conv3x3(inplanes, planes, stride)
        # 对planes维度进行批量归一化
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        # ReLU激活函数
        self.relu = nn.ReLU(inplace=True)
        # 第二个卷积层：从planes到planes的3x3卷积
        self.conv2 = conv3x3(planes, planes)
        # 对planes维度进行批量归一化
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        # 可选的下采样层，用于调整残差连接的空间维度
        self.downsample = downsample
        # 记录步幅参数
        self.stride = stride

    # 前向传播函数
    def forward(self, x):
        # 保存输入作为残差连接
        residual = x

        # 通过第一个卷积层
        out = self.conv1(x)
        # 应用批量归一化
        out = self.bn1(out)
        # 应用ReLU激活函数
        out = self.relu(out)

        # 通过第二个卷积层
        out = self.conv2(out)
        # 应用批量归一化
        out = self.bn2(out)

        # 如果有下采样层，调整残差的维度
        if self.downsample is not None:
            residual = self.downsample(x)

        # 将残差与卷积层的输出相加
        out += residual
        # 再次应用ReLU激活函数
        out = self.relu(out)

        # 返回最终的输出
        return out


# 定义ResNet中的瓶颈块（Bottleneck），继承自nn.Module
class Bottleneck(nn.Module):
    # 瓶颈块的扩展因子，对于Bottleneck，扩展因子为4
    expansion = 4

    # 初始化函数，接受输入维度、输出维度、步幅和下采样层作为参数
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        # 第一个1x1卷积层：从inplanes到planes的下采样
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        # 对planes维度进行批量归一化
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        # 第二个3x3卷积层：从planes到planes的卷积，步幅为stride，带有填充
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        # 对planes维度进行批量归一化
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        # 第三个1x1卷积层：从planes到planes*expansion的上采样
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1,
                               bias=False)
        # 对planes*expansion维度进行批量归一化
        self.bn3 = nn.BatchNorm2d(planes * self.expansion,
                                  momentum=BN_MOMENTUM)
        # ReLU激活函数
        self.relu = nn.ReLU(inplace=True)
        # 可选的下采样层，用于调整残差连接的空间维度
        self.downsample = downsample
        # 记录步幅参数
        self.stride = stride

    # 前向传播函数
    def forward(self, x):
        # 保存输入作为残差连接
        residual = x
        # print(x.shape)
        # 通过第一个1x1卷积层
        out = self.conv1(x)
        # 应用批量归一化
        out = self.bn1(out)
        # 应用ReLU激活函数
        out = self.relu(out)

        # 通过第二个3x3卷积层
        out = self.conv2(out)
        # 应用批量归一化
        out = self.bn2(out)
        # 应用ReLU激活函数
        out = self.relu(out)

        # 通过第三个1x1卷积层
        out = self.conv3(out)
        # 应用批量归一化
        out = self.bn3(out)

        # 如果有下采样层，调整残差的维度
        if self.downsample is not None:
            residual = self.downsample(x)
        # print(residual.shape)
        # print(out.shape)
        # 将残差与卷积层的输出相加
        out += residual
        # 应用ReLU激活函数
        out = self.relu(out)

        # 返回最终的输出
        return out


class PoseResNet(nn.Module):

    def __init__(self, block, layers, cfg, global_mode, **kwargs):
        self.inplanes = 64  # 初始化输入通道数
        extra = cfg.POSE_RES_MODEL.EXTRA  # 获取配置中的额外参数
        self.extra = extra
        self.deconv_with_bias = extra.DECONV_WITH_BIAS  # 是否在反卷积层中使用偏置

        super(PoseResNet, self).__init__()
        # 定义初始卷积层
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        # 定义初始批量归一化层
        self.bn1 = nn.BatchNorm2d(64, momentum=BN_MOMENTUM)
        # 定义激活函数层
        self.relu = nn.ReLU(inplace=True)
        # 定义最大池化层
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        # 根据配置构建四个残差层
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.global_mode = global_mode  # 是否使用全局模式
        if self.global_mode:
            # 全局模式下定义全局平均池化层
            self.avgpool = nn.AvgPool2d(7, stride=1)
            self.deconv_layers = None  # 不使用反卷积层
        else:
            # 非全局模式下定义反卷积层
            self.deconv_layers = self._make_deconv_layer(
                extra.NUM_DECONV_LAYERS,
                extra.NUM_DECONV_FILTERS,
                extra.NUM_DECONV_KERNELS,
            )

        # 定义最终卷积层（可能用于输出热图）
        self.final_layer = None

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        # 如果需要下采样，定义下采样层
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=BN_MOMENTUM),
            )

        layers = []
        # 添加第一个残差块
        layers.append(block(self.inplanes, planes, stride, downsample))
        # 更新输入通道数
        self.inplanes = planes * block.expansion
        # 添加剩余的残差块
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)  # 返回构建好的残差层

    def _get_deconv_cfg(self, deconv_kernel, index):
        # 根据反卷积核大小设置填充和输出填充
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
        # 确保反卷积层数、滤波器数量和卷积核大小的配置一致
        assert num_layers == len(num_filters), \
            'ERROR: num_deconv_layers is different len(num_deconv_filters)'
        assert num_layers == len(num_kernels), \
            'ERROR: num_deconv_layers is different len(num_deconv_filters)'

        layers = []
        for i in range(num_layers):
            # 获取反卷积层的配置
            kernel, padding, output_padding = \
                self._get_deconv_cfg(num_kernels[i], i)

            planes = num_filters[i]
            # 添加反卷积层
            layers.append(
                nn.ConvTranspose2d(
                    in_channels=self.inplanes,
                    out_channels=planes,
                    kernel_size=kernel,
                    stride=2,
                    padding=padding,
                    output_padding=output_padding,
                    bias=self.deconv_with_bias))
            # 添加批量归一化层
            layers.append(nn.BatchNorm2d(planes, momentum=BN_MOMENTUM))
            # 添加激活函数层
            layers.append(nn.ReLU(inplace=True))
            # 更新输入通道数
            self.inplanes = planes

        return nn.Sequential(*layers)  # 返回构建好的反卷积层

    def forward(self, x):
        # 通过初始卷积层、批量归一化层、激活函数层和最大池化层
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # 通过四个残差层
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # 根据模式选择输出
        if self.global_mode:
            # 全局模式下进行全局平均池化并展平特征图
            g_feat = self.avgpool(x)
            g_feat = g_feat.view(g_feat.size(0), -1)
            s_feat_list = x
        else:
            g_feat = None
            if self.extra.NUM_DECONV_LAYERS == 3:
                # 如果反卷积层数为3，则将其分为三个组
                deconv_blocks = [self.deconv_layers[0:3], self.deconv_layers[3:6], self.deconv_layers[6:9]]

            s_feat_list = []
            s_feat = x
            # 通过每个反卷积层组
            for i in range(self.extra.NUM_DECONV_LAYERS):
                s_feat = deconv_blocks[i](s_feat)
                s_feat_list.append(s_feat)

        return s_feat_list, g_feat  # 返回空间特征列表和全局特征

    def init_weights(self, pretrained=''):
        # 如果提供了预训练模型
        if os.path.isfile(pretrained):
            if self.deconv_layers is not None:
                # 初始化反卷积层的权重
                for name, m in self.deconv_layers.named_modules():
                    if isinstance(m, nn.ConvTranspose2d):
                        nn.init.normal_(m.weight, std=0.001)
                        if self.deconv_with_bias:
                            nn.init.constant_(m.bias, 0)
                    elif isinstance(m, nn.BatchNorm2d):
                        nn.init.constant_(m.weight, 1)
                        nn.init.constant_(m.bias, 0)
            if self.final_layer is not None:
                # 初始化最终卷积层的权重
                for m in self.final_layer.modules():
                    if isinstance(m, nn.Conv2d):
                        nn.init.normal_(m.weight, std=0.001)
                        nn.init.constant_(m.bias, 0)

            # 加载预训练模型的状态字典
            pretrained_state_dict = torch.load(pretrained)
            self.load_state_dict(pretrained_state_dict, strict=False)
        elif pretrained:
            logger.error('=> please download pre-trained models first!')
            raise ValueError('{} is not exist!'.format(pretrained))
        else:
            # 如果没有预训练模型，则从正态分布中初始化权重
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
    18: (BasicBlock, [2, 2, 2, 2]),  # ResNet18的配置
    34: (BasicBlock, [3, 4, 6, 3]),  # ResNet34的配置
    50: (Bottleneck, [3, 4, 6, 3]),  # ResNet50的配置
    101: (Bottleneck, [3, 4, 23, 3]),  # ResNet101的配置
    152: (Bottleneck, [3, 8, 36, 3])  # ResNet152的配置
}

def get_resnet_encoder(cfg, is_train=True, global_mode=False, **kwargs):
    num_layers = cfg.POSE_RES_MODEL.EXTRA.NUM_LAYERS  # 获取ResNet的层数配置

    block_class, layers = resnet_spec[num_layers]  # 根据层数配置获取对应的残差块类型和层数

    model = PoseResNet(block_class, layers, cfg, global_mode, **kwargs)  # 创建PoseResNet模型实例

    if is_train and cfg.POSE_RES_MODEL.INIT_WEIGHTS:
        # 训练模式下初始化权重
        if num_layers == 50:
            if cfg.POSE_RES_MODEL.PRETR_SET in ['imagenet']:
                # 加载ImageNet预训练模型
                model.init_weights(cfg.POSE_RES_MODEL.PRETRAINED_IM)
            elif cfg.POSE_RES_MODEL.PRETR_SET in ['coco']:
                # 加载COCO预训练模型
                model.init_weights(cfg.POSE_RES_MODEL.PRETRAINED_COCO)
        else:
            raise NotImplementedError  # 其他层数的ResNet尚未实现

    return model  # 返回构建好的模型实例

# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Tuple, Union
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from torch import Tensor
from mmdet.registry import MODELS
from mmdet.utils import ConfigType, MultiConfig, OptConfigType

@MODELS.register_module()# 使用MODELS装饰器注册FPN类
class FPN(BaseModule):
    r"""Feature Pyramid Network.

    This is an implementation of paper `Feature Pyramid Networks for Object
    Detection <https://arxiv.org/abs/1612.03144>`_.

    Args:
        in_channels (list[int]): Number of input channels per scale.
        out_channels (int): Number of output channels (used at each scale).
        num_outs (int): Number of output scales.
        start_level (int): Index of the start input backbone level used to
            build the feature pyramid. Defaults to 0.
        end_level (int): Index of the end input backbone level (exclusive) to
            build the feature pyramid. Defaults to -1, which means the
            last level.
        add_extra_convs (bool | str): If bool, it decides whether to add conv
            layers on top of the original feature maps. Defaults to False.
            If True, it is equivalent to `add_extra_convs='on_input'`.
            If str, it specifies the source feature map of the extra convs.
            Only the following options are allowed

            - 'on_input': Last feat map of neck inputs (i.e. backbone feature).
            - 'on_lateral': Last feature map after lateral convs.
            - 'on_output': The last output feature map after fpn convs.
        relu_before_extra_convs (bool): Whether to apply relu before the extra
            conv. Defaults to False.
        no_norm_on_lateral (bool): Whether to apply norm on lateral.
            Defaults to False.
        conv_cfg (:obj:`ConfigDict` or dict, optional): Config dict for
            convolution layer. Defaults to None.
        norm_cfg (:obj:`ConfigDict` or dict, optional): Config dict for
            normalization layer. Defaults to None.
        act_cfg (:obj:`ConfigDict` or dict, optional): Config dict for
            activation layer in ConvModule. Defaults to None.
        upsample_cfg (:obj:`ConfigDict` or dict, optional): Config dict
            for interpolate layer. Defaults to dict(mode='nearest').
        init_cfg (:obj:`ConfigDict` or dict or list[:obj:`ConfigDict` or \
            dict]): Initialization config dict.

    Example:
        >>> import torch
        >>> in_channels = [2, 3, 5, 7]
        >>> scales = [340, 170, 84, 43]
        >>> inputs = [torch.rand(1, c, s, s)
        ...           for c, s in zip(in_channels, scales)]
        >>> self = FPN(in_channels, 11, len(in_channels)).eval()
        >>> outputs = self.forward(inputs)
        >>> for i in range(len(outputs)):
        ...     print(f'outputs[{i}].shape = {outputs[i].shape}')
        outputs[0].shape = torch.Size([1, 11, 340, 340])
        outputs[1].shape = torch.Size([1, 11, 170, 170])
        outputs[2].shape = torch.Size([1, 11, 84, 84])
        outputs[3].shape = torch.Size([1, 11, 43, 43])
    """
#FPN类的初始化方法
    def __init__(
        self,
        in_channels: List[int],# 输入通道数列表
        out_channels: int, # 输出通道数
        num_outs: int,# 输出尺度数
        start_level: int = 0,# 开始构建FPN的backbone层级
        end_level: int = -1,# 结束构建FPN的backbone层级(exclusive)
        add_extra_convs: Union[bool, str] = False,# 是否添加额外的卷积层
        relu_before_extra_convs: bool = False,# 是否在额外的卷积层前应用ReLu
        no_norm_on_lateral: bool = False,# 是否在侧向连接上应用归一化
        conv_cfg: OptConfigType = None,# 卷积层的配置
        norm_cfg: OptConfigType = None,# 归一化层的配置
        act_cfg: OptConfigType = None,# 激活层的配置
        upsample_cfg: ConfigType = dict(mode='nearest'),# 上采样层的配置
        init_cfg: MultiConfig = dict( #初始化配置
            type='Xavier', layer='Conv2d', distribution='uniform')
    ) -> None:
        super().__init__(init_cfg=init_cfg)# 初始化父类
        assert isinstance(in_channels, list)# 确保in_channels是列表
        self.in_channels = in_channels# 输入通道数列表
        self.out_channels = out_channels# 输出通道数
        self.num_ins = len(in_channels)# 输入尺度数
        self.num_outs = num_outs# 输出尺度数
        self.relu_before_extra_convs = relu_before_extra_convs# 是否在额外的卷积层前应用ReLu
        self.no_norm_on_lateral = no_norm_on_lateral# 是否在侧向连接上应用归一化
        self.fp16_enabled = False# 是否启用半精度训练
        self.upsample_cfg = upsample_cfg.copy()# 上采样的配置
       # 确定backbone的结束层级
        if end_level == -1 or end_level == self.num_ins - 1:
            self.backbone_end_level = self.num_ins
            assert num_outs >= self.num_ins - start_level
        else:
            # if end_level is not the last level, no extra level is allowed
            self.backbone_end_level = end_level + 1
            assert end_level < self.num_ins
            assert num_outs == end_level - start_level + 1
        self.start_level = start_level# 开始层级
        self.end_level = end_level# 结束层级
        self.add_extra_convs = add_extra_convs #是否添加额外的卷积层
        assert isinstance(add_extra_convs, (str, bool))# 确保add_extra_convs是字符串或布尔值
        if isinstance(add_extra_convs, str):# 若是字符串
            # Extra_convs_source choices: 'on_input', 'on_lateral', 'on_output'
            assert add_extra_convs in ('on_input', 'on_lateral', 'on_output')# 确保字符串值有效
        elif add_extra_convs:  # 若为True
            self.add_extra_convs = 'on_input' # 设置为on_input
       # 初始化侧向连接和FPN卷积层
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        for i in range(self.start_level, self.backbone_end_level):
            l_conv = ConvModule(
                in_channels[i],# 输入通道数
                out_channels,# 输出通道数
                1,# 卷积核大小
                conv_cfg=conv_cfg,# 卷积层配置
                norm_cfg=norm_cfg if not self.no_norm_on_lateral else None,# 归一化层配置
                act_cfg=act_cfg,# 激活层配置
                inplace=False)# 不使用inplace操作
            fpn_conv = ConvModule(
                out_channels,# 输入通道数
                out_channels,# 输出通道数
                3,# 卷积核大小
                padding=1,# 填充大小
                conv_cfg=conv_cfg,# 卷积层配置
                norm_cfg=norm_cfg,# 归一化层配置
                act_cfg=act_cfg,# 激活层配置
                inplace=False)# 不使用inplace操作

            self.lateral_convs.append(l_conv)# 添加到侧向连接列表
            self.fpn_convs.append(fpn_conv)# 添加到FPN卷积层列表

        # add extra conv layers (e.g., RetinaNet)添加额外的卷积层
        extra_levels = num_outs - self.backbone_end_level + self.start_level
        if self.add_extra_convs and extra_levels >= 1:
            for i in range(extra_levels):
                if i == 0 and self.add_extra_convs == 'on_input':
                    in_channels = self.in_channels[self.backbone_end_level - 1]# 使用输入特征图
                else:
                    in_channels = out_channels# 使用上一个输出特征图
                extra_fpn_conv = ConvModule(
                    in_channels,# 输入通道数
                    out_channels,# 输出通道数
                    3,# 卷积核
                    stride=2,# 步长
                    padding=1,# 填充
                    conv_cfg=conv_cfg,# 卷积层配置
                    norm_cfg=norm_cfg,# 归一化层配置
                    act_cfg=act_cfg,# 激活层配置
                    inplace=False)# 不使用inplace操作
                self.fpn_convs.append(extra_fpn_conv)# 添加到FPN卷积层列表
# FPN类的前向传播方法
    def forward(self, inputs: Tuple[Tensor]) -> tuple:
        """Forward function.#前向传播函数

        Args:
            inputs (tuple[Tensor]): Features from the upstream network, each
                is a 4D-tensor.#来自上游网络的特征图，每一个特征图是一个4D张量

        Returns:
            tuple: Feature maps, each is a 4D-tensor.# tuple：特征图，每一个特征图是一个4D张量
        """
        assert len(inputs) == len(self.in_channels)# 确保输入特征图的数量与配置一致

        # build laterals（构建侧向连接）
        laterals = [
            lateral_conv(inputs[i + self.start_level])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]

        # build top-down path（构建自顶向下）
        used_backbone_levels = len(laterals)
        for i in range(used_backbone_levels - 1, 0, -1):
            # In some cases, fixing `scale factor` (e.g. 2) is preferred, but
            #  it cannot co-exist with `size` in `F.interpolate`.在某些情况下，固定scale factor(例如2)是首选，但它不能与F.interpolate中的size共存
            if 'scale_factor' in self.upsample_cfg:
                # fix runtime error of "+=" inplace operation in PyTorch 1.10(修复pytorch1.10中+=inplace操作的运行时错误)
                laterals[i - 1] = laterals[i - 1] + F.interpolate(
                    laterals[i], **self.upsample_cfg)
            else:
                prev_shape = laterals[i - 1].shape[2:]# 上一个特征图的形状
                laterals[i - 1] = laterals[i - 1] + F.interpolate(
                    laterals[i], size=prev_shape, **self.upsample_cfg)# 上采样并相加

        # build outputs（构建输出）
        # part 1: from original levels（第一部分：来自原始层级的特征图）
        outs = [
            self.fpn_convs[i](laterals[i]) for i in range(used_backbone_levels)
        ]
        # part 2: add extra levels（第二部分：添加额外的层级）,如果需要的输出层数多于已有的层数，则需要添加额外的层数
        if self.num_outs > len(outs):
            # use max pool to get more levels on top of outputs
            # (e.g., Faster R-CNN, Mask R-CNN)（使用最大池化获取更多的层级，例如faster-rcnn,mask-rcnn）
            if not self.add_extra_convs:
                for i in range(self.num_outs - used_backbone_levels):
                    outs.append(F.max_pool2d(outs[-1], 1, stride=2))# 在最后一个输出上应用最大池化，步长为2，为了减少特征图的尺寸
            # add conv layers on top of original feature maps (RetinaNet)如果有额外的卷积层，在原始特征图上添加卷积层，例如retinanet
            else:
                if self.add_extra_convs == 'on_input':# 根据add_extra_convs的值选择额外卷积层的输入源
                    extra_source = inputs[self.backbone_end_level - 1]# 使用backbone的最后一个特征图作为输入
                elif self.add_extra_convs == 'on_lateral':
                    extra_source = laterals[-1]# 使用最后一个侧向连接的特征图作为输入
                elif self.add_extra_convs == 'on_output':
                    extra_source = outs[-1]# 使用最后一个FPN输出的特征图作为输入
                else:#如果add_extra_convs的值不合法，抛出异常
                    raise NotImplementedError
                outs.append(self.fpn_convs[used_backbone_levels](extra_source))# 将额外的卷积层应用于选定的输入源，并添加到输出列表
                for i in range(used_backbone_levels + 1, self.num_outs):# 对于额外的卷积层前使用ReLU激活函数
                    if self.relu_before_extra_convs:# 如果在额外的卷积层前使用ReLU激活函数
                        outs.append(self.fpn_convs[i](F.relu(outs[-1])))
                    else:
                        outs.append(self.fpn_convs[i](outs[-1]))# 直接应用卷积层
        return tuple(outs)# 将所有输出转换为元组并返回

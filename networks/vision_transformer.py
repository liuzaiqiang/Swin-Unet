# coding=utf-8
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import copy
import logging
import math

from os.path import join as pjoin

import torch
import torch.nn as nn
import numpy as np

from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm
from torch.nn.modules.utils import _pair
from scipy import ndimage
from .swin_transformer_unet_skip_expand_decoder_sys import SwinTransformerSys
from file_load_audit import file_load, load_ok, load_warning

logger = logging.getLogger(__name__)

# 包装类将 YACS 的网络参数传入 SwinTransformerSys，负责将单通道 CT 重复成三通道、调用核心网络，并将分类预训练权重映射到对称解码器。这里不执行损失或概率归一化。
# SwinUnet 是训练与测试入口直接实例化的包装类，真正的 Transformer U 型结构是 SwinTransformerSys。它连接 YAML/YACS 配置、灰度医学输入、预训练权重映射与模型输出。默认 S
# ynapse 传入 num_classes=9，而签名中的21843是原有默认值，不是当前任务实际类别数。构造函数中真实图像尺寸取 config.DATA.IMG_SIZE，而非只看 img_size 形参；因此阅读时必
# 须沿配置传播链检查。
class SwinUnet(nn.Module):
    def __init__(self, config, img_size=224, num_classes=21843, zero_head=False, vis=False):
        # 调用 nn.Module 父类构造器，保证子模块注册、参数遍历、设备迁移和 state_dict 功能正常。
        super(SwinUnet, self).__init__()
        # 保存调用者指定的类别数，训练入口为9。
        self.num_classes = num_classes
        # 保存原有 zero_head 参数；此文件没有据此额外重建输出头的前向逻辑。
        self.zero_head = zero_head
        # 保存 YACS 配置对象，供读取结构与预训练路径。
        self.config = config

        # 根据实际配置建立核心网络。以下每项直接影响参数形状或行为：patch_size 决定 token 网格；in_chans 决定输入卷积通道；embed_dim 决定最浅 token 宽度；depths 和 num_hea
        # ds 决定每一级 block 数及多头拆分；window_size 控制局部注意力范围；mlp_ratio 控制 FFN 扩展；qkv_bias、qk_scale 控制注意力投影；drop_rate、drop_path_
        # rate 控制训练正则化。注意此调用没有显式传入 depths_decoder，核心解码器实际从 depths 反向构建。配置变化可能使旧 checkpoint 严格加载失败，不能在独立测试时随意修改。
        self.swin_unet = SwinTransformerSys(img_size=config.DATA.IMG_SIZE,
                                patch_size=config.MODEL.SWIN.PATCH_SIZE,
                                in_chans=config.MODEL.SWIN.IN_CHANS,
                                num_classes=self.num_classes,
                                embed_dim=config.MODEL.SWIN.EMBED_DIM,
                                depths=config.MODEL.SWIN.DEPTHS,
                                num_heads=config.MODEL.SWIN.NUM_HEADS,
                                window_size=config.MODEL.SWIN.WINDOW_SIZE,
                                mlp_ratio=config.MODEL.SWIN.MLP_RATIO,
                                qkv_bias=config.MODEL.SWIN.QKV_BIAS,
                                qk_scale=config.MODEL.SWIN.QK_SCALE,
                                drop_rate=config.MODEL.DROP_RATE,
                                drop_path_rate=config.MODEL.DROP_PATH_RATE,
                                ape=config.MODEL.SWIN.APE,
                                patch_norm=config.MODEL.SWIN.PATCH_NORM,
                                use_checkpoint=config.TRAIN.USE_CHECKPOINT)

    # 前向入口接收 [B,C,H,W]，通常医学 CT 为单通道。输出是原始分割 logits，训练和推理的后处理由外部负责。
    def forward(self, x):
        # 判断通道轴是否为1，而不是判断 batch 大小或像素尺寸。
        if x.size()[1] == 1:
            # repeat(1,3,1,1) 将同一张灰度切片复制为三个通道；不引入真实 RGB 信息、不改变像素值，也不改变 H/W。这使第一层卷积能够复用 ImageNet 三通道预训练权重。如果输入本来为3通道则不复制。
            x = x.repeat(1,3,1,1)
        # 调用核心网络得到 [B,num_classes,H,W] logits。对 Synapse 默认尺寸为 [B,9,224,224]。
        logits = self.swin_unet(x)
        # 直接返回 logits，CrossEntropyLoss 需要未做 softmax 的分数；独立推理再转换为类别索引。
        return logits

    # 加载的是 ImageNet 分类预训练参数而非完整医学分割模型。encoder 对应层与 decoder 镜像层应核对键名和 shape；不匹配的分类头不能强行加载。测试时完整训练 checkpoint 则必须严格加载。
    # 预训练加载与独立测试加载不是同一件事：ImageNet 权重来自分类网络，用作训练初始值，允许有未匹配的分割头；独立测试应加载本项目完整训练权重并严格核对所有结构参数。
    def load_from(self, config):
        # 从配置读取预训练权重路径，训练启动脚本通过 --opts MODEL.PRETRAIN_CKPT 注入。
        pretrained_path = config.MODEL.PRETRAIN_CKPT
        # 只有预训练路径不为 None 才进入加载分支。
        if pretrained_path is not None:
            print("pretrained_path:{}".format(pretrained_path))
            # 按 CUDA 可用性选择 torch.load 反序列化设备。这是原代码逻辑，可能提高加载瞬时显存，注释任务不修改行为。
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            # 文件加载审计上下文记录反序列化成功或失败，与实际参数匹配成功区分开。
            with file_load("pretrained_deserialize", pretrained_path):
                # 反序列化 .pth 得到字典；文件可读并不代表所有参数能够装入当前模型。
                pretrained_dict = torch.load(pretrained_path, map_location=device)
            # Separate successful deserialization from actually applying matched tensors.
            # 单独记录应用预训练参数的过程，不把读取文件成功误当成完整加载。
            with file_load("pretrained_apply", pretrained_path, report_success=False):
                # 调用实际键名映射与形状核对函数。
                self._apply_pretrained(pretrained_dict, pretrained_path)
        else:
            print("none pretrain")

    # 兼容两种预训练文件格式。包含 model 键的标准 Swin checkpoint 将 encoder 参数镜像到 decoder；旧格式通过截去键名前17字符尝试匹配。两条路径都使用 strict=False，因此必须
    # 结合 missing_keys、unexpected_keys 和实际匹配数量判断效果。
    def _apply_pretrained(self, pretrained_dict, pretrained_path):
        # 若不存在 model 键，则假定是旧式平铺参数字典；这是格式分支，不是网络结构开关。
        if "model"  not in pretrained_dict:
            print("---start load pretrained modle by splitting---")
            # 将每个参数名去掉前17个字符以适配旧格式。这是固定长度截取，不会自动识别任意前缀。
            pretrained_dict = {k[17:]:v for k,v in pretrained_dict.items()}
            # 先复制键列表再遍历，允许循环中从原字典删除条目。
            for k in list(pretrained_dict.keys()):
                # 旧分类输出相关键不适合当前医学分割头，按源码规则排除。
                if "output" in k:
                    print("delete key:{}".format(k))
                    # 删除不应加载的输出头参数；仅操作预训练字典，不删除模型层。
                    del pretrained_dict[k]
            # strict=False 允许存在缺失或额外键，但同名参数形状不一致仍可能报错。
            msg = self.swin_unet.load_state_dict(pretrained_dict,strict=False)
            # 遍历模型 named_parameters，统计确实有同名参数且未被列为 missing 的键。
            matched = {k for k, _ in self.swin_unet.named_parameters()
                       if k in pretrained_dict and k not in msg.missing_keys}
            # 累加已匹配参数的元素数量，而非只计参数张量个数。
            loaded = sum(v.numel() for k, v in self.swin_unet.named_parameters() if k in matched)
            # 计算模型所有可注册参数元素总数，用于预训练覆盖率判断。
            total = sum(v.numel() for v in self.swin_unet.parameters())
            # 构造审计记录，包含加载量和缺失、额外键数量。
            detail = "legacy_format=true matched_parameter_elements={}/{} missing_keys={} unexpected_keys={}".format(
                loaded, total, len(msg.missing_keys), len(msg.unexpected_keys))
            # 至少有匹配参数才记录成功；不代表整个模型均来自预训练。
            if loaded:
                load_ok("pretrained_apply", pretrained_path, detail)
            else:
                load_warning("pretrained_apply", pretrained_path, "no_matching_parameters " + detail)
            return
        # 标准 Swin 分类 checkpoint 的 model 字段保存权重字典。
        pretrained_dict = pretrained_dict['model']
        print("---start load pretrained modle of swin encoder---")

        # 获取当前网络参数及 buffer 的 state_dict，用于后续名称、形状核对。
        model_dict = self.swin_unet.state_dict()
        # 深拷贝预训练字典，保留原 encoder 参数并允许添加 decoder 镜像键。
        full_dict = copy.deepcopy(pretrained_dict)
        # 遍历分类预训练的原始键值对，寻找 encoder stage 参数。
        for k, v in pretrained_dict.items():
            # 匹配 layers. 前缀相关的参数，其他参数仍保留原名。
            if "layers." in k:
                # 根据四级结构把编码器层索引反转：0→3、1→2、2→1、3→0。不同尺度的参数只能映射到对应通道和分辨率的解码层。
                current_layer_num = 3-int(k[7:8])
                # 构造 layers_up. 开头的镜像参数名，保留原键后缀，例如同一 block 的注意力或 MLP 权重名称。
                current_k = "layers_up." + str(current_layer_num) + k[8:]
                # 将镜像键加入待加载字典，encoder 原键仍存在。
                full_dict.update({current_k:v})
        # 遍历键副本，便于安全移除不匹配项。
        for k in list(full_dict.keys()):
            # 仅对当前模型也存在的键进行形状检查。
            if k in model_dict:
                # 同名但维度不同的预训练张量不能安全复制到目标参数；典型如结构不完全对称或分类头不一致。
                if full_dict[k].shape != model_dict[k].shape:
                    print("delete:{};shape pretrain:{};shape model:{}".format(k,full_dict[k].shape,model_dict[k].shape))
                    # 从待加载字典移除形状不匹配参数，使模型对应参数保留初始化值。
                    del full_dict[k]

        # 将可匹配参数加载到实际网络。未匹配的 segmentation 输出层和其他层仍由当前模型初始化。
        msg = self.swin_unet.load_state_dict(full_dict, strict=False)
        # 打印缺失和额外键，判断预训练加载的真实情况；分类预训练中出现部分缺失并不一定错误。
        print('Missing keys:', msg.missing_keys, 'Unexpected keys:', msg.unexpected_keys)
        # 统计当前模型中真实匹配的可学习参数名称，不将仅同名 buffer 算入覆盖率。
        matched = {k for k, p in self.swin_unet.named_parameters() if k in full_dict and k not in msg.missing_keys}
        # 统计总参数元素数。
        total = sum(p.numel() for p in self.swin_unet.parameters())
        # 统计已加载元素数，计算 loaded/total 才得到元素级覆盖率。
        loaded = sum(p.numel() for k, p in self.swin_unet.named_parameters() if k in matched)
        print('Loaded parameter elements: {}/{}'.format(loaded, total))
        # 检查 encoder 的 layers. 与 decoder 的 layers_up. 至少各有参数匹配，防止只加载编码器却误认为完整复现了论文初始化策略。
        if not any(k.startswith('layers.') for k in matched) or not any(k.startswith('layers_up.') for k in matched):
            # 若镜像映射缺失，立即终止训练，而非静默使用错误初始化继续运行。
            raise RuntimeError('Pretrained encoder/decoder mapping incomplete')
        # 记录参数覆盖率和缺失、额外键；日志里的 encoder_decoder_mapping_verified=true 可用来判断这一检查是否通过。
        load_ok("pretrained_apply", pretrained_path,
                "encoder_decoder_mapping_verified=true matched_parameter_elements={}/{} coverage={:.2%} missing_keys={} unexpected_keys={}".format(
                    loaded, total, loaded / total, len(msg.missing_keys), len(msg.unexpected_keys)))
 
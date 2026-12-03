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

# 学习注释：包装类将 YACS 的网络参数传入 SwinTransformerSys，负责将单通道 CT 重复成三通道、调用核心网络，并将分类预训练权重映射到对称解码器。这里不执行损失或概率归一化。
class SwinUnet(nn.Module):
    def __init__(self, config, img_size=224, num_classes=21843, zero_head=False, vis=False):
        super(SwinUnet, self).__init__()
        self.num_classes = num_classes
        self.zero_head = zero_head
        self.config = config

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

    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1,3,1,1)
        logits = self.swin_unet(x)
        return logits

    # 学习注释：加载的是 ImageNet 分类预训练参数而非完整医学分割模型。encoder 对应层与 decoder 镜像层应核对键名和 shape；不匹配的分类头不能强行加载。测试时完整训练 checkpoint 则必须严格加载。
    def load_from(self, config):
        pretrained_path = config.MODEL.PRETRAIN_CKPT
        if pretrained_path is not None:
            print("pretrained_path:{}".format(pretrained_path))
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            with file_load("pretrained_deserialize", pretrained_path):
                pretrained_dict = torch.load(pretrained_path, map_location=device)
            # Separate successful deserialization from actually applying matched tensors.
            with file_load("pretrained_apply", pretrained_path, report_success=False):
                self._apply_pretrained(pretrained_dict, pretrained_path)
        else:
            print("none pretrain")

    def _apply_pretrained(self, pretrained_dict, pretrained_path):
        if "model"  not in pretrained_dict:
            print("---start load pretrained modle by splitting---")
            pretrained_dict = {k[17:]:v for k,v in pretrained_dict.items()}
            for k in list(pretrained_dict.keys()):
                if "output" in k:
                    print("delete key:{}".format(k))
                    del pretrained_dict[k]
            msg = self.swin_unet.load_state_dict(pretrained_dict,strict=False)
            matched = {k for k, _ in self.swin_unet.named_parameters()
                       if k in pretrained_dict and k not in msg.missing_keys}
            loaded = sum(v.numel() for k, v in self.swin_unet.named_parameters() if k in matched)
            total = sum(v.numel() for v in self.swin_unet.parameters())
            detail = "legacy_format=true matched_parameter_elements={}/{} missing_keys={} unexpected_keys={}".format(
                loaded, total, len(msg.missing_keys), len(msg.unexpected_keys))
            if loaded:
                load_ok("pretrained_apply", pretrained_path, detail)
            else:
                load_warning("pretrained_apply", pretrained_path, "no_matching_parameters " + detail)
            return
        pretrained_dict = pretrained_dict['model']
        print("---start load pretrained modle of swin encoder---")

        model_dict = self.swin_unet.state_dict()
        full_dict = copy.deepcopy(pretrained_dict)
        for k, v in pretrained_dict.items():
            if "layers." in k:
                current_layer_num = 3-int(k[7:8])
                current_k = "layers_up." + str(current_layer_num) + k[8:]
                full_dict.update({current_k:v})
        for k in list(full_dict.keys()):
            if k in model_dict:
                if full_dict[k].shape != model_dict[k].shape:
                    print("delete:{};shape pretrain:{};shape model:{}".format(k,full_dict[k].shape,model_dict[k].shape))
                    del full_dict[k]

        msg = self.swin_unet.load_state_dict(full_dict, strict=False)
        print('Missing keys:', msg.missing_keys, 'Unexpected keys:', msg.unexpected_keys)
        matched = {k for k, p in self.swin_unet.named_parameters() if k in full_dict and k not in msg.missing_keys}
        total = sum(p.numel() for p in self.swin_unet.parameters())
        loaded = sum(p.numel() for k, p in self.swin_unet.named_parameters() if k in matched)
        print('Loaded parameter elements: {}/{}'.format(loaded, total))
        if not any(k.startswith('layers.') for k in matched) or not any(k.startswith('layers_up.') for k in matched):
            raise RuntimeError('Pretrained encoder/decoder mapping incomplete')
        load_ok("pretrained_apply", pretrained_path,
                "encoder_decoder_mapping_verified=true matched_parameter_elements={}/{} coverage={:.2%} missing_keys={} unexpected_keys={}".format(
                    loaded, total, loaded / total, len(msg.missing_keys), len(msg.unexpected_keys)))
 
import os
import random

import h5py
import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage import zoom
from torch.utils.data import Dataset
from file_load_audit import file_load, load_ok


# 随机直角旋转和翻转是成对的数据增强。图像和标签必须使用完全相同的几何变换，否则监督目标会错位。此方法不改变类别 ID。
def random_rot_flip(image, label):
    # 从0、1、2、3中随机选旋转次数，每次90度。
    k = np.random.randint(0, 4)
    # 对图像执行 k 次90度旋转，无插值误差。
    image = np.rot90(image, k)
    # 同样旋转标签，确保像素级位置一致。
    label = np.rot90(label, k)
    # 随机选择高度或宽度轴进行翻转。
    axis = np.random.randint(0, 2)
    # 翻转图像并 copy，避免 NumPy 负 stride 导致 torch.from_numpy 不支持。
    image = np.flip(image, axis=axis).copy()
    # 对标签执行同方向翻转并拷贝。
    label = np.flip(label, axis=axis).copy()
    return image, label


# 随机小角度旋转，扩展模型对不同方向的适应能力，不改变网络结构。
def random_rotate(image, label):
    # 随机整数角度范围[-20,19]度，np.randint 上界不包含20。
    angle = np.random.randint(-20, 20)
    # 原作者图像旋转使用 order=0，reshape=False 保留原高宽；注释不改变插值设定。
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    # 标签同角度最近邻旋转，保证类别整数不被插值混合。
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


# 数据增强同时作用于图像与标签；图像插值可用三次插值，离散类别标签必须使用最近邻，防止出现原数据不存在的类别。
# RandomGenerator 是 DataLoader 的训练预处理对象，负责同步几何增强、尺寸调整和 Tensor 转换。调用者给定输出大小，当前224×224。随机分支采用两次独立 random.random()：
# 第一分支约50%，未进入第一分支后再以约50%概率旋转，因此实际约25%小角度旋转、25%保持几何方向。
class RandomGenerator(object):
    def __init__(self, output_size, augment=True):
        self.output_size = output_size
        self.augment = augment

    # __call__ 使该对象像普通函数一样接受字典样本。
    def __call__(self, sample):
        # 取得图像与标签，后续始终成对处理。
        image, label = sample['image'], sample['label']

        # 启用增强时约一半样本执行90度旋转及翻转。
        if self.augment and random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        # 未进入前一分支时重新抽样，决定是否执行小角度旋转。
        elif self.augment and random.random() > 0.5:
            image, label = random_rotate(image, label)
        # 读取当前二维图像尺寸。
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            # 连续灰度图使用三阶样条缩放，输出与模型输入一致。
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # why not 3?
            # 离散标签使用最近邻缩放，避免产生不存在的类别。
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        # 转换为float32 Tensor并增加单通道轴，形状 [1,H,W]，DataLoader 再增加 batch 轴。
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        # 将标签转成 Tensor，下一行转换 long 供 CE 使用。
        label = torch.from_numpy(label.astype(np.float32))
        # 返回图像浮点张量和整数类别标签字典，未在这里 one-hot。
        sample = {'image': image, 'label': label.long()}
        return sample


# 依据文本列表读取指定的NPZ或H5文件；不随机重新划分病例，不修改公共数据。读取后检查有限值、尺寸和标签编号，使用上下文管理器关闭文件。
# Synapse_dataset 是 PyTorch Dataset，负责把固定划分中的文件映射为样本。训练使用二维 NPZ，测试使用完整3D H5；同一个 Dataset 类通过 split 和文件后缀选择路径。它不会重
# 新随机划分病人，避免训练/测试病例混用。
class Synapse_dataset(Dataset):
    def __init__(self, base_dir, list_dir, split, transform=None):
        self.transform = transform  # using transform in torch!
        self.split = split
        # 根据 split 名称构造 train.txt 或 test_vol.txt 清单路径。
        manifest = os.path.join(list_dir, self.split + '.txt')
        with file_load("split_manifest", manifest, report_success=False):
            with open(manifest) as handle:
                # 逐行读入非空样本名，不在这里重新排序或随机抽取。
                self.sample_list = [line.strip() for line in handle if line.strip()]
            # 空列表立即报错，避免训练时零 batch。
            if not self.sample_list:
                raise ValueError('Empty data split: ' + self.split)
        load_ok("split_manifest", manifest, "entries={}".format(len(self.sample_list)))
        self.data_dir = base_dir

    # 返回样本清单长度，DataLoader 根据此值确定迭代批次数。
    def __len__(self):
        return len(self.sample_list)

    # 按索引读取一个样本，DataLoader 在训练时可以随机选择索引。
    def __getitem__(self, idx):
        # 训练/验证或明确 NPZ 后缀走二维切片路径；正式病例测试使用 test_vol。
        if self.split in ["train", "val"] or self.sample_list[idx].strip('\n').split(",")[0].endswith(".npz"):
            slice_name = self.sample_list[idx].strip('\n').split(",")[0]
            if slice_name.endswith(".npz"):
                data_path = os.path.join(self.data_dir, slice_name)
            else:
                # 清单中没有后缀时为训练切片补上 .npz。
                data_path = os.path.join(self.data_dir, slice_name + '.npz')
        else:
            vol_name = self.sample_list[idx].strip('\n')
            # 测试病例名对应 caseXXXX.npy.h5，读取完整体积。
            data_path = self.data_dir + "/{}.npy.h5".format(vol_name)

        # Worker records failures; the parent records first successful delivery once per file.
        # 文件加载审计上下文记录来源与异常，便于定位损坏或缺失数据。
        with file_load("synapse_" + self.split, data_path, report_success=False):
            if self.split in ["train", "val"] or self.sample_list[idx].strip('\n').split(",")[0].endswith(".npz"):
                # 以 allow_pickle=False 读取 NPZ，只获取 image 和 label 数组。
                with np.load(data_path, allow_pickle=False) as data:
                    image, label = data['image'], data['label']
            else:
                # 以只读方式打开 H5，with 结束后自动关闭文件。
                with h5py.File(data_path, 'r') as data:
                    # [:] 将整个病例影像及标签读入 NumPy 内存；这是测试时 CPU RAM 消耗的一部分。
                    image, label = data['image'][:], data['label'][:]
            # 检查图像与标签尺寸相同、图像无NaN/Inf且标签属于0..8，避免错误标签进入训练或指标。
            if image.shape != label.shape or not np.isfinite(image).all() or not np.isin(label, np.arange(9)).all():
                raise ValueError('Invalid Synapse image/label: ' + self.sample_list[idx])
        # 构造样本字典，保留原始图像、标签。
        sample = {'image': image, 'label': label}
        # 只有传入 transform 才执行增强；测试完整病例不使用随机训练增强。
        if self.transform:
            sample = self.transform(sample)
        # 记录实际源文件绝对路径，便于日志追踪。
        sample['source_path'] = os.path.abspath(data_path)
        # 保留清单病例名，用于输出文件和病例级指标索引。
        sample['case_name'] = self.sample_list[idx].strip('\n')
        return sample

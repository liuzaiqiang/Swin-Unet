import os
import random

import h5py
import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage import zoom
from torch.utils.data import Dataset
from file_load_audit import file_load, load_ok


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


# 学习注释：数据增强同时作用于图像与标签；图像插值可用三次插值，离散类别标签必须使用最近邻，防止出现原数据不存在的类别。
class RandomGenerator(object):
    def __init__(self, output_size, augment=True):
        self.output_size = output_size
        self.augment = augment

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if self.augment and random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif self.augment and random.random() > 0.5:
            image, label = random_rotate(image, label)
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # why not 3?
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.float32))
        sample = {'image': image, 'label': label.long()}
        return sample


# 学习注释：依据文本列表读取指定的NPZ或H5文件；不随机重新划分病例，不修改公共数据。读取后检查有限值、尺寸和标签编号，使用上下文管理器关闭文件。
class Synapse_dataset(Dataset):
    def __init__(self, base_dir, list_dir, split, transform=None):
        self.transform = transform  # using transform in torch!
        self.split = split
        manifest = os.path.join(list_dir, self.split + '.txt')
        with file_load("split_manifest", manifest, report_success=False):
            with open(manifest) as handle:
                self.sample_list = [line.strip() for line in handle if line.strip()]
            if not self.sample_list:
                raise ValueError('Empty data split: ' + self.split)
        load_ok("split_manifest", manifest, "entries={}".format(len(self.sample_list)))
        self.data_dir = base_dir

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        if self.split in ["train", "val"] or self.sample_list[idx].strip('\n').split(",")[0].endswith(".npz"):
            slice_name = self.sample_list[idx].strip('\n').split(",")[0]
            if slice_name.endswith(".npz"):
                data_path = os.path.join(self.data_dir, slice_name)
            else:
                data_path = os.path.join(self.data_dir, slice_name + '.npz')
        else:
            vol_name = self.sample_list[idx].strip('\n')
            data_path = self.data_dir + "/{}.npy.h5".format(vol_name)

        # Worker records failures; the parent records first successful delivery once per file.
        with file_load("synapse_" + self.split, data_path, report_success=False):
            if self.split in ["train", "val"] or self.sample_list[idx].strip('\n').split(",")[0].endswith(".npz"):
                with np.load(data_path, allow_pickle=False) as data:
                    image, label = data['image'], data['label']
            else:
                with h5py.File(data_path, 'r') as data:
                    image, label = data['image'][:], data['label'][:]
            if image.shape != label.shape or not np.isfinite(image).all() or not np.isin(label, np.arange(9)).all():
                raise ValueError('Invalid Synapse image/label: ' + self.sample_list[idx])
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        sample['source_path'] = os.path.abspath(data_path)
        sample['case_name'] = self.sample_list[idx].strip('\n')
        return sample

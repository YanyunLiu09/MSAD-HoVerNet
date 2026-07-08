import csv
import glob
import os
import re

import cv2
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import torch.utils.data

import imgaug as ia
from imgaug import augmenters as iaa
from misc.utils import cropping_center

from .augs import (
    add_to_brightness,
    add_to_contrast,
    add_to_hue,
    add_to_saturation,
    gaussian_blur,
    median_blur,
)


####
class FileLoader(torch.utils.data.Dataset):
    """Data Loader. Loads images from a file list and 
    performs augmentation with the albumentation library.
    After augmentation, horizontal and vertical maps are 
    generated.

    Args:
        file_list: list of filenames to load
        input_shape: shape of the input [h,w] - defined in config.py
        mask_shape: shape of the output [h,w] - defined in config.py
        mode: 'train' or 'valid'
        
    """

    # TODO: doc string

    def __init__(
        self,
        file_list,
        with_type=False,
        input_shape=None,
        mask_shape=None,
        mode="train",
        setup_augmentor=True,
        target_gen=None,
    ):
        assert input_shape is not None and mask_shape is not None
        self.mode = mode
        self.info_list = file_list
        self.with_type = with_type
        self.mask_shape = mask_shape
        self.input_shape = input_shape
        self.id = 0
        self.target_gen_func = target_gen[0]
        self.target_gen_kwargs = target_gen[1]
        if setup_augmentor:
            self.setup_augmentor(0, 0)
        return

    def setup_augmentor(self, worker_id, seed):
        self.augmentor = self.__get_augmentation(self.mode, seed)
        self.shape_augs = iaa.Sequential(self.augmentor[0])
        self.input_augs = iaa.Sequential(self.augmentor[1])
        self.id = self.id + worker_id
        return

    def __len__(self):
        return len(self.info_list)

    def __getitem__(self, idx):
        path = self.info_list[idx]
        data = np.load(path)

        # split stacked channel into image and label
        img = (data[..., :3]).astype("uint8")  # RGB images
        ann = (data[..., 3:]).astype("int32")  # instance ID map and type map

        if self.shape_augs is not None:
            shape_augs = self.shape_augs.to_deterministic()
            img = shape_augs.augment_image(img)
            ann = shape_augs.augment_image(ann)

        if self.input_augs is not None:
            input_augs = self.input_augs.to_deterministic()
            img = input_augs.augment_image(img)

        img = cropping_center(img, self.input_shape)
        feed_dict = {"img": img}

        inst_map = ann[..., 0]  # HW1 -> HW
        if self.with_type:
            type_map = (ann[..., 1]).copy()
            type_map = cropping_center(type_map, self.mask_shape)
            #type_map[type_map == 5] = 1  # merge neoplastic and non-neoplastic
            feed_dict["tp_map"] = type_map

        # TODO: document hard coded assumption about #input
        target_dict = self.target_gen_func(
            inst_map, self.mask_shape, **self.target_gen_kwargs
        )
        feed_dict.update(target_dict)

        return feed_dict

    def __get_augmentation(self, mode, rng, eos_ratio=0.0):
        if mode == "train":
            # 动态控制嗜酸扰动强度
            red_strength = np.clip(eos_ratio * 1.5, 0.3, 1.2)
            color_strength = np.clip(0.5 + eos_ratio, 0.5, 1.5)

            shape_augs = [
                iaa.Affine(
                    scale={"x": (0.5, 2.0), "y": (0.5, 2.0)},
                    translate_percent={"x": (-0.02, 0.02), "y": (-0.02, 0.02)},
                    shear=(-5, 5),
                    rotate=(-180, 180),
                    order=0, backend="cv2", seed=rng,
                ),
                iaa.ElasticTransformation(alpha=(0, 30.0), sigma=5.0, order=0, seed=rng),
                iaa.Sometimes(0.4, iaa.PiecewiseAffine(scale=(0.001, 0.02), order=0, seed=rng)),
                iaa.Fliplr(0.5, seed=rng),
                iaa.Flipud(0.5, seed=rng),
                iaa.CropToFixedSize(self.input_shape[0], self.input_shape[1], position="center"),
            ]

            input_augs = [
                # 模糊与噪声
                iaa.OneOf([
                    iaa.GaussianBlur(sigma=(0.0, 1.0)),
                    iaa.MedianBlur(k=(1, 3)),
                    iaa.AdditiveGaussianNoise(scale=(0, 0.05 * 255))
                ]),

                # 模拟染色差异
                iaa.OneOf([
                    iaa.Multiply((0.8, 1.2), per_channel=0.5),
                    iaa.AddToHueAndSaturation((-12, 12)),
                    iaa.LinearContrast((0.75, 1.25)),
                    iaa.GammaContrast((0.8, 1.2)),
                ], seed=rng),

                # 随机颜色扰动
                iaa.Sequential([
                    iaa.AddToHue((-8, 8)),
                    iaa.AddToSaturation((-20, 20)),
                    iaa.AddToBrightness((-26, 26)),
                    iaa.LinearContrast((0.75, 1.25)),
                ], random_order=True),
            ]

        elif mode == "valid":
            shape_augs = [
                iaa.CropToFixedSize(self.input_shape[0], self.input_shape[1], position="center")
            ]
            input_augs = []

        return shape_augs, input_augs

    # def __get_augmentation(self, mode, rng):
    #     if mode == "train":
    #         # ===============================
    #         # 🔹 形状增强（几何变换类）
    #         # ===============================
    #         shape_augs = [
    #             # --- 随机缩放 + 平移 + 旋转 ---
    #             iaa.Affine(
    #                 scale={"x": (0.75, 1.5), "y": (0.75, 1.5)},
    #                 translate_percent={"x": (-0.02, 0.02), "y": (-0.02, 0.02)},
    #                 shear=(-5, 5),
    #                 rotate=(-180, 180),
    #                 order=0,  # 关键：mask 不插值
    #                 backend="cv2",
    #                 seed=rng,
    #             ),
    #             iaa.ElasticTransformation(
    #                 alpha=(0, 30.0), sigma=5.0, order=0, seed=rng  # 关键：mask 最近邻
    #             ),
    #
    #             # --- 翻转 ---
    #             iaa.Fliplr(0.5, seed=rng),
    #             iaa.Flipud(0.5, seed=rng),
    #
    #             # --- 固定裁剪到输入大小 ---
    #             iaa.CropToFixedSize(
    #                 self.input_shape[0], self.input_shape[1], position="center"
    #             ),
    #         ]
    #
    #         # ===============================
    #         # 🔹 输入增强（颜色、噪声与染色扰动）
    #         # ===============================
    #         input_augs = [
    #             # 模糊与噪声
    #             iaa.OneOf(
    #                 [
    #                     iaa.Lambda(
    #                         seed=rng,
    #                         func_images=lambda *args: gaussian_blur(*args, max_ksize=3),
    #                     ),
    #                     iaa.Lambda(
    #                         seed=rng,
    #                         func_images=lambda *args: median_blur(*args, max_ksize=3),
    #                     ),
    #                     iaa.AdditiveGaussianNoise(
    #                         loc=0, scale=(0.0, 0.05 * 255), per_channel=0.5
    #                     ),
    #                 ]
    #             ),
    #
    #             # --- 模拟染色差异 (Stain Normalization-like Augmentation) ---
    #             iaa.OneOf([
    #                 iaa.Multiply((0.8, 1.2), per_channel=0.5),  # 亮度/染料强度变化
    #                 iaa.AddToHueAndSaturation((-12, 12)),  # H&E偏色变化
    #                 iaa.LinearContrast((0.75, 1.25)),  # 对比度变化
    #                 iaa.GammaContrast((0.8, 1.2)),  # gamma 模拟曝光差异
    #             ], seed=rng),
    #
    #             # --- 随机颜色扰动 ---
    #             iaa.Sequential(
    #                 [
    #                     iaa.Lambda(
    #                         seed=rng,
    #                         func_images=lambda *args: add_to_hue(*args, range=(-8, 8)),
    #                     ),
    #                     iaa.Lambda(
    #                         seed=rng,
    #                         func_images=lambda *args: add_to_saturation(
    #                             *args, range=(-0.2, 0.2)
    #                         ),
    #                     ),
    #                     iaa.Lambda(
    #                         seed=rng,
    #                         func_images=lambda *args: add_to_brightness(
    #                             *args, range=(-26, 26)
    #                         ),
    #                     ),
    #                     iaa.Lambda(
    #                         seed=rng,
    #                         func_images=lambda *args: add_to_contrast(
    #                             *args, range=(0.75, 1.25)
    #                         ),
    #                     ),
    #                 ],
    #                 random_order=True,
    #             ),
    #         ]
    #
    #     elif mode == "valid":
    #         shape_augs = [
    #             iaa.CropToFixedSize(
    #                 self.input_shape[0], self.input_shape[1], position="center"
    #             )
    #         ]
    #         input_augs = []
    #
    #     return shape_augs, input_augs
        # if mode == "train":
        #     shape_augs = [
        #         # * order = ``0`` -> ``cv2.INTER_NEAREST``
        #         # * order = ``1`` -> ``cv2.INTER_LINEAR``
        #         # * order = ``2`` -> ``cv2.INTER_CUBIC``
        #         # * order = ``3`` -> ``cv2.INTER_CUBIC``
        #         # * order = ``4`` -> ``cv2.INTER_CUBIC``
        #         # ! for pannuke v0, no rotation or translation, just flip to avoid mirror padding
        #         iaa.Affine(
        #             # scale images to 80-120% of their size, individually per axis
        #             # scale={"x": (0.8, 1.2), "y": (0.8, 1.2)},
        #             scale={"x": (0.5, 2.0), "y": (0.5, 2.0)},
        #             # translate by -A to +A percent (per axis)
        #             translate_percent={"x": (-0.01, 0.01), "y": (-0.01, 0.01)},
        #             shear=(-5, 5),  # shear by -5 to +5 degrees
        #             rotate=(-179, 179),  # rotate by -179 to +179 degrees
        #             order=0,  # use nearest neighbour
        #             backend="cv2",  # opencv for fast processing
        #             seed=rng,
        #         ),
        #         # set position to 'center' for center crop
        #         # else 'uniform' for random crop
        #         iaa.CropToFixedSize(
        #             self.input_shape[0], self.input_shape[1], position="center"
        #         ),
        #         iaa.Fliplr(0.5, seed=rng),
        #         iaa.Flipud(0.5, seed=rng),
        #     ]
        #
        #     input_augs = [
        #         iaa.OneOf(
        #             [
        #                 iaa.Lambda(
        #                     seed=rng,
        #                     func_images=lambda *args: gaussian_blur(*args, max_ksize=3),
        #                 ),
        #                 iaa.Lambda(
        #                     seed=rng,
        #                     func_images=lambda *args: median_blur(*args, max_ksize=3),
        #                 ),
        #                 iaa.AdditiveGaussianNoise(
        #                     loc=0, scale=(0.0, 0.05 * 255), per_channel=0.5
        #                 ),
        #             ]
        #         ),
        #         iaa.Sequential(
        #             [
        #                 iaa.Lambda(
        #                     seed=rng,
        #                     func_images=lambda *args: add_to_hue(*args, range=(-8, 8)),
        #                 ),
        #                 iaa.Lambda(
        #                     seed=rng,
        #                     func_images=lambda *args: add_to_saturation(
        #                         *args, range=(-0.2, 0.2)
        #                     ),
        #                 ),
        #                 iaa.Lambda(
        #                     seed=rng,
        #                     func_images=lambda *args: add_to_brightness(
        #                         *args, range=(-26, 26)
        #                     ),
        #                 ),
        #                 iaa.Lambda(
        #                     seed=rng,
        #                     func_images=lambda *args: add_to_contrast(
        #                         *args, range=(0.75, 1.25)
        #                     ),
        #                 ),
        #             ],
        #             random_order=True,
        #         ),
        #     ]
        # elif mode == "valid":
        #     shape_augs = [
        #         # set position to 'center' for center crop
        #         # else 'uniform' for random crop
        #         iaa.CropToFixedSize(
        #             self.input_shape[0], self.input_shape[1], position="center"
        #         )
        #     ]
        #     input_augs = []
        #
        # return shape_augs, input_augs

import math
from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .net_utils import (DenseBlock, Net, ResidualBlock, TFSamepaddingLayer, UpSample2x)
from .utils import crop_op


# ============================================================
# ---------------------模块（ASPP / CondConv 等） --------
# ============================================================

class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels, dilations=(1, 3, 5, 7)):
        super(ASPP, self).__init__()
        self.blocks = nn.ModuleList()
        for d in dilations:
            self.blocks.append(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=3 if d > 1 else 1,
                    stride=1, padding=d if d > 1 else 0,
                    dilation=d, bias=False
                )
            )
        self.bn = nn.BatchNorm2d(out_channels * len(dilations))
        self.relu = nn.ReLU(inplace=True)
        self.project = nn.Conv2d(out_channels * len(dilations), out_channels, kernel_size=1)

    def forward(self, x):
        feats = [conv(x) for conv in self.blocks]
        out = torch.cat(feats, dim=1)
        out = self.bn(out)
        out = self.relu(out)
        out = self.project(out)
        return out


class CondConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, groups=1, bias=True, K=4):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.K = K

        weight_shape = (K, out_channels, in_channels // groups, *self.kernel_size)
        self.weight = nn.Parameter(
            torch.randn(*weight_shape) * (2.0 / (in_channels * np.prod(self.kernel_size))) ** 0.5
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(K, out_channels))
        else:
            self.register_parameter('bias', None)

        self.routing_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // 4, K),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        routing_logits = self.routing_fc(x)
        routing_weights = F.softmax(routing_logits, dim=1)

        weight = (routing_weights.unsqueeze(2).unsqueeze(3).unsqueeze(4).unsqueeze(5)
                  * self.weight.unsqueeze(0)).sum(dim=1)

        bias = None
        if self.bias is not None:
            bias = (routing_weights.unsqueeze(-1) * self.bias.unsqueeze(0)).sum(dim=1)

        x_reshaped = x.reshape(1, B * C, H, W)
        weight = weight.reshape(B * self.out_channels, self.in_channels // self.groups, *self.kernel_size)
        if bias is not None:
            bias = bias.reshape(B * self.out_channels)

        out = F.conv2d(
            x_reshaped, weight=weight, bias=bias,
            stride=self.stride, padding=self.padding, dilation=self.dilation,
            groups=self.groups * B
        )
        _, _, H_out, W_out = out.shape

        return out.reshape(B, self.out_channels, H_out, W_out)



class HoVerNet(Net):

    def __init__(self, input_ch=3, nr_types=None, freeze=False, mode='original'):
        super().__init__()
        self.mode = mode
        self.freeze = freeze
        self.nr_types = nr_types
        self.output_ch = 3 if nr_types is None else 4

        # ===== encoder =====
        module_list = [
            ("/", nn.Conv2d(input_ch, 64, 7, stride=1, padding=0, bias=False)),
            ("bn", nn.BatchNorm2d(64)),
            ("relu", nn.ReLU(inplace=True)),
        ]
        if mode == 'fast':
            module_list = [("pad", TFSamepaddingLayer(ksize=7, stride=1))] + module_list
        self.conv0 = nn.Sequential(OrderedDict(module_list))

        self.d0 = ResidualBlock(64,  [1, 3, 1], [64, 64, 256], 3, stride=1)
        self.d1 = ResidualBlock(256, [1, 3, 1], [128, 128, 512], 4, stride=2)
        self.d2 = ResidualBlock(512, [1, 3, 1], [256, 256, 1024], 6, stride=2)
        self.d3 = ResidualBlock(1024,[1, 3, 1], [512, 512, 2048], 3, stride=2)

        self.conv_bot = nn.Conv2d(2048, 1024, 1, bias=False)


        # ===== decoder =====
        def create_decoder_branch(out_ch=2, ksize=5):
            u3 = nn.Sequential(OrderedDict([
                ("aspp", ASPP(1024, 256)),
                ("dense", DenseBlock(256, [1, ksize], [128, 32], 8, split=4)),
                ("convf", nn.Conv2d(512, 512, 1, bias=False)),
            ]))
            u2 = nn.Sequential(OrderedDict([
                ("conva", CondConv2d(512, 128, ksize, padding=0, bias=False, K=4)),
                ("dense", DenseBlock(128, [1, ksize], [128, 32], 4, split=4)),
                ("convf", nn.Conv2d(256, 256, 1, bias=False)),
            ]))
            u1 = nn.Sequential(OrderedDict([
                ("conva/pad", TFSamepaddingLayer(ksize=ksize, stride=1)),
                ("conva", CondConv2d(256, 64, ksize, padding=0, bias=False, K=4)),
            ]))
            u0 = nn.Sequential(OrderedDict([
                ("bn", nn.BatchNorm2d(64)),
                ("relu", nn.ReLU(inplace=True)),
                ("conv", nn.Conv2d(64, out_ch, 1, bias=True)),
            ]))
            return nn.Sequential(OrderedDict([("u3", u3), ("u2", u2), ("u1", u1), ("u0", u0)]))

        ksize = 5 if mode == 'original' else 3
        if nr_types is None:
            self.decoder = nn.ModuleDict(OrderedDict([
                ("np", create_decoder_branch(2, ksize)),
                ("hv", create_decoder_branch(2, ksize)),
            ]))
        else:
            self.decoder = nn.ModuleDict(OrderedDict([
                ("tp", create_decoder_branch(nr_types, ksize)),
                ("np", create_decoder_branch(2, ksize)),
                ("hv", create_decoder_branch(2, ksize)),
            ]))

        self.upsample2x = UpSample2x()
        self.weights_init()

    def forward(self, imgs, *_, **__):
        imgs = imgs / 255.0

        # ===== encoder =====
        d0 = self.conv0(imgs)
        d0 = self.d0(d0)
        d1 = self.d1(d0)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d3 = self.conv_bot(d3)


        d = [d0, d1, d2, d3]

        if self.mode == 'original':
            d[0] = crop_op(d[0], [184, 184])
            d[1] = crop_op(d[1], [72, 72])
        else:
            d[0] = crop_op(d[0], [92, 92])
            d[1] = crop_op(d[1], [36, 36])

        # ===== decoder =====
        out_dict = {}
        for name, dec in self.decoder.items():
            u3 = F.interpolate(self.upsample2x(d[-1]), size=d[-2].shape[2:], mode='bilinear', align_corners=True) + d[-2]
            u3 = dec[0](u3)

            u2 = F.interpolate(self.upsample2x(u3), size=d[-3].shape[2:], mode='bilinear', align_corners=True) + d[-3]
            u2 = dec[1](u2)

            u1 = F.interpolate(self.upsample2x(u2), size=d[-4].shape[2:], mode='bilinear', align_corners=True) + d[-4]
            u1 = dec[2](u1)

            u0 = dec[3](u1)
            out_dict[name] = u0

        return out_dict, {}


def create_model(mode=None, **kwargs):
    assert mode in ['original', 'fast']
    return HoVerNet(mode=mode, **kwargs)

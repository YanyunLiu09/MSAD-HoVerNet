# models/modules.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------
# MMD loss (RBF multi-kernel)
# -------------------------
def gaussian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    """
    source: tensor [B, D]
    target: tensor [B, D]
    returns kernel matrix of size [2B, 2B]
    """
    n_samples = int(source.size(0)) + int(target.size(0))
    total = torch.cat([source, target], dim=0)  # [2B, D]
    total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), total.size(1))
    total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), total.size(1))
    L2_distance = ((total0 - total1) ** 2).sum(2)  # [2B,2B]

    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
    kernel_val = [torch.exp(-L2_distance / bw) for bw in bandwidth_list]
    return sum(kernel_val) / len(kernel_val)

def mmd_loss(source, target):
    """
    source, target: [B, D] (e.g., channel-pooled features)
    returns scalar loss
    """
    kernels = gaussian_kernel(source, target)
    batch_size = int(source.size(0))
    XX = kernels[:batch_size, :batch_size]
    YY = kernels[batch_size:, batch_size:]
    XY = kernels[:batch_size, batch_size:]
    YX = kernels[batch_size:, :batch_size]
    loss = torch.mean(XX + YY - XY - YX)
    return loss

# -------------------------
# Adaptive Skip Fusion Module
# -------------------------
class AdaptiveSkipFusion(nn.Module):
    """
    输入： feat_low, feat_high (shape: B x C x H x W)
    输出： fused feature (same shape)
    通过一个小的 conv-sigmoid 生成 alpha ∈ [0,1]（spatial-wise）
    fused = alpha * feat_low + (1-alpha) * feat_high
    """
    def __init__(self, in_channels):
        super(AdaptiveSkipFusion, self).__init__()
        # 使用 1x1 conv 压缩后再输出一个单通道权重图
        self.conv_attn = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

    def forward(self, feat_low, feat_high):
        # 如果 feat_low 和 feat_high 大小不同，先做上/下采样以匹配 feat_high
        if feat_low.shape[2:] != feat_high.shape[2:]:
            feat_low = F.interpolate(feat_low, size=feat_high.shape[2:], mode='bilinear', align_corners=False)

        concat = torch.cat([feat_low, feat_high], dim=1)  # B x 2C x H x W
        alpha = self.conv_attn(concat)  # B x 1 x H x W
        fused = alpha * feat_low + (1.0 - alpha) * feat_high
        return fused

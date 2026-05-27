import torch.nn as nn
import torch.nn.functional as F


class ConvBnRelu(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class FPN(nn.Module):
    def __init__(self, in_channels, out_channels=128, deform_groups=4, gamma_mode='SE', beta_mode='contextgatedconv'):
        super(FPN, self).__init__()

        self.lateral_p2 = ConvBnRelu(in_channels[0], out_channels, kernel_size=1, padding=0)
        self.lateral_p3 = ConvBnRelu(in_channels[1], out_channels, kernel_size=1, padding=0)
        self.lateral_p4 = ConvBnRelu(in_channels[2], out_channels, kernel_size=1, padding=0)
        self.lateral_p5 = ConvBnRelu(in_channels[3], out_channels, kernel_size=1, padding=0)

        self.smooth_p2 = ConvBnRelu(out_channels, out_channels)
        self.smooth_p3 = ConvBnRelu(out_channels, out_channels)
        self.smooth_p4 = ConvBnRelu(out_channels, out_channels)
        self.smooth_p5 = ConvBnRelu(out_channels, out_channels)

    def forward(self, input):
        c2, c3, c4, c5 = input

        p5 = self.lateral_p5(c5)
        p4 = self.lateral_p4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode='bilinear', align_corners=False)
        p3 = self.lateral_p3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode='bilinear', align_corners=False)
        p2 = self.lateral_p2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode='bilinear', align_corners=False)

        p5 = self.smooth_p5(p5)
        p4 = self.smooth_p4(p4)
        p3 = self.smooth_p3(p3)
        p2 = self.smooth_p2(p2)

        return p2, p3, p4, p5

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_padding_shape(filter_shape, stride):
    def _pad_top_bottom(filter_dim, stride_val):
        if filter_dim % stride_val == 0:
            pad_along = max(filter_dim - stride_val, 0)
        else:
            pad_along = max(filter_dim - (filter_dim % stride_val), 0)
        pad_top = pad_along // 2
        pad_bottom = pad_along - pad_top
        return pad_top, pad_bottom

    pads = []
    for f, s in zip(filter_shape, stride):
        pads.append(_pad_top_bottom(f, s))
    return pads


class MaxPool3dSamePadding(nn.MaxPool3d):
    def compute_pad(self, dim, s):
        if s % self.stride[dim] == 0:
            return max(self.kernel_size[dim] - self.stride[dim], 0)
        return max(self.kernel_size[dim] - (s % self.stride[dim]), 0)

    def forward(self, x):
        # x: [B,C,T,H,W]
        t, h, w = x.size(2), x.size(3), x.size(4)
        pad_t = self.compute_pad(0, t)
        pad_h = self.compute_pad(1, h)
        pad_w = self.compute_pad(2, w)

        pad_t_f = pad_t // 2
        pad_t_b = pad_t - pad_t_f
        pad_h_f = pad_h // 2
        pad_h_b = pad_h - pad_h_f
        pad_w_f = pad_w // 2
        pad_w_b = pad_w - pad_w_f

        x = F.pad(x, (pad_w_f, pad_w_b, pad_h_f, pad_h_b, pad_t_f, pad_t_b))
        return super().forward(x)


class Unit3D(nn.Module):
    def __init__(
        self,
        in_channels,
        output_channels,
        kernel_shape=(1, 1, 1),
        stride=(1, 1, 1),
        activation_fn=F.relu,
        use_batch_norm=True,
        use_bias=False,
        name="unit_3d",
    ):
        super().__init__()
        self.name = name
        self.activation_fn = activation_fn
        self.use_batch_norm = use_batch_norm
        self.kernel_shape = kernel_shape
        self.stride = stride

        self.conv3d = nn.Conv3d(
            in_channels=in_channels,
            out_channels=output_channels,
            kernel_size=kernel_shape,
            stride=stride,
            padding=0,
            bias=use_bias,
        )
        if self.use_batch_norm:
            self.bn = nn.BatchNorm3d(output_channels, eps=1e-3, momentum=0.01)

    def compute_pad(self, dim, s):
        if s % self.stride[dim] == 0:
            return max(self.kernel_shape[dim] - self.stride[dim], 0)
        return max(self.kernel_shape[dim] - (s % self.stride[dim]), 0)

    def forward(self, x):
        # x: [B,C,T,H,W]
        t, h, w = x.size(2), x.size(3), x.size(4)
        pad_t = self.compute_pad(0, t)
        pad_h = self.compute_pad(1, h)
        pad_w = self.compute_pad(2, w)

        pad_t_f = pad_t // 2
        pad_t_b = pad_t - pad_t_f
        pad_h_f = pad_h // 2
        pad_h_b = pad_h - pad_h_f
        pad_w_f = pad_w // 2
        pad_w_b = pad_w - pad_w_f

        x = F.pad(x, (pad_w_f, pad_w_b, pad_h_f, pad_h_b, pad_t_f, pad_t_b))
        x = self.conv3d(x)
        if self.use_batch_norm:
            x = self.bn(x)
        if self.activation_fn is not None:
            x = self.activation_fn(x)
        return x


class InceptionModule(nn.Module):
    def __init__(self, in_channels, out_channels, name):
        """
        out_channels: [b0, b1a, b1b, b2a, b2b, b3b]
        """
        super().__init__()
        self.name = name

        self.b0 = Unit3D(
            in_channels=in_channels,
            output_channels=out_channels[0],
            kernel_shape=(1, 1, 1),
            name=name + "/Branch_0/Conv3d_0a_1x1",
        )

        self.b1a = Unit3D(
            in_channels=in_channels,
            output_channels=out_channels[1],
            kernel_shape=(1, 1, 1),
            name=name + "/Branch_1/Conv3d_0a_1x1",
        )
        self.b1b = Unit3D(
            in_channels=out_channels[1],
            output_channels=out_channels[2],
            kernel_shape=(3, 3, 3),
            name=name + "/Branch_1/Conv3d_0b_3x3",
        )

        self.b2a = Unit3D(
            in_channels=in_channels,
            output_channels=out_channels[3],
            kernel_shape=(1, 1, 1),
            name=name + "/Branch_2/Conv3d_0a_1x1",
        )
        self.b2b = Unit3D(
            in_channels=out_channels[3],
            output_channels=out_channels[4],
            kernel_shape=(3, 3, 3),
            name=name + "/Branch_2/Conv3d_0b_3x3",
        )

        self.b3a = MaxPool3dSamePadding(
            kernel_size=(3, 3, 3),
            stride=(1, 1, 1),
            padding=0,
        )
        self.b3b = Unit3D(
            in_channels=in_channels,
            output_channels=out_channels[5],
            kernel_shape=(1, 1, 1),
            name=name + "/Branch_3/Conv3d_0b_1x1",
        )

    def forward(self, x):
        b0 = self.b0(x)
        b1 = self.b1b(self.b1a(x))
        b2 = self.b2b(self.b2a(x))
        b3 = self.b3b(self.b3a(x))
        return torch.cat([b0, b1, b2, b3], dim=1)


class InceptionI3d(nn.Module):
    VALID_ENDPOINTS = (
        "Conv3d_1a_7x7",
        "MaxPool3d_2a_3x3",
        "Conv3d_2b_1x1",
        "Conv3d_2c_3x3",
        "MaxPool3d_3a_3x3",
        "Mixed_3b",
        "Mixed_3c",
        "MaxPool3d_4a_3x3",
        "Mixed_4b",
        "Mixed_4c",
        "Mixed_4d",
        "Mixed_4e",
        "Mixed_4f",
        "MaxPool3d_5a_2x2",
        "Mixed_5b",
        "Mixed_5c",
        "Logits",
        "Predictions",
    )

    def __init__(
        self,
        num_classes=400,
        spatial_squeeze=True,
        final_endpoint="Logits",
        in_channels=3,
        dropout_keep_prob=0.5,
    ):
        super().__init__()

        if final_endpoint not in self.VALID_ENDPOINTS:
            raise ValueError(f"Unknown final endpoint {final_endpoint}")

        self.num_classes = num_classes
        self.spatial_squeeze = spatial_squeeze
        self.final_endpoint = final_endpoint
        self.dropout_keep_prob = dropout_keep_prob

        self.end_points = nn.ModuleDict()

        self.end_points["Conv3d_1a_7x7"] = Unit3D(
            in_channels=in_channels,
            output_channels=64,
            kernel_shape=(7, 7, 7),
            stride=(2, 2, 2),
            name="Conv3d_1a_7x7",
        )
        if final_endpoint == "Conv3d_1a_7x7":
            self.build()
            return

        self.end_points["MaxPool3d_2a_3x3"] = MaxPool3dSamePadding(
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=0,
        )
        if final_endpoint == "MaxPool3d_2a_3x3":
            self.build()
            return

        self.end_points["Conv3d_2b_1x1"] = Unit3D(
            in_channels=64,
            output_channels=64,
            kernel_shape=(1, 1, 1),
            name="Conv3d_2b_1x1",
        )
        if final_endpoint == "Conv3d_2b_1x1":
            self.build()
            return

        self.end_points["Conv3d_2c_3x3"] = Unit3D(
            in_channels=64,
            output_channels=192,
            kernel_shape=(3, 3, 3),
            name="Conv3d_2c_3x3",
        )
        if final_endpoint == "Conv3d_2c_3x3":
            self.build()
            return

        self.end_points["MaxPool3d_3a_3x3"] = MaxPool3dSamePadding(
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=0,
        )
        if final_endpoint == "MaxPool3d_3a_3x3":
            self.build()
            return

        self.end_points["Mixed_3b"] = InceptionModule(192, [64, 96, 128, 16, 32, 32], name="Mixed_3b")
        if final_endpoint == "Mixed_3b":
            self.build()
            return

        self.end_points["Mixed_3c"] = InceptionModule(256, [128, 128, 192, 32, 96, 64], name="Mixed_3c")
        if final_endpoint == "Mixed_3c":
            self.build()
            return

        self.end_points["MaxPool3d_4a_3x3"] = MaxPool3dSamePadding(
            kernel_size=(3, 3, 3),
            stride=(2, 2, 2),
            padding=0,
        )
        if final_endpoint == "MaxPool3d_4a_3x3":
            self.build()
            return

        self.end_points["Mixed_4b"] = InceptionModule(480, [192, 96, 208, 16, 48, 64], name="Mixed_4b")
        if final_endpoint == "Mixed_4b":
            self.build()
            return

        self.end_points["Mixed_4c"] = InceptionModule(512, [160, 112, 224, 24, 64, 64], name="Mixed_4c")
        if final_endpoint == "Mixed_4c":
            self.build()
            return

        self.end_points["Mixed_4d"] = InceptionModule(512, [128, 128, 256, 24, 64, 64], name="Mixed_4d")
        if final_endpoint == "Mixed_4d":
            self.build()
            return

        self.end_points["Mixed_4e"] = InceptionModule(512, [112, 144, 288, 32, 64, 64], name="Mixed_4e")
        if final_endpoint == "Mixed_4e":
            self.build()
            return

        self.end_points["Mixed_4f"] = InceptionModule(528, [256, 160, 320, 32, 128, 128], name="Mixed_4f")
        if final_endpoint == "Mixed_4f":
            self.build()
            return

        self.end_points["MaxPool3d_5a_2x2"] = MaxPool3dSamePadding(
            kernel_size=(2, 2, 2),
            stride=(2, 2, 2),
            padding=0,
        )
        if final_endpoint == "MaxPool3d_5a_2x2":
            self.build()
            return

        self.end_points["Mixed_5b"] = InceptionModule(832, [256, 160, 320, 32, 128, 128], name="Mixed_5b")
        if final_endpoint == "Mixed_5b":
            self.build()
            return

        self.end_points["Mixed_5c"] = InceptionModule(832, [384, 192, 384, 48, 128, 128], name="Mixed_5c")
        if final_endpoint == "Mixed_5c":
            self.build()
            return

        self.avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(1.0 - dropout_keep_prob)
        self.logits = Unit3D(
            in_channels=1024,
            output_channels=self.num_classes,
            kernel_shape=(1, 1, 1),
            activation_fn=None,
            use_batch_norm=False,
            use_bias=True,
            name="logits",
        )

        self.build()

    def build(self):
        pass

    def replace_logits(self, num_classes):
        self.num_classes = num_classes
        self.logits = Unit3D(
            in_channels=1024,
            output_channels=self.num_classes,
            kernel_shape=(1, 1, 1),
            activation_fn=None,
            use_batch_norm=False,
            use_bias=True,
            name="logits",
        )

    def extract_features(self, x):
        """
        返回 Mixed_5c 输出特征：
        [B, 1024, T', H', W']
        """
        for end_point in self.VALID_ENDPOINTS:
            if end_point in self.end_points:
                x = self.end_points[end_point](x)
                if end_point == "Mixed_5c":
                    return x
        return x

    def forward(self, x):
        x = self.extract_features(x)
        x = self.avg_pool(x)        # [B,1024,1,1,1]
        x = self.dropout(x)
        x = self.logits(x)          # [B,num_classes,1,1,1]
        if self.spatial_squeeze:
            x = x.squeeze(4).squeeze(3).squeeze(2)
        return x
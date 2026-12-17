import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Identity
from torch.nn.init import zeros_, trunc_normal_, ones_

NORM_LAYERS = {
    'bn': nn.BatchNorm2d,
    'in': nn.InstanceNorm2d,
    'ln': nn.LayerNorm
}

###############################################
#          Basic Convolution Unit             #
###############################################

class ConvBlock(nn.Module):
    def __init__(self, in_fea, out_fea, kernel_size=3, stride=1, padding=1, norm='bn', relu_slop=0.2, dropout=None):
        super(ConvBlock, self).__init__()
        layers = [nn.Conv2d(in_channels=in_fea, out_channels=out_fea, kernel_size=kernel_size, stride=stride, padding=padding)]
        if norm in NORM_LAYERS:
            layers.append(NORM_LAYERS[norm](out_fea))
        layers.append(nn.LeakyReLU(relu_slop, inplace=True))
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class ConvBlock_Tanh(nn.Module):
    def __init__(self, in_fea, out_fea, kernel_size=3, stride=1, padding=1, norm=None):
        super(ConvBlock_Tanh, self).__init__()
        layers = [nn.Conv2d(in_channels=in_fea, out_channels=out_fea, kernel_size=kernel_size, stride=stride, padding=padding)]
        if norm is not None and norm in NORM_LAYERS:
            layers.append(NORM_LAYERS[norm](out_fea))
        layers.append(nn.Tanh())
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


###############################################
#          Deconvolution / Upsample           #
###############################################

class DeconvBlock(nn.Module):
    def __init__(self, in_fea, out_fea, kernel_size=2, stride=2, padding=0, output_padding=0, norm='bn'):
        super(DeconvBlock, self).__init__()
        layers = [nn.ConvTranspose2d(in_channels=in_fea, out_channels=out_fea, kernel_size=kernel_size, stride=stride, padding=padding, output_padding=output_padding)]
        if norm in NORM_LAYERS:
            layers.append(NORM_LAYERS[norm](out_fea))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


###############################################
#         Global Context Module               #
###############################################

class GlobalContextBlock(nn.Module):
    def __init__(self, dim, reduction=4):
        super(GlobalContextBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(dim * 2, dim // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(dim // reduction, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        avg = self.avg_pool(x).flatten(1)
        maxv = self.max_pool(x).flatten(1)
        g = self.fc(torch.cat([avg, maxv], dim=1))
        g = g.unsqueeze(-1).unsqueeze(-1)
        return x * g


###############################################
#         MixFormer Attention Block           #
###############################################

def drop_path_f(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path_f(x, self.drop_prob, self.training)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super(Mlp, self).__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


def window_partition2(x, window_size):
    B, C, H, W = x.shape
    x = x.reshape(B, C, H // window_size[0], window_size[0], W // window_size[1], window_size[1])
    windows = x.permute(0, 2, 4, 3, 5, 1).contiguous().view(-1, window_size[0] * window_size[1], C)
    return windows


def window_reverse2(windows, window_size, H, W, C):
    B = int(windows.shape[0] / (H * W / window_size[0] / window_size[1]))
    x = windows.view(B, H // window_size[0], W // window_size[1], window_size[0], window_size[1], -1)
    x = x.permute(0, 5, 1, 3, 2, 4).contiguous().view(B, -1, H, W)
    return x


class MixingAttention(nn.Module):
    def __init__(self, dim, window_size, dwconv_kernel_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super(MixingAttention, self).__init__()
        self.dim = dim
        attn_dim = dim // 2
        self.window_size = window_size
        self.dwconv_kernel_size = dwconv_kernel_size
        self.num_heads = num_heads
        head_dim = attn_dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        relative_coords = self._get_rel_pos()
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.proj_attn = nn.Linear(dim, dim // 2)
        self.proj_attn_norm = nn.LayerNorm(dim // 2)
        self.proj_cnn = nn.Linear(dim, dim)
        self.proj_cnn_norm = nn.LayerNorm(dim)

        self.dwconv3x3 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=self.dwconv_kernel_size, padding=self.dwconv_kernel_size // 2, groups=dim),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )
        self.channel_interaction = nn.Sequential(
            nn.Conv2d(dim, dim // 8, kernel_size=1),
            nn.BatchNorm2d(dim // 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 8, dim // 2, kernel_size=1),
        )
        self.projection = nn.Conv2d(dim, dim // 2, kernel_size=1)
        self.conv_norm = nn.BatchNorm2d(dim // 2)

        self.qkv = nn.Linear(dim // 2, dim // 2 * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.spatial_interaction = nn.Sequential(
            nn.Conv2d(dim // 2, dim // 16, kernel_size=1),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 16, 1, kernel_size=1)
        )
        self.attn_norm = nn.LayerNorm(dim // 2)

        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def _get_rel_pos(self):
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)

        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        return relative_coords

    def forward(self, x, H, W, mask=None):
        x_atten = self.proj_attn_norm(self.proj_attn(x))
        x_cnn = self.proj_cnn_norm(self.proj_cnn(x))
        x_cnn = window_reverse2(x_cnn, self.window_size, H, W, x_cnn.shape[-1])

        x_cnn = self.dwconv3x3(x_cnn)
        channel_interaction = self.channel_interaction(F.adaptive_avg_pool2d(x_cnn, output_size=1))
        x_cnn = self.projection(x_cnn)

        B_, N, C = x_atten.shape
        qkv = self.qkv(x_atten).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]


        x_cnn2v = torch.sigmoid(channel_interaction).reshape(-1, 1, self.num_heads, 1, C // self.num_heads)
        v = v.reshape(x_cnn2v.shape[0], -1, self.num_heads, N, C // self.num_heads)
        v = v * (1.0 + x_cnn2v)
        v = v.reshape(-1, self.num_heads, N, C // self.num_heads)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)

        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.reshape([B_ // nW, nW, self.num_heads, N, N]) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.reshape(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        x_atten = (attn @ v).transpose(1, 2).reshape(B_, N, C)

        x_spatial = window_reverse2(x_atten, self.window_size, H, W, C)
        spatial_interaction = self.spatial_interaction(x_spatial)

        x_cnn = x_cnn * (1.0 + torch.sigmoid(spatial_interaction))
        x_cnn = self.conv_norm(x_cnn)
        x_cnn = window_partition2(x_cnn, self.window_size)

        x_atten = self.attn_norm(x_atten)
        x = torch.cat([x_cnn, x_atten], dim=2)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MixingBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=7, dwconv_kernel_size=3, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super(MixingBlock, self).__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        self.norm1 = norm_layer(dim)
        self.attn = MixingAttention(
            dim, window_size=(self.window_size, self.window_size),
            dwconv_kernel_size=dwconv_kernel_size, num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.H = None
        self.W = None

    def forward(self, x, mask_matrix=None):
        B, L, C = x.shape
        H, W = self.H, self.W
        assert L == H * W, f"input feature size {L} does not match H*W {H*W}"

        shortcut = x
        x = self.norm1(x)
        x = x.reshape(B, H, W, C)

        pad_l = pad_t = 0
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, [0, 0, pad_l, pad_r, pad_t, pad_b])
        _, Hp, Wp, _ = x.shape

        shifted_x = x
        attn_mask = None

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.reshape(-1, self.window_size * self.window_size, C)

        attn_windows = self.attn(x_windows, Hp, Wp, mask=attn_mask)
        attn_windows = attn_windows.reshape([-1, self.window_size, self.window_size, C])
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)

        if pad_r > 0 or pad_b > 0:
            shifted_x = shifted_x[:, :H, :W, :]

        x = shifted_x.reshape([B, H * W, C])
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class ConvMerging(nn.Module):
    def __init__(self, dim, out_dim, norm_layer=nn.LayerNorm):
        super(ConvMerging, self).__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.reduction = nn.Conv2d(dim, out_dim, kernel_size=2, stride=2)
        self.norm = nn.BatchNorm2d(dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        x = x.view(B, H, W, C)
        pad_input = (H % 2 == 1) or (W % 2 == 1)
        if pad_input:
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
            H = H + H % 2
            W = W + W % 2

        x = x.permute(0, 3, 1, 2)
        x = self.norm(x)
        x = self.reduction(x)
        new_H, new_W = x.shape[2], x.shape[3]
        x = x.flatten(2).permute(0, 2, 1)
        return x, new_H, new_W


class BasicLayerMix(nn.Module):
    def __init__(self, dim, depth, num_heads, window_size=7, dwconv_kernel_size=3,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, out_dim=0):
        super(BasicLayerMix, self).__init__()
        self.window_size = window_size
        self.depth = depth

        self.blocks = nn.ModuleList([
            MixingBlock(
                dim=dim, num_heads=num_heads, window_size=window_size,
                dwconv_kernel_size=dwconv_kernel_size, shift_size=0,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop, attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, (np.ndarray, list)) else drop_path,
                norm_layer=norm_layer
            ) for i in range(depth)
        ])

        if downsample is not None:
            self.downsample = downsample(dim=dim, out_dim=out_dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, H, W):
        for blk in self.blocks:
            blk.H, blk.W = H, W
            x = blk(x, None)
        if self.downsample is not None:
            x_down, new_H, new_W = self.downsample(x, H, W)
            return new_H, new_W, x_down, new_H, new_W
        else:
            return H, W, x, H, W


class ConvEmbed(nn.Module):
    def __init__(self, patch_size=4, in_chans=256, embed_dim=256, norm_layer=None):
        super(ConvEmbed, self).__init__()
        self.patch_size = (patch_size, patch_size)
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim // 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU(),
            nn.Conv2d(embed_dim // 2, embed_dim // 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU(),
            nn.Conv2d(embed_dim // 2, embed_dim // 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU(),
        )
        self.proj = nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        _, _, H, W = x.shape
        if W % self.patch_size[1] != 0:
            x = F.pad(x, [0, self.patch_size[1] - W % self.patch_size[1], 0, 0])
        if H % self.patch_size[0] != 0:
            x = F.pad(x, [0, 0, 0, self.patch_size[0] - H % self.patch_size[0]])

        x = self.stem(x)
        x = self.proj(x)
        _, _, Hp, Wp = x.shape

        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        x = x.permute(0, 2, 1).reshape(-1, self.embed_dim, Hp, Wp)
        return x, Hp, Wp


class MixFormer70(nn.Module):
    def __init__(self, img_size=224, patch_size=2, in_chans=256, class_num=1000,
                 embed_dim=256, depths=[4, 8], num_heads=[4, 8], window_size=8,
                 dwconv_kernel_size=3, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1, norm_layer=nn.LayerNorm,
                 patch_norm=True, **kwargs):
        super(MixFormer70, self).__init__()
        self.num_layers = len(depths)
        self.embed_dim = [256, 512]
        self.num_features = int(self.embed_dim[-1])

        self.patch_embed = ConvEmbed(
            patch_size=patch_size, in_chans=in_chans,
            embed_dim=self.embed_dim[0], norm_layer=norm_layer if patch_norm else None
        )
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = np.linspace(0, drop_path_rate, sum(depths)).tolist()

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayerMix(
                dim=int(self.embed_dim[i_layer]), depth=depths[i_layer],
                num_heads=num_heads[i_layer], window_size=window_size,
                dwconv_kernel_size=dwconv_kernel_size, mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=ConvMerging if (i_layer < self.num_layers - 1) else None,
                out_dim=int(self.embed_dim[i_layer + 1]) if (i_layer < self.num_layers - 1) else 0
            )
            self.layers.append(layer)

        self.norm = norm_layer(self.num_features)
        self.global_ctx = GlobalContextBlock(self.num_features)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            zeros_(m.bias)
            ones_(m.weight)

    def forward_features(self, x):
        x, H, W = self.patch_embed(x)
        _, _, Wh, Ww = x.shape
        x = x.flatten(2).permute(0, 2, 1)
        x = self.pos_drop(x)

        for layer in self.layers:
            H, W, x, Wh, Ww = layer(x, Wh, Ww)

        x = self.norm(x)
        return x, H, W

    def forward(self, x):
        x, H, W = self.forward_features(x)
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        x = x.view(B, C, H, W)
        x = self.global_ctx(x)
        return x


###############################################
#       Encoder & Decoder Units               #
###############################################

class MultiScaleStem(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(MultiScaleStem, self).__init__()
        self.conv7 = ConvBlock(in_channels, out_channels // 2, kernel_size=(7, 1), stride=(2, 1), padding=(3, 0))
        self.conv3 = ConvBlock(in_channels, out_channels // 2, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0))
        self.fuse = ConvBlock(out_channels, out_channels, kernel_size=1, padding=0)

    def forward(self, x):
        f7 = self.conv7(x)
        f3 = self.conv3(x)
        return self.fuse(torch.cat([f7, f3], dim=1))


class GatedSkipFusion(nn.Module):

    def __init__(self, in_ch, out_ch):
        super(GatedSkipFusion, self).__init__()
        self.conv = ConvBlock(in_ch, out_ch, kernel_size=1, padding=0)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, out_ch // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch // 4, out_ch, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        feat = self.conv(x)
        weight = self.gate(feat)
        return feat * (1.0 + weight)


class Encoder_Trans(nn.Module):
    def __init__(self, in_channels=5):
        super(Encoder_Trans, self).__init__()
        self.stem = MultiScaleStem(in_channels, 32)
        self.convblock2_1 = ConvBlock(32, 32, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0))
        self.convblock2_2 = ConvBlock(32, 32, kernel_size=(3, 1), padding=(1, 0))
        self.convblock3_1 = ConvBlock(32, 32, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0))
        self.convblock3_2 = ConvBlock(32, 32, kernel_size=(3, 1), padding=(1, 0))
        self.convblock4_1 = ConvBlock(32, 64, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0))
        self.convblock4_2 = ConvBlock(64, 128, kernel_size=(3, 1), padding=(1, 0))
        self.convblock5_1 = ConvBlock(128, 128, stride=2)
        self.convblock5_2 = ConvBlock(128, 128)
        self.convblock6_1 = ConvBlock(128, 256, stride=2)
        self.convblock6_2 = ConvBlock(256, 256)

        self.spatial_adjust = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.MixFormer = MixFormer70()
        self.last_conv = ConvBlock(512, 1024, kernel_size=4, padding=0)

    def forward(self, x):
        x = self.stem(x)
        x = self.convblock2_1(x)
        x = self.convblock2_2(x)
        x = self.convblock3_1(x)
        x = self.convblock3_2(x)
        x = self.convblock4_1(x)
        x = self.convblock4_2(x)
        skip3 = x

        x = self.convblock5_1(x)
        x = self.convblock5_2(x)
        skip2 = x

        x = self.convblock6_1(x)
        x = self.convblock6_2(x)
        skip1 = x

        x = F.interpolate(x, size=(16, 16), mode='bilinear', align_corners=True)
        x = self.spatial_adjust(x)
        x_t = self.MixFormer(x)
        x_t = self.last_conv(x_t)

        return x_t, [skip1, skip2, skip3]


class Swin_decoder_openfwi(nn.Module):
    def __init__(self, out_channels=1, dim1=32, dim2=64, dim3=128, dim4=256, dim5=512, dim6=1024):
        super(Swin_decoder_openfwi, self).__init__()
        self.deconv1_0 = DeconvBlock(dim6, dim5, kernel_size=2, stride=2)
        self.deconv1_1 = DeconvBlock(dim5, dim5, kernel_size=3)
        self.deconv1_2 = ConvBlock(dim5, dim5)

        self.deconv2_1 = DeconvBlock(dim5, dim4, kernel_size=4, stride=2, padding=1)
        self.deconv2_2 = ConvBlock(dim4, dim4)
        self.skip_merge1 = GatedSkipFusion(dim4 * 2, dim4)

        self.deconv3_1 = DeconvBlock(dim4, dim3, kernel_size=4, stride=2, padding=1)
        self.deconv3_2 = ConvBlock(dim3, dim3)
        self.skip_merge2 = GatedSkipFusion(dim3 * 2, dim3)

        self.deconv4_1 = DeconvBlock(dim3, dim2, kernel_size=4, stride=2, padding=1)
        self.deconv4_2 = ConvBlock(dim2, dim2)
        self.skip_merge3 = GatedSkipFusion(dim2 + 128, dim2)

        self.deconv5_1 = DeconvBlock(dim2, dim1, kernel_size=4, stride=2, padding=1)
        self.deconv5_2 = ConvBlock(dim1, dim1)
        # 移除最后的 BatchNorm，保留精准 DC 背景速度
        self.deconv6 = ConvBlock_Tanh(dim1, out_channels, norm=None)

    def forward(self, x, skips=None):
        x = self.deconv1_0(x)
        x = self.deconv1_1(x)
        x = self.deconv1_2(x)

        x = self.deconv2_1(x)
        if skips is not None:
            s1 = F.interpolate(skips[0], size=(10, 10), mode='bilinear', align_corners=True)
            x = self.skip_merge1(torch.cat([x, s1], dim=1))
        x = self.deconv2_2(x)

        x = self.deconv3_1(x)
        if skips is not None:
            s2 = F.interpolate(skips[1], size=(20, 20), mode='bilinear', align_corners=True)
            x = self.skip_merge2(torch.cat([x, s2], dim=1))
        x = self.deconv3_2(x)

        x = self.deconv4_1(x)
        if skips is not None:
            s3 = F.interpolate(skips[2], size=(40, 40), mode='bilinear', align_corners=True)
            x = self.skip_merge3(torch.cat([x, s3], dim=1))
        x = self.deconv4_2(x)

        x = self.deconv5_1(x)
        x = self.deconv5_2(x)

        pad_h = (x.shape[2] - 70) // 2
        pad_w = (x.shape[3] - 70) // 2
        x = x[:, :, pad_h:pad_h + 70, pad_w:pad_w + 70]
        x = self.deconv6(x)
        return x


############################################
#            MCFWI Architecture            #
############################################

class MCFWI(nn.Module):
    def __init__(self, in_channels=5, out_channels=1, **kwargs):
        super(MCFWI, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.encoder = Encoder_Trans(in_channels=self.in_channels)
        self.decoder = Swin_decoder_openfwi(out_channels=self.out_channels)

    def forward(self, inputs, *args, **kwargs):
        x, skips = self.encoder(inputs)
        output = self.decoder(x, skips=skips)
        return output


############################################
#       Dedicated SOTA Loss For MCFWI      #
############################################

def ssim_loss_calc(img1, img2, window_size=11):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    mu1 = F.avg_pool2d(img1, window_size, stride=1, padding=window_size // 2)
    mu2 = F.avg_pool2d(img2, window_size, stride=1, padding=window_size // 2)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.avg_pool2d(img1 * img1, window_size, stride=1, padding=window_size // 2) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2 * img2, window_size, stride=1, padding=window_size // 2) - mu2_sq
    sigma12 = F.avg_pool2d(img1 * img2, window_size, stride=1, padding=window_size // 2) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return 1.0 - ssim_map.mean()


class MCFWILoss(nn.Module):

    def __init__(self, l1_weight=1.0, l2_weight=1.0, ssim_weight=0.2, grad_weight=0.5):
        super(MCFWILoss, self).__init__()
        self.l1_weight = l1_weight
        self.l2_weight = l2_weight
        self.ssim_weight = ssim_weight
        self.grad_weight = grad_weight

        dx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        dz = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('kernel_dx', dx)
        self.register_buffer('kernel_dz', dz)

    def forward(self, pred, target):
        B, C, H, W = pred.shape

        depth_weight = torch.linspace(1.0, 1.8, steps=H, device=pred.device).view(1, 1, H, 1)

        diff = torch.abs(pred - target) * depth_weight
        loss_l1 = torch.mean(diff)
        loss_l2 = torch.mean(((pred - target) ** 2) * depth_weight)

        loss_ssim = ssim_loss_calc(pred, target) if self.ssim_weight > 0 else 0.0

        if self.grad_weight > 0:
            pred_dx = F.conv2d(pred, self.kernel_dx, padding=1)
            pred_dz = F.conv2d(pred, self.kernel_dz, padding=1)
            true_dx = F.conv2d(target, self.kernel_dx, padding=1)
            true_dz = F.conv2d(target, self.kernel_dz, padding=1)
            loss_grad = F.l1_loss(pred_dx, true_dx) + F.l1_loss(pred_dz, true_dz)
        else:
            loss_grad = 0.0

        total_loss = (self.l1_weight * loss_l1 +
                      self.l2_weight * loss_l2 +
                      self.ssim_weight * loss_ssim +
                      self.grad_weight * loss_grad)
        return total_loss
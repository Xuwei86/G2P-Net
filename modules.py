import math
from typing import Dict, Optional, Sequence, Tuple, Union


import numpy as np
import torch
from torch import  nn , Tensor
# from torch.nn import functional as F
from functools import partial
class ConvNormAct(nn.Module):

    def __init__(self, dim_in, dim_out, kernel_size, stride=1, dilation=1, groups=1, bias=False,
                 skip=False, norm_layer='bn_2d', act_layer='relu', inplace=True, drop_path_rate=0.):
        super(ConvNormAct, self).__init__()
        self.has_skip = skip and dim_in == dim_out
        padding = math.ceil((kernel_size - stride) / 2)
        self.conv = nn.Conv2d(dim_in, dim_out, kernel_size, stride, padding, dilation, groups, bias)
        self.norm = get_norm(norm_layer)(dim_out)
        self.act = get_act(act_layer)(inplace=inplace)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate else nn.Identity()

    def forward(self, x):
        shortcut = x
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        if self.has_skip:
            x = self.drop_path(x) + shortcut
        return x

class iRMB(nn.Module):

    def __init__(self, dim_in, dim_out, norm_in=True, has_skip=True, exp_ratio=1, norm_layer='bn_2d',
                 act_layer='relu', v_proj=True, dw_ks=3, stride=1, dilation=1, se_ratio=0.0, dim_head=8, window_size=7,
                 attn_s=True, qkv_bias=False, attn_drop=0., drop=0., drop_path=0., v_group=False, attn_pre=False):
        # moconv-n dim_head=8   others 16
        super().__init__()
        self.norm = get_norm(norm_layer)(dim_in) if norm_in else nn.Identity()
        dim_mid = int(dim_in * exp_ratio)
        self.has_skip = (dim_in == dim_out and stride == 1) and has_skip
        self.attn_s = attn_s
        inplace = True
        if self.attn_s:
            assert dim_in % dim_head == 0, 'dim should be divisible by num_heads'
            self.dim_head = dim_head
            self.window_size = window_size
            self.num_head = dim_in // dim_head
            self.scale = self.dim_head ** -0.5
            self.attn_pre = attn_pre
            self.qk = ConvNormAct(dim_in, int(dim_in * 2), kernel_size=1, bias=qkv_bias, norm_layer='none',
                                  act_layer='none')
            self.v = ConvNormAct(dim_in, dim_mid, kernel_size=1, groups=self.num_head if v_group else 1, bias=qkv_bias,
                                 norm_layer='none', act_layer=act_layer, inplace=True)
            self.attn_drop = nn.Dropout(attn_drop)
        else:
            if v_proj:
                self.v = ConvNormAct(dim_in, dim_mid, kernel_size=1, bias=qkv_bias, norm_layer='none',
                                     act_layer=act_layer, inplace=True)
            else:
                self.v = nn.Identity()
        # self.conv_local = ConvNormAct(dim_mid, dim_mid, kernel_size=dw_ks, stride=stride, dilation=dilation,
        #                              groups=dim_mid, norm_layer='bn_2d', act_layer='silu', inplace=inplace)
        # self.se = SE(dim_mid, rd_ratio=se_ratio, act_layer=get_act(act_layer)) if se_ratio > 0.0 else nn.Identity()

        # self.proj_drop = nn.Dropout(drop)
        # self.proj = ConvNormAct(dim_mid, dim_out, kernel_size=1, norm_layer='none', act_layer='none', inplace=inplace)
        # self.drop_path = DropPath(drop_path) if drop_path else nn.Identity()

    def forward(self, x):
        # shortcut = x
        x = self.norm(x)
        B, C, H, W = x.shape
        if self.attn_s:
            # padding
            if self.window_size <= 0:
                window_size_W, window_size_H = W, H
            else:
                window_size_W, window_size_H = self.window_size, self.window_size
            pad_l, pad_t = 0, 0
            pad_r = (window_size_W - W % window_size_W) % window_size_W
            pad_b = (window_size_H - H % window_size_H) % window_size_H
            x = F.pad(x, (pad_l, pad_r, pad_t, pad_b, 0, 0,))
            n1, n2 = (H + pad_b) // window_size_H, (W + pad_r) // window_size_W
            x = rearrange(x, 'b c (h1 n1) (w1 n2) -> (b n1 n2) c h1 w1', n1=n1, n2=n2).contiguous()
            # attention
            b, c, h, w = x.shape
            qk = self.qk(x)
            qk = rearrange(qk, 'b (qk heads dim_head) h w -> qk b heads (h w) dim_head', qk=2, heads=self.num_head,
                           dim_head=self.dim_head).contiguous()
            q, k = qk[0], qk[1]
            attn_spa = (q @ k.transpose(-2, -1)) * self.scale
            attn_spa = attn_spa.softmax(dim=-1)
            attn_spa = self.attn_drop(attn_spa)
            if self.attn_pre:
                x = rearrange(x, 'b (heads dim_head) h w -> b heads (h w) dim_head', heads=self.num_head).contiguous()
                x_spa = attn_spa @ x
                x_spa = rearrange(x_spa, 'b heads (h w) dim_head -> b (heads dim_head) h w', heads=self.num_head, h=h,
                                  w=w).contiguous()
                x_spa = self.v(x_spa)
            else:
                v = self.v(x)
                v = rearrange(v, 'b (heads dim_head) h w -> b heads (h w) dim_head', heads=self.num_head).contiguous()
                x_spa = attn_spa @ v
                x_spa = rearrange(x_spa, 'b heads (h w) dim_head -> b (heads dim_head) h w', heads=self.num_head, h=h,
                                  w=w).contiguous()
            # unpadding
            x = rearrange(x_spa, '(b n1 n2) c h1 w1 -> b c (h1 n1) (w1 n2)', n1=n1, n2=n2).contiguous()
            if pad_r > 0 or pad_b > 0:
                x = x[:, :, :H, :W].contiguous()
        else:
            x = self.v(x)

        return x
class iRMBv2(nn.Module):

    def __init__(self, dim_in, dim_out, norm_in=True, has_skip=True, exp_ratio=1, norm_layer='bn_2d',
                 act_layer='relu', v_proj=True, dw_ks=3, stride=1, dilation=1, se_ratio=0.0, dim_head=8, window_size=7,
                 attn_s=True, qkv_bias=False, attn_drop=0., drop=0., drop_path=0., v_group=False, attn_pre=False):
        # moconv-n dim_head=8   others 16
        super().__init__()
        self.norm = get_norm(norm_layer)(dim_in) if norm_in else nn.Identity()
        dim_mid = int(dim_in * exp_ratio)
        self.has_skip = (dim_in == dim_out and stride == 1) and has_skip
        self.attn_s = attn_s
        inplace = True
        if self.attn_s:
            assert dim_in % dim_head == 0, 'dim should be divisible by num_heads'
            self.dim_head = dim_head
            self.window_size = window_size
            self.num_head = dim_in // dim_head
            self.scale = self.dim_head ** -0.5
            self.attn_pre = attn_pre
            self.qk = ConvNormAct(dim_in, int(dim_in * 2), kernel_size=1, bias=qkv_bias, norm_layer='none',
                                  act_layer='none')
            self.v = ConvNormAct(dim_in, dim_mid, kernel_size=1, groups=self.num_head if v_group else 1, bias=qkv_bias,
                                 norm_layer='none', act_layer=act_layer, inplace=True)
            self.attn_drop = nn.Dropout(attn_drop)
        else:
            if v_proj:
                self.v = ConvNormAct(dim_in, dim_mid, kernel_size=1, bias=qkv_bias, norm_layer='none',
                                     act_layer=act_layer, inplace=True)
            else:
                self.v = nn.Identity()
        # self.W_gate = nn.Parameter(torch.zeros(dim_in, dim_in))
        self.gate_proj = nn.Sequential(
            nn.Conv2d(dim_in, dim_in, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        self.W_gate = nn.Parameter(0.01 * torch.randn(dim_in, dim_in))

    def forward(self, x):
        # shortcut = x
        x = self.norm(x)
        B, C, H, W = x.shape
        if self.attn_s:
            # padding
            if self.window_size <= 0:
                window_size_W, window_size_H = W, H
            else:
                window_size_W, window_size_H = self.window_size, self.window_size
            pad_l, pad_t = 0, 0
            pad_r = (window_size_W - W % window_size_W) % window_size_W
            pad_b = (window_size_H - H % window_size_H) % window_size_H
            x = F.pad(x, (pad_l, pad_r, pad_t, pad_b, 0, 0,))
            n1, n2 = (H + pad_b) // window_size_H, (W + pad_r) // window_size_W
            x = rearrange(x, 'b c (h1 n1) (w1 n2) -> (b n1 n2) c h1 w1', n1=n1, n2=n2).contiguous()
            # attention
            b, c, h, w = x.shape
            qk = self.qk(x)
            qk = rearrange(qk, 'b (qk heads dim_head) h w -> qk b heads (h w) dim_head', qk=2, heads=self.num_head,
                           dim_head=self.dim_head).contiguous()
            q, k = qk[0], qk[1]
            attn_spa = (q @ k.transpose(-2, -1)) * self.scale
            attn_spa = attn_spa.softmax(dim=-1)
            attn_spa = self.attn_drop(attn_spa)
            if self.attn_pre:
                x = rearrange(x, 'b (heads dim_head) h w -> b heads (h w) dim_head', heads=self.num_head).contiguous()
                x_spa = attn_spa @ x
                x_spa = rearrange(x_spa, 'b heads (h w) dim_head -> b (heads dim_head) h w', heads=self.num_head, h=h,
                                  w=w).contiguous()
                gate = torch.sigmoid(torch.einsum('bchw,cd->bdhw', x, self.W_gate))
                x_spa = x_spa * gate

                x_spa = self.v(x_spa)
            else:
                v = self.v(x)
                v = rearrange(v, 'b (heads dim_head) h w -> b heads (h w) dim_head', heads=self.num_head).contiguous()
                gate = torch.sigmoid(self.gate_proj(x))  # [B,C,H,W]
                gate = rearrange(
                    gate,
                    'b (heads dim_head) h w -> b heads (h w) dim_head',
                    heads=self.num_head,
                    dim_head=self.dim_head
                ).contiguous()
                v = v * gate
                x_spa = attn_spa @ v
                x_spa = rearrange(x_spa, 'b heads (h w) dim_head -> b (heads dim_head) h w', heads=self.num_head, h=h,
                                  w=w).contiguous()
            # unpadding
            x = rearrange(x_spa, '(b n1 n2) c h1 w1 -> b c (h1 n1) (w1 n2)', n1=n1, n2=n2).contiguous()
            if pad_r > 0 or pad_b > 0:
                x = x[:, :, :H, :W].contiguous()
        else:
            x = self.v(x)

        return x

class iRMBv20(nn.Module):

    def __init__(self, dim_in, dim_out, norm_in=True, has_skip=True, exp_ratio=1, norm_layer='bn_2d',
                 act_layer='relu', v_proj=True, dw_ks=3, stride=1, dilation=1, se_ratio=0.0, dim_head=8, window_size=7,
                 attn_s=True, qkv_bias=False, attn_drop=0., drop=0., drop_path=0., v_group=False, attn_pre=False):
        # moconv-n dim_head=8   others 16
        super().__init__()
        self.norm = get_norm(norm_layer)(dim_in) if norm_in else nn.Identity()
        dim_mid = int(dim_in * exp_ratio)
        self.has_skip = (dim_in == dim_out and stride == 1) and has_skip
        self.attn_s = attn_s
        inplace = True
        if self.attn_s:
            assert dim_in % dim_head == 0, 'dim should be divisible by num_heads'
            self.dim_head = dim_head
            self.window_size = window_size
            self.num_head = dim_in // dim_head
            self.scale = self.dim_head ** -0.5
            self.attn_pre = attn_pre
            self.qk = ConvNormAct(dim_in, int(dim_in * 2), kernel_size=1, bias=qkv_bias, norm_layer='none',
                                  act_layer='none')
            self.v = ConvNormAct(dim_in, dim_mid, kernel_size=1, groups=self.num_head if v_group else 1, bias=qkv_bias,
                                 norm_layer='none', act_layer=act_layer, inplace=True)
            self.attn_drop = nn.Dropout(attn_drop)
        else:
            if v_proj:
                self.v = ConvNormAct(dim_in, dim_mid, kernel_size=1, bias=qkv_bias, norm_layer='none',
                                     act_layer=act_layer, inplace=True)
            else:
                self.v = nn.Identity()
        # self.W_gate = nn.Parameter(torch.zeros(dim_in, dim_in))
        self.gate_proj = nn.Conv2d(dim_in, dim_in, kernel_size=1, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)
        # self.gate_proj = nn.Sigmoid(self.gate_proj)

    def forward(self, x):
        # shortcut = x
        x = self.norm(x)
        B, C, H, W = x.shape
        if self.attn_s:
            # padding
            if self.window_size <= 0:
                window_size_W, window_size_H = W, H
            else:
                window_size_W, window_size_H = self.window_size, self.window_size
            pad_l, pad_t = 0, 0
            pad_r = (window_size_W - W % window_size_W) % window_size_W
            pad_b = (window_size_H - H % window_size_H) % window_size_H
            x = F.pad(x, (pad_l, pad_r, pad_t, pad_b, 0, 0,))
            n1, n2 = (H + pad_b) // window_size_H, (W + pad_r) // window_size_W
            x = rearrange(x, 'b c (h1 n1) (w1 n2) -> (b n1 n2) c h1 w1', n1=n1, n2=n2).contiguous()
            # attention
            b, c, h, w = x.shape
            qk = self.qk(x)
            qk = rearrange(qk, 'b (qk heads dim_head) h w -> qk b heads (h w) dim_head', qk=2, heads=self.num_head,
                           dim_head=self.dim_head).contiguous()
            q, k = qk[0], qk[1]
            attn_spa = (q @ k.transpose(-2, -1)) * self.scale
            attn_spa = attn_spa.softmax(dim=-1)
            attn_spa = self.attn_drop(attn_spa)
            if self.attn_pre:
                x = rearrange(x, 'b (heads dim_head) h w -> b heads (h w) dim_head', heads=self.num_head).contiguous()
                x_spa = attn_spa @ x
                x_spa = rearrange(x_spa, 'b heads (h w) dim_head -> b (heads dim_head) h w', heads=self.num_head, h=h,
                                  w=w).contiguous()
                gate = torch.sigmoid(torch.einsum('bchw,cd->bdhw', x, self.W_gate))
                x_spa = x_spa * gate

                x_spa = self.v(x_spa)
            else:
                v = self.v(x)
                v = rearrange(v, 'b (heads dim_head) h w -> b heads (h w) dim_head', heads=self.num_head).contiguous()
                gate = torch.sigmoid(self.gate_proj(x) + 1)  # [B,C,H,W]
                gate = rearrange(
                    gate,
                    'b (heads dim_head) h w -> b heads (h w) dim_head',
                    heads=self.num_head,
                    dim_head=self.dim_head
                ).contiguous()
                v = v * gate
                x_spa = attn_spa @ v
                x_spa = rearrange(x_spa, 'b heads (h w) dim_head -> b (heads dim_head) h w', heads=self.num_head, h=h,
                                  w=w).contiguous()
            # unpadding
            x = rearrange(x_spa, '(b n1 n2) c h1 w1 -> b c (h1 n1) (w1 n2)', n1=n1, n2=n2).contiguous()
            if pad_r > 0 or pad_b > 0:
                x = x[:, :, :H, :W].contiguous()
        else:
            x = self.v(x)

        return x

class Glsae(nn.Module):

    def __init__(self, dim_in, dim_out, norm_in=True, has_skip=True, exp_ratio=1, norm_layer='bn_2d',
                 act_layer='relu', v_proj=True, dw_ks=3, stride=1, dilation=1, se_ratio=0.0, dim_head=8, window_size=7,
                 attn_s=True, qkv_bias=False, attn_drop=0., drop=0., drop_path=0., v_group=False, attn_pre=False):
        # moconv-n dim_head=8   others 16
        super().__init__()
        self.norm = get_norm(norm_layer)(dim_in) if norm_in else nn.Identity()
        dim_mid = int(dim_in * exp_ratio)
        self.has_skip = (dim_in == dim_out and stride == 1) and has_skip
        self.attn_s = attn_s
        inplace = True
        if self.attn_s:
            assert dim_in % dim_head == 0, 'dim should be divisible by num_heads'
            self.dim_head = dim_head
            self.window_size = window_size
            self.num_head = dim_in // dim_head
            self.scale = self.dim_head ** -0.5
            self.attn_pre = attn_pre
            self.qk = ConvNormAct(dim_in, int(dim_in * 2), kernel_size=1, bias=qkv_bias, norm_layer='none',
                                  act_layer='none')
            self.v = ConvNormAct(dim_in, dim_mid, kernel_size=1, groups=self.num_head if v_group else 1, bias=qkv_bias,
                                 norm_layer='none', act_layer=act_layer, inplace=True)
            self.attn_drop = nn.Dropout(attn_drop)
        else:
            if v_proj:
                self.v = ConvNormAct(dim_in, dim_mid, kernel_size=1, bias=qkv_bias, norm_layer='none',
                                     act_layer=act_layer, inplace=True)
            else:
                self.v = nn.Identity()
        # self.W_gate = nn.Parameter(torch.zeros(dim_in, dim_in))
        self.gate_proj =  nn.Conv2d(dim_in, dim_in, kernel_size=1, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

    def forward(self, x):
        # shortcut = x
        x = self.norm(x)
        B, C, H, W = x.shape
        if self.attn_s:
            # padding
            if self.window_size <= 0:
                window_size_W, window_size_H = W, H
            else:
                window_size_W, window_size_H = self.window_size, self.window_size
            pad_l, pad_t = 0, 0
            pad_r = (window_size_W - W % window_size_W) % window_size_W
            pad_b = (window_size_H - H % window_size_H) % window_size_H
            x = F.pad(x, (pad_l, pad_r, pad_t, pad_b, 0, 0,))
            n1, n2 = (H + pad_b) // window_size_H, (W + pad_r) // window_size_W
            x = rearrange(x, 'b c (h1 n1) (w1 n2) -> (b n1 n2) c h1 w1', n1=n1, n2=n2).contiguous()
            # attention
            b, c, h, w = x.shape
            qk = self.qk(x)
            qk = rearrange(qk, 'b (qk heads dim_head) h w -> qk b heads (h w) dim_head', qk=2, heads=self.num_head,
                           dim_head=self.dim_head).contiguous()
            q, k = qk[0], qk[1]
            attn_spa = (q @ k.transpose(-2, -1)) * self.scale
            attn_spa = attn_spa.softmax(dim=-1)
            attn_spa = self.attn_drop(attn_spa)
            if self.attn_pre:
                x = rearrange(x, 'b (heads dim_head) h w -> b heads (h w) dim_head', heads=self.num_head).contiguous()
                x_spa = attn_spa @ x
                x_spa = rearrange(x_spa, 'b heads (h w) dim_head -> b (heads dim_head) h w', heads=self.num_head, h=h,
                                  w=w).contiguous()
                gate = torch.sigmoid(torch.einsum('bchw,cd->bdhw', x, self.W_gate))
                x_spa = x_spa * gate

                x_spa = self.v(x_spa)
            else:
                v = self.v(x)
                v = rearrange(v, 'b (heads dim_head) h w -> b heads (h w) dim_head', heads=self.num_head).contiguous()
                x_spa = attn_spa @ v

                gate = torch.sigmoid(self.gate_proj(x) + 1)  # [B,C,H,W]
                gate = rearrange(
                    gate,
                    'b (heads dim_head) h w -> b heads (h w) dim_head',
                    heads=self.num_head,
                    dim_head=self.dim_head
                ).contiguous()
                x_spa = x_spa * gate

                x_spa = rearrange(x_spa, 'b heads (h w) dim_head -> b (heads dim_head) h w', heads=self.num_head, h=h,
                                  w=w).contiguous()
            # unpadding
            x = rearrange(x_spa, '(b n1 n2) c h1 w1 -> b c (h1 n1) (w1 n2)', n1=n1, n2=n2).contiguous()
            if pad_r > 0 or pad_b > 0:
                x = x[:, :, :H, :W].contiguous()
        else:
            x = self.v(x)

        return x

def make_divisible(
    v: Union[float, int],
    divisor: Optional[int] = 8,
    min_value: Optional[Union[float, int]] = None,
) -> Union[float, int]:
    """
    This function is taken from the original tf repo.
    It ensures that all layers have a channel number that is divisible by 8
    It can be seen here:
    https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/mobilenet.py
    :param v:
    :param divisor:
    :param min_value:
    :return:
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v

class ConvLayer(nn.Module):
    """
    Applies a 2D convolution over an input

    Args:
        in_channels (int): :math:`C_{in}` from an expected input of size :math:`(N, C_{in}, H_{in}, W_{in})`
        out_channels (int): :math:`C_{out}` from an expected output of size :math:`(N, C_{out}, H_{out}, W_{out})`
        kernel_size (Union[int, Tuple[int, int]]): Kernel size for convolution.
        stride (Union[int, Tuple[int, int]]): Stride for convolution. Default: 1
        groups (Optional[int]): Number of groups in convolution. Default: 1
        bias (Optional[bool]): Use bias. Default: ``False``
        use_norm (Optional[bool]): Use normalization layer after convolution. Default: ``True``
        use_act (Optional[bool]): Use activation layer after convolution (or convolution and normalization).
                                Default: ``True``

    Shape:
        - Input: :math:`(N, C_{in}, H_{in}, W_{in})`
        - Output: :math:`(N, C_{out}, H_{out}, W_{out})`

    .. note::
        For depth-wise convolution, `groups=C_{in}=C_{out}`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Optional[Union[int, Tuple[int, int]]] = 1,
        groups: Optional[int] = 1,
        bias: Optional[bool] = False,
        use_norm: Optional[bool] = True,
        use_act: Optional[bool] = True,
    ) -> None:
        super().__init__()

        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)

        if isinstance(stride, int):
            stride = (stride, stride)

        assert isinstance(kernel_size, Tuple)
        assert isinstance(stride, Tuple)

        padding = (
            int((kernel_size[0] - 1) / 2),
            int((kernel_size[1] - 1) / 2),
        )

        block = nn.Sequential()

        conv_layer = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
            padding=padding,
            bias=bias
        )

        block.add_module(name="conv", module=conv_layer)

        if use_norm:
            norm_layer = nn.BatchNorm2d(num_features=out_channels, momentum=0.1)
            block.add_module(name="norm", module=norm_layer)

        if use_act:
            act_layer = nn.SiLU()
            block.add_module(name="act", module=act_layer)

        self.block = block

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)

class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape), requires_grad=True)
        self.bias = nn.Parameter(torch.zeros(normalized_shape), requires_grad=True)
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise ValueError(f"not support data format '{self.data_format}'")
        self.normalized_shape = (normalized_shape,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            # [batch_size, channels, height, width]
            mean = x.mean(1, keepdim=True)
            var = (x - mean).pow(2).mean(1, keepdim=True)
            x = (x - mean) / torch.sqrt(var + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x
class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class InvertedResidual(nn.Module):
    """
    This class implements the inverted residual block, as described in `MobileNetv2 <https://arxiv.org/abs/1801.04381>`_ paper

    Args:
        in_channels (int): :math:`C_{in}` from an expected input of size :math:`(N, C_{in}, H_{in}, W_{in})`
        out_channels (int): :math:`C_{out}` from an expected output of size :math:`(N, C_{out}, H_{out}, W_{out)`
        stride (int): Use convolutions with a stride. Default: 1
        expand_ratio (Union[int, float]): Expand the input channels by this factor in depth-wise conv
        skip_connection (Optional[bool]): Use skip-connection. Default: True

    Shape:
        - Input: :math:`(N, C_{in}, H_{in}, W_{in})`
        - Output: :math:`(N, C_{out}, H_{out}, W_{out})`

    .. note::
        If `in_channels =! out_channels` and `stride > 1`, we set `skip_connection=False`

    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        expand_ratio: Union[int, float],
        skip_connection: Optional[bool] = True,
    ) -> None:
        assert stride in [1, 2]
        hidden_dim = make_divisible(int(round(in_channels * expand_ratio)), 8)

        super().__init__()

        block = nn.Sequential()
        if expand_ratio != 1:
            block.add_module(
                name="exp_1x1",
                module=ConvLayer(
                    in_channels=in_channels,
                    out_channels=hidden_dim,
                    kernel_size=1
                ),
            )

        block.add_module(
            name="conv_3x3",
            module=ConvLayer(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                stride=stride,
                kernel_size=3,
                groups=hidden_dim
            ),
        )

        block.add_module(
            name="red_1x1",
            module=ConvLayer(
                in_channels=hidden_dim,
                out_channels=out_channels,
                kernel_size=1,
                use_act=False,
                use_norm=True,
            ),
        )

        self.block = block
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.exp = expand_ratio
        self.stride = stride
        self.use_res_connect = (
            self.stride == 1 and in_channels == out_channels and skip_connection
        )

    def forward(self, x: Tensor, *args, **kwargs) -> Tensor:
        if self.use_res_connect:
            return x + self.block(x)
        else:
            return self.block(x)


# iRMB

import torch.nn.functional as F
from einops import rearrange, reduce
def get_norm(norm_layer='in_1d'):
	eps = 1e-6
	norm_dict = {
		'none': nn.Identity,
		# 'in_1d': partial(nn.InstanceNorm1d, eps=eps),
		'in_2d': partial(nn.InstanceNorm2d, eps=eps),
		# 'in_3d': partial(nn.InstanceNorm3d, eps=eps),
		# 'bn_1d': partial(nn.BatchNorm1d, eps=eps),
		'bn_2d': partial(nn.BatchNorm2d, eps=eps),
		# 'bn_2d': partial(nn.SyncBatchNorm, eps=eps),
		# 'bn_3d': partial(nn.BatchNorm3d, eps=eps),
		'gn': partial(nn.GroupNorm, eps=eps),
		'ln_1d': partial(nn.LayerNorm, eps=eps),
		# 'ln_2d': partial(LayerNorm2d, eps=eps),
        'ln_2d': partial(LayerNorm, eps=eps),
	}
	return norm_dict[norm_layer]
#


def get_act(act_layer='relu'):
	act_dict = {
		'none': nn.Identity,
		'sigmoid': h_sigmoid,
		'relu': nn.ReLU,
		'silu': nn.SiLU
	}
	return act_dict[act_layer]


class NonLocalBlock(nn.Module):
    def __init__(self, in_channels, inter_channels=None):
        super(NonLocalBlock, self).__init__()
        self.in_channels = in_channels
        self.inter_channels = inter_channels or in_channels // 2

        # 定义 g、theta、phi、out 四个卷积层
        self.g = nn.Conv2d(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)
        self.theta = nn.Conv2d(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)
        self.phi = nn.Conv2d(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)
        self.out = nn.Conv2d(in_channels=self.inter_channels, out_channels=self.in_channels, kernel_size=1, stride=1, padding=0)

        # 定义 softmax 层，用于将 f_ij 进行归一化
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch_size = x.size(0)

        # 计算 g(x)
        g_x = self.g(x).view(batch_size, self.inter_channels, -1)
        g_x = g_x.permute(0, 2, 1)

        # 计算 theta(x)
        theta_x = self.theta(x).view(batch_size, self.inter_channels, -1)
        theta_x = theta_x.permute(0, 2, 1)

        # 计算 phi(x)
        phi_x = self.phi(x).view(batch_size, self.inter_channels, -1)

        # 计算 f_ij
        f = torch.matmul(theta_x, phi_x)

        # 对 f_ij 进行归一化
        f_div_C = self.softmax(f)

        # 计算 y_i
        y = torch.matmul(f_div_C, g_x)
        y = y.permute(0, 2, 1).contiguous()
        y = y.view(batch_size, self.inter_channels, *x.size()[2:])

        # 计算 z_i
        y = self.out(y)
        z = y + x

        return z

class SE(nn.Module):
    def __init__(self,channel, ratio=1):
        super(SE,self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel * ratio, bias=False),
            h_swish(),
            nn.Linear(channel * ratio, channel, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y  = self.fc(y).view(b, c, 1, 1)
        return  x * y

# from cvnets.modules.transformer import LinearAttnFFN, TransformerEncoder
# from cvnets.modules import MobileViTBlockv2 as Block
# from cvnets.models.classification.config.mobilevit_v2 import get_configuration
# from cvnets.models.classification.base_image_encoder import BaseImageEncoder
# import argparse
class MLP(nn.Module):
    def __init__(self,in_featrues, ratio=4, act=nn.GELU):
        super().__init__()
        hidden_featrues = in_featrues * ratio
        self.fc1 = nn.Conv2d(in_featrues,hidden_featrues, 1, bias=False)
        self.act = act()
        self.fc2 = nn.Conv2d(hidden_featrues, in_featrues, 1, bias=False)
    def forward(self,x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x

class CA_atten(nn.Module):
    def __init__(self, inp, ratio=16):
        super(CA_atten, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // ratio)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, groups=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.conv2 = nn.Conv2d(mip, inp, kernel_size=1, stride=1, groups=1, padding=0)
        self.conv3 = nn.Conv2d(mip, inp, kernel_size=1, stride=1, groups=1, padding=0)
        self.relu = h_swish()

    def forward(self, x):
        identity = x
        n,c,h,w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.relu(y)
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        x_h = self.conv2(x_h).sigmoid()
        x_w = self.conv3(x_w).sigmoid()
        x_h = x_h.expand(-1, -1, h, w)
        x_w = x_w.expand(-1, -1, h, w)

        y = identity * x_w * x_h

        return y

class ECA(nn.Module):
    def __init__(self, channel, b=1, gamma=2):
        super(ECA, self).__init__()
        ks = int(abs((math.log(channel,2) + b) / gamma)) +2
        ks = ks if ks % 2 else ks + 1
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=ks, padding=ks //2, bias = False)
        self.sg = nn.Sigmoid()
    def forward(self, x):
        b, c, h, w = x.size()
        y = self.avg(x).view([b, 1, c])
        y = self.conv(y)
        y = self.sg(y).view([b, c, 1, 1])
        return x * y

class h_swish(nn.Module):
    def forward(self, x):
        return x * torch.relu6(x + 3) / 6

class GSA(nn.Module):
    def __init__(self, inp, ratio=16):
        super(GSA, self).__init__()
        # 保持你原来的两个方向的 pooling
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // ratio)

        # 保持原来卷积、组卷积结构（因此参数和 FLOPs 保持）
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=7, stride=1, groups=mip, padding=3)
        self.bn1 = nn.BatchNorm2d(mip)
        self.conv2 = nn.Conv2d(mip, inp, kernel_size=7, stride=1, groups=mip, padding=3)
        self.conv3 = nn.Conv2d(mip, inp, kernel_size=7, stride=1, groups=mip, padding=3)

        self.relu = h_swish()

        # 为了数值稳定和训练稳定，不额外增加 BN/param
        # 注意：未新增卷积/批归一化（因此参数不变）

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()

        # 分别聚合行/列信息
        x_h = self.pool_h(x)           # (N, C, H, 1)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)  # (N, C, W, 1) -> permute 为与 x_h 对齐

        # 串接 -> 卷积降维
        y = torch.cat([x_h, x_w], dim=2)  # 在“高度”方向串接
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.relu(y)

        # 分割回原始形状
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)  # 恢复 (N,C,1,W) -> (N,C,W,1) -> permute -> (N,C,1,W) 再变回 (N,C,1,W)?

        # 注意：conv2/conv3 保持不变
        x_h = self.conv2(x_h)  # (N, C, H, 1) -> (N, C, H, 1)
        x_w = self.conv3(x_w)  # (N, C, 1, W)

        # 关键改动 —— 在 sigmoid 前先做一次非线性，并做 multiplicative + additive 融合
        # 这样不会新增可学习参数，仅增加逐元素运算
        x_h_nl = self.relu(x_h)    # 强化非线性表达
        x_w_nl = self.relu(x_w)

        # 融合策略：用乘积项增强交互，同时保留加法项的稳定性
        # attn = sigmoid( x_h + x_w + x_h * x_w )
        # 这个表达比单独 sigmoid(x_h) * sigmoid(x_w) 表达力更强（无新参数）
        fused = x_h_nl + x_w_nl + (x_h_nl * x_w_nl)

        gate = torch.sigmoid(fused)

        # broadcast 回原图空间并加以缩放
        gate_h = gate.expand(-1, -1, h, w)
        # 这里 gate 已同时包含行列信息（因为 fused 是拼接后分割回来的），直接用一个 gate 即可
        out = identity * gate_h

        return out

class CA2(nn.Module):
    """
    保证：
      - 不增加可学习参数（conv1/conv2/conv3 和 bn1 与原始 CA 完全相同）
      - 不增加任何新的卷积/线性/BN 等运算（因此卷积 FLOPs 不变）
      - 只使用极低成本的 element-wise 操作（sigmoid/add/mul/expand/etc.）
    改进点：
      - 使用概率论式的 union gate: p = a_h + a_w - a_h * a_w （比单独相乘或相乘后 sigmoid 更鲁棒）
      - 使用 inplace-friendly 操作并保留原始 identity 路径
    """
    def __init__(self, inp, ratio=16):
        super(CA2, self).__init__()
        # pooling 保持不变
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        # 和你原来一致的瓶颈通道数
        mip = max(8, inp // ratio)

        # 保持原来卷积（group convs）与 BN —— 不变的可学习参数
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=7, stride=1, groups=mip, padding=3)
        self.bn1 = nn.BatchNorm2d(mip)
        self.conv2 = nn.Conv2d(mip, inp, kernel_size=7, stride=1, groups=mip, padding=3)
        self.conv3 = nn.Conv2d(mip, inp, kernel_size=7, stride=1, groups=mip, padding=3)

        self.act = h_swish()

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()

        # 行/列聚合，与原实现一致
        x_h = self.pool_h(x)                          # (N, C, H, 1)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)      # (N, C, W, 1) -> permute 对齐拼接维度

        # 串接降维：conv1/BN/act（未改变参数）
        y = torch.cat([x_h, x_w], dim=2)              # 在 height 维度上拼接 (N, C, H+W, 1)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        # 分割回行/列张量
        x_h, x_w = torch.split(y, [h, w], dim=2)      # x_h: (N,C,H,1)  x_w: (N,C,W,1)
        x_w = x_w.permute(0, 1, 3, 2)                 # 回到 (N,C,1,W)

        # 使用原 conv2/conv3（不新增参数/卷积）
        x_h = self.conv2(x_h)                         # (N,C,H,1)
        x_w = self.conv3(x_w)                         # (N,C,1,W)

        # ---- 关键：只用 element-wise 操作改进融合 ----
        # 1) 先得到两个方向的激活概率（与原始做法类似）
        a_h = torch.sigmoid(x_h)    # (N,C,H,1)
        a_w = torch.sigmoid(x_w)    # (N,C,1,W)

        # 2) 将它们合成为一个联合门（概率联合：p(A or B) = pA + pB - pA*pB）
        #    这种方式在两者互补时能保留更多响应，比单纯相乘稳定。
        #    注意：这里只做逐元素运算（无可学习参数）。
        # 为了广播到 (H,W) 空间，先扩展 a_h / a_w
        a_h_exp = a_h.expand(-1, -1, h, w)   # (N,C,H,W)
        a_w_exp = a_w.expand(-1, -1, h, w)   # (N,C,H,W)

        # 联合 gate（逐元素）
        gate = a_h_exp + a_w_exp - a_h_exp * a_w_exp
        # gate 已落在 (0,1) 范围（因为 a_h,a_w 在 (0,1)）
        # 最后直接对 identity 做缩放（保持原始尺度）
        out = identity * gate

        return out

class CA(nn.Module):
    def __init__(self, inp, ratio=16):
        super(CA, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // ratio)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=7, stride=1, groups=mip, padding=3)
        self.bn1 = nn.BatchNorm2d(mip)
        self.conv2 = nn.Conv2d(mip, inp, kernel_size=7, stride=1, groups=mip, padding=3)
        self.conv3 = nn.Conv2d(mip, inp, kernel_size=7, stride=1, groups=mip, padding=3)
        self.relu = h_swish()

    def forward(self, x):
        identity = x
        n,c,h,w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.relu(y)
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        x_h = self.conv2(x_h).sigmoid()
        x_w = self.conv3(x_w).sigmoid()
        x_h = x_h.expand(-1, -1, h, w)
        x_w = x_w.expand(-1, -1, h, w)

        y = identity * x_w * x_h

        return y
class h_sigmoid(nn.Module):
    def __init__(self,inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)
    def forward(self, x):
        return self.relu(x + 3)/6
class h_swish(nn.Module):
    def __init__(self,inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)
    def forward(self, x):
        return x * self.sigmoid(x)

        
class ASA(nn.Module):
    def __init__(self,  channel, ks=7):
        super(ASA, self).__init__()
        p = ks // 2
        self.conv = nn.Conv1d(channel, channel, kernel_size=ks, padding=p, groups=channel//8, bias=False)
        # self.gn = nn.GroupNorm(min(channel // 2, 16), channel)
        self.bn = nn.BatchNorm1d(channel)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        x_h = torch.mean(x, dim=3, keepdim=True).view(b, c, h)
        x_w = torch.mean(x, dim=2, keepdim=True).view(b, c, w)

        # x_h = self.sig(self.gn(self.conv(x_h))).view(b, c, h, 1)
        # x_w = self.sig(self.gn(self.conv(x_w))).view(b, c, 1, w)
        x_h = self.sig(self.bn(self.conv(x_h))).view(b, c, h, 1)
        x_w = self.sig(self.bn(self.conv(x_w))).view(b, c, 1, w)
        out = x_h * x_w

        return out
class CRA(nn.Module):
    def __init__(self, channel, b=1, gamma=2):
        super(CRA, self).__init__()
        ks = int(abs((math.log(channel,2) + b) / gamma)) +2
        ks = ks if ks % 2 else ks + 1
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=ks, padding=ks //2, bias = False)
        self.sg = nn.Sigmoid()
    def forward(self, x):
        b, c, h, w = x.size()
        y = self.avg(x).view([b, 1, c])
        y = self.conv(y)
        y = self.sg(y).view([b, c, 1, 1])
        return y
        
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # 利用1x1卷积代替全连接
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class cbam(nn.Module):
    def __init__(self, channel, ratio=32, kernel_size=7):
        super(cbam, self).__init__()
        self.channelattention = ChannelAttention(channel, ratio=ratio)
        self.spatialattention = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x):
        x = x * self.channelattention(x)
        x = x * self.spatialattention(x)

        return x
class ELA(nn.Module):
    def __init__(self,  channel, ks=7):
        super(ELA, self).__init__()
        p = ks // 2
        self.conv = nn.Conv1d(channel, channel, kernel_size=ks, padding=p, groups=channel, bias=False)
        # self.gn = nn.GroupNorm(min(channel // 2, 16), channel)
        self.bn = nn.BatchNorm1d(channel)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        x_h = torch.mean(x, dim=3, keepdim=True).view(b, c, h)
        x_w = torch.mean(x, dim=2, keepdim=True).view(b, c, w)

        # x_h = self.sig(self.gn(self.conv(x_h))).view(b, c, h, 1)
        # x_w = self.sig(self.gn(self.conv(x_w))).view(b, c, 1, w)
        x_h = self.sig(self.bn(self.conv(x_h))).view(b, c, h, 1)
        x_w = self.sig(self.bn(self.conv(x_w))).view(b, c, 1, w)
        out = x * x_h * x_w

        return out

# for H-GPEv2
# ---------- 更健壮的 LayerNorm（支持 channels_first/last） ----------
class LayerNorm2(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        self.bias = nn.Parameter(torch.zeros(self.normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise ValueError(f"not support data format '{self.data_format}'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        else:
            # channels_first: [B, C, H, W]
            b, c = x.shape[:2]
            # compute mean/var over (H,W)
            mean = x.mean(dim=[2, 3], keepdim=True)
            var = ((x - mean) ** 2).mean(dim=[2, 3], keepdim=True)
            x_norm = (x - mean) / torch.sqrt(var + self.eps)
            # reshape weight/bias to [C,1,1]
            w = self.weight.view(1, c, 1, 1)
            b_ = self.bias.view(1, c, 1, 1)
            return x_norm * w + b_

# ---------- 更稳健的 GIG（Global Insight Generator） ----------
import torch
import torch.nn as nn
import torch.nn.functional as F

class GIG(nn.Module):
    """
    更稳健的 GIG（Global Insight Generator）
    修正点：
    - 不再尝试直接 concat x_h (B,C,H,1) 与 x_w (B,C,1,W)；
      而是把它们池化为 [B,C,1,1] 再合并，避免尺寸不匹配；
    - 返回 gating (channel-wise [B,C,1,1]) 与 context token [B,K]。
    """
    def __init__(self, inp, reduction=16, min_channels=8):
        super(GIG, self).__init__()
        self.inp = inp
        mid = max(min_channels, inp // reduction)

        # bottleneck: pw -> dw -> pw
        self.pw1 = nn.Conv2d(inp, mid, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        # depthwise (large kernel) on small spatial (we will feed 1x1 to it safely)
        self.dw = nn.Conv2d(mid, mid, kernel_size=7, padding=3, groups=mid, bias=False)
        self.bn2 = nn.BatchNorm2d(mid)
        self.act = nn.Hardswish(inplace=True)

        # two separate pointwise heads
        self.pw_chan = nn.Conv2d(mid, inp, kernel_size=1, bias=True)  # channel gating
        self.pw_spat = nn.Conv2d(mid, inp, kernel_size=1, bias=True)  # optional spatial gating

        # context token: global pooled low-dim vector
        self.context_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(inp, max(8, inp // 8), kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Flatten(1)
        )

    def forward(self, x):
        """
        x: [B, C, H, W]
        returns:
            gating: [B, C, 1, 1]  (channel-wise gate, sigmoid)
            context: [B, K]      (global context token)
        """

        # safe directional pooling -> reduce to [B,C,1,1]
        # x_h: mean over width -> [B, C, H, 1] -> mean over H -> [B,C,1,1]
        x_h = x.mean(dim=3, keepdim=True).mean(dim=2, keepdim=True)  # [B, C, 1, 1]
        # x_w: mean over height -> [B, C, 1, W] -> mean over W -> [B,C,1,1]
        x_w = x.mean(dim=2, keepdim=True).mean(dim=3, keepdim=True)  # [B, C, 1, 1]

        # combine directional summaries (这里用平均，也可以用 sum 或 concat+pw)
        x_summary = 0.5 * (x_h + x_w)  # [B, C, 1, 1]

        # light bottleneck on the 1x1 summary
        y = self.pw1(x_summary)   # [B, mid, 1, 1]
        y = self.bn1(y)
        y = self.act(y)
        # depthwise conv on 1x1 is effectively per-channel MLP,仍然保持接口
        y = self.dw(y)
        y = self.bn2(y)
        y = self.act(y)

        # gating heads
        chan_g = torch.sigmoid(self.pw_chan(y))  # [B, C, 1, 1]
        spat_g = torch.sigmoid(self.pw_spat(y))  # [B, C, 1, 1] (optional use)

        gating = chan_g
        context = self.context_proj(x)  # [B, K]

        return gating, context


# ---------- 更鲁棒的 ASA（方向敏感的 strip conv with group-safe） ----------
class ASA(nn.Module):
    def __init__(self, channel, ks=7, group_div=8):
        super(ASA, self).__init__()
        p = ks // 2
        # make groups safe: choose groups = min(max(1, channel//group_div), channel)
        groups = min(max(1, channel // group_div), channel)
        # but Conv1d requires in_channels % groups == 0, set groups to gcd(channel, groups)
        from math import gcd
        groups = gcd(channel, groups)
        self.conv = nn.Conv1d(channel, channel, kernel_size=ks, padding=p, groups=groups, bias=False)
        # GroupNorm: num_groups should divide channel
        gn_groups = min(16, channel)
        # find divisor of channel not exceeding gn_groups
        def find_divisor_leq(n, maxg):
            for g in range(min(maxg, n), 0, -1):
                if n % g == 0:
                    return g
            return 1
        gn_g = find_divisor_leq(channel, gn_groups)
        self.gn = nn.GroupNorm(gn_g, channel)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        # strip pooling
        x_h = x.mean(dim=3, keepdim=True).view(b, c, h)  # [B, C, H]
        x_w = x.mean(dim=2, keepdim=True).view(b, c, w)  # [B, C, W]

        x_h = self.conv(x_h)  # Conv1d across H
        x_h = self.gn(x_h.view(b, c, h, 1)).view(b, c, h, 1)
        x_h = self.sig(x_h)

        x_w = self.conv(x_w)
        x_w = self.gn(x_w.view(b, c, 1, w)).view(b, c, 1, w)
        x_w = self.sig(x_w)

        out = x_h * x_w
        return out

# ---------- 更稳健的 CRA（通道加权，自适应 kernel） ----------
class CRA(nn.Module):
    def __init__(self, channel, b=1, gamma=2, min_ks=3, max_ks=31):
        super(CRA, self).__init__()
        # compute ks and clamp to odd within [min_ks, max_ks]
        ks = int(abs((math.log(max(channel, 2), 2) + b) / gamma)) + 1
        if ks % 2 == 0:
            ks += 1
        ks = max(min_ks, min(ks, max_ks))
        self.avg = nn.AdaptiveAvgPool2d(1)
        # Use 1D conv over channel dimension: input shape will be [B, 1, C]
        self.conv = nn.Conv1d(1, 1, kernel_size=ks, padding=ks // 2, bias=False)
        self.sg = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        y = self.avg(x).view([b, 1, c])   # [B, 1, C]
        y = self.conv(y)                  # [B, 1, C]
        y = self.sg(y).view([b, c, 1, 1])
        return y

def get_norm(norm_layer):
    # simple mapper for common names; adapt if你用自定义norm
    if norm_layer == 'bn_2d':
        return lambda c: nn.BatchNorm2d(c)
    elif norm_layer == 'none':
        return lambda c: nn.Identity()
    else:
        return lambda c: nn.BatchNorm2d(c)



class LSAEv2_improved(nn.Module):
    """
    Improved LSAEv2 with small-cost accuracy/stability enhancements:
      - q/k L2-normalize (no params)
      - optional relative position bias per head (tiny params)
      - optional v depthwise conv for local fusion (tiny params & FLOPs)
      - LayerScale on attention output (tiny params)
      - SE-style channel gate used to fuse local & attn paths (no extra params)
    Configuration tuned to keep params/FLOPs low while improving performance.
    """
    def __init__(self, dim_in, dim_out, norm_in=True, has_skip=True,
                 exp_ratio=0.5, norm_layer='bn_2d', act_layer='h_swish',
                 dw_ks=3, stride=1, window_size=7, dim_head=16, qkv_bias=False,
                 attn_drop=0., drop=0., v_group=False, attn_pre=False,
                 use_rel_pos=True, use_v_dw=True, layer_scale_init=1e-5):
        super().__init__()
        self.norm = get_norm(norm_layer)(dim_in) if norm_in else nn.Identity()
        self.has_skip = (dim_in == dim_out and stride == 1) and has_skip
        self.dim_in = dim_in
        self.dim_out = dim_out

        dim_mid = max(1, int(dim_in * exp_ratio))
        self.attn_s = True if window_size and window_size > 0 else False
        self.window_size = window_size
        self.act = h_swish() if act_layer == 'h_swish' else nn.ReLU(inplace=True)

        # local path: pw_reduce -> dw -> pw_expand (grouped)
        self.pw_reduce = nn.Conv2d(dim_in, dim_mid, kernel_size=1, bias=qkv_bias)
        self.dw = nn.Conv2d(dim_mid, dim_mid, kernel_size=dw_ks, padding=dw_ks//2,
                            groups=dim_mid, bias=False)
        g = max(1, dim_mid // 8)
        self.pw_expand = nn.Conv2d(dim_mid, dim_out, kernel_size=1, groups=g, bias=qkv_bias)

        # small SE-style global context (used for intelligent fusion)
        se_mid = max(1, dim_in // 8)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.se_reduce = nn.Conv2d(dim_in, se_mid, 1, bias=True)
        self.se_expand = nn.Conv2d(se_mid, dim_out, 1, bias=True)
        self.se_act = self.act

        # attention branch setup
        if self.attn_s:
            self.dim_head = dim_head
            self.num_head = max(1, dim_in // self.dim_head)
            self.scale = (dim_head ** -0.5)

            # reduce heads to save FLOPs (same idea as before)
            self.reduce_attn_factor = 2
            self.attn_heads_eff = max(1, self.num_head // self.reduce_attn_factor)

            # qk projection
            self.qk = nn.Conv2d(dim_in, self.attn_heads_eff * self.dim_head * 2, kernel_size=1, bias=qkv_bias)

            # v projection yields attn_out_ch channels
            self.attn_out_ch = self.attn_heads_eff * self.dim_head
            self.v = nn.Conv2d(dim_in, self.attn_out_ch, kernel_size=1, bias=qkv_bias)

            # optional v depthwise conv to inject local context into v (cheap)
            self.use_v_dw = use_v_dw
            if self.use_v_dw:
                # depthwise conv per-channel on v output
                self.v_dw = nn.Conv2d(self.attn_out_ch, self.attn_out_ch, kernel_size=3, padding=1,
                                      groups=self.attn_out_ch, bias=True)
                self.v_dw_act = nn.GELU()
            else:
                self.v_dw = nn.Identity()
                self.v_dw_act = nn.Identity()

            # relative position bias (tiny params) per head
            self.use_rel_pos = use_rel_pos
            if self.use_rel_pos and self.window_size > 0:
                M = self.window_size * self.window_size
                # keep rel_pos shape (heads_eff, M, M)
                self.rel_pos_bias = nn.Parameter(torch.zeros(self.attn_heads_eff, M, M))
                nn.init.trunc_normal_(self.rel_pos_bias, std=0.02)
            else:
                self.rel_pos_bias = None

            self.attn_dropout = nn.Dropout(attn_drop) if attn_drop > 0. else nn.Identity()

            # tiny LayerScale on attention output (per-channel attn_out_ch)
            self.layer_scale = None
            if layer_scale_init is not None and layer_scale_init > 0:
                self.layer_scale = nn.Parameter(layer_scale_init * torch.ones((1, self.attn_out_ch, 1, 1)))
            else:
                self.layer_scale = None

            # attn_proj: map attn_out_ch -> dim_out if mismatched (only small 1x1 conv)
            if self.attn_out_ch != dim_out:
                self.attn_proj = nn.Conv2d(self.attn_out_ch, dim_out, kernel_size=1, bias=True)
            else:
                self.attn_proj = None

        else:
            # non-attn branch (keep v similar)
            self.v = nn.Conv2d(dim_in, dim_mid, kernel_size=1, bias=qkv_bias)
            self.v_dw = nn.Identity()
            self.v_dw_act = nn.Identity()
            self.rel_pos_bias = None
            self.layer_scale = None
            self.attn_proj = None

    def forward(self, xin):
        identity = xin
        x = self.norm(xin)
        B, C, H, W = x.shape

        # local conv path
        u = self.pw_reduce(x)
        u = self.act(u)
        u = self.dw(u)
        u = self.act(u)
        out_local = self.pw_expand(u)  # (B, dim_out, H, W)

        # global gate (SE-style) used for fusion
        g = self.global_pool(x)
        g = self.se_act(self.se_reduce(g))
        g = torch.sigmoid(self.se_expand(g))  # (B, dim_out,1,1)

        # attention path
        if self.attn_s:
            ws = self.window_size
            pad_r = (ws - W % ws) % ws
            pad_b = (ws - H % ws) % ws
            if pad_r != 0 or pad_b != 0:
                x_pad = F.pad(x, (0, pad_r, 0, pad_b))
            else:
                x_pad = x
            Hp, Wp = x_pad.shape[2], x_pad.shape[3]
            n_h = Hp // ws
            n_w = Wp // ws
            x_win = rearrange(x_pad, 'b c (nh h) (nw w) -> (b nh nw) c h w', nh=n_h, nw=n_w)
            b1, c1, h1, w1 = x_win.shape

            # qk projection
            qk = self.qk(x_win)
            qk = rearrange(qk, 'b (two heads dh) h w -> two b heads (h w) dh',
                           two=2, heads=self.attn_heads_eff, dh=self.dim_head)
            q, k = qk[0], qk[1]
            # L2-normalize q,k for stable attention
            q = F.normalize(q, p=2, dim=-1)
            k = F.normalize(k, p=2, dim=-1)

            attn = (q @ k.transpose(-2, -1)) * (self.dim_head ** -0.5)  # (b, heads_eff, HW, HW)
            # add rel pos bias if present
            if self.rel_pos_bias is not None:
                M = h1 * w1
                # rel_pos_bias: (heads_eff, M, M) -> expand to (1, heads_eff, M, M)
                attn = attn + self.rel_pos_bias.unsqueeze(0)
            attn = attn.softmax(dim=-1)
            attn = self.attn_dropout(attn)

            # v projection + optional depthwise local fusion
            v = self.v(x_win)  # (b, attn_out_ch, h, w)
            if not isinstance(self.v_dw, nn.Identity):
                v = self.v_dw_act(self.v_dw(v))

            v = rearrange(v, 'b (heads dh) h w -> b heads (h w) dh',
                          heads=self.attn_heads_eff, dh=self.dim_head)
            x_spa = attn @ v  # (b, heads_eff, HW, dimh)
            x_spa = rearrange(x_spa, 'b heads (h w) dimh -> b (heads dimh) h w', h=h1, w=w1)

            # optional LayerScale on attention output (small param vector)
            if self.layer_scale is not None:
                # layer_scale shape matches attn_out_ch
                # need to expand or reshape if x_spa channels == attn_out_ch
                x_spa = x_spa * self.layer_scale

            # unfold windows back to image
            x_attn = rearrange(x_spa, '(b nh nw) c h w -> b c (h nh) (w nw)', nh=n_h, nw=n_w)
            if pad_r != 0 or pad_b != 0:
                x_attn = x_attn[:, :, :H, :W]

            # map to dim_out if needed (small 1x1)
            if self.attn_proj is not None:
                x_attn = self.attn_proj(x_attn)  # (B, dim_out, H, W)
        else:
            x_attn = 0

        # ---- smart fusion via global gate g ----
        # out_local * g + x_attn * (1 - g)  (element-wise; g broadcast)
        if self.attn_s:
            out = out_local * g + x_attn * (1.0 - g)
        else:
            out = out_local * g

        # residual
        if self.has_skip:
            return identity + out
        else:
            return out


class LSAEv2(nn.Module):
    """
    修正版 LSAEv2：确保 attention 分支输出通道与 out_local/dim_out 匹配
    - 若 attention 输出通道 != dim_out，则使用一个小的 1x1 proj self.attn_proj 将其映射到 dim_out
    - 保持其余逻辑不变（最小改动以修复 shape mismatch）
    """
    def __init__(self, dim_in, dim_out, norm_in=True, has_skip=True, exp_ratio=0.5,
                 norm_layer='bn_2d', act_layer='h_swish', v_proj=True,
                 dw_ks=5, stride=1, window_size=7, dim_head=16, qkv_bias=False,
                 attn_drop=0., drop=0., v_group=False, attn_pre=False):
        super().__init__()
        self.norm = get_norm(norm_layer)(dim_in) if norm_in else nn.Identity()
        self.has_skip = (dim_in == dim_out and stride == 1) and has_skip
        self.dim_in = dim_in
        self.dim_out = dim_out

        dim_mid = max(1, int(dim_in * exp_ratio))
        self.attn_s = True if window_size and window_size > 0 else False
        self.window_size = window_size
        self.act = h_swish() if act_layer == 'h_swish' else nn.ReLU(inplace=True)

        # local path
        self.pw_reduce = nn.Conv2d(dim_in, dim_mid, kernel_size=1, bias=qkv_bias)
        self.dw = nn.Conv2d(dim_mid, dim_mid, kernel_size=dw_ks, padding=dw_ks//2,
                            groups=dim_mid, bias=False)
        g = max(1, dim_mid // 8)
        self.pw_expand = nn.Conv2d(dim_mid, dim_out, kernel_size=1, groups=g, bias=qkv_bias)

        # SE-style global context
        se_mid = max(1, dim_in // 8)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.se_reduce = nn.Conv2d(dim_in, se_mid, 1, bias=True)
        self.se_expand = nn.Conv2d(se_mid, dim_out, 1, bias=True)
        self.se_act = self.act

        # attention branch
        if self.attn_s:
            self.dim_head = dim_head
            self.num_head = max(1, dim_in // self.dim_head)
            self.scale = (dim_head ** -0.5)

            self.reduce_attn_factor = 2
            self.attn_heads_eff = max(1, self.num_head // self.reduce_attn_factor)

            # qk projection (small)
            self.qk = nn.Conv2d(dim_in, self.attn_heads_eff * self.dim_head * 2, kernel_size=1, bias=qkv_bias)

            # v projection used for attention; yields attn_heads_eff * dim_head channels
            self.v = nn.Conv2d(dim_in, self.attn_heads_eff * self.dim_head, kernel_size=1, bias=qkv_bias)

            self.attn_dropout = nn.Dropout(attn_drop) if attn_drop > 0.0 else nn.Identity()

            # --- ADD: projection to match dim_out if needed ---
            attn_out_ch = self.attn_heads_eff * self.dim_head
            if attn_out_ch != dim_out:
                # create a tiny 1x1 conv to map attn output channels -> dim_out
                self.attn_proj = nn.Conv2d(attn_out_ch, dim_out, kernel_size=1, bias=True)
            else:
                self.attn_proj = None

            self.scale = self.dim_head ** -0.5
        else:
            self.v = nn.Conv2d(dim_in, dim_mid, kernel_size=1, bias=qkv_bias) if v_proj else nn.Identity()
            self.attn_proj = None

    def forward(self, xin):
        identity = xin
        x = self.norm(xin)
        B, C, H, W = x.shape

        # local path
        u = self.pw_reduce(x)
        u = self.act(u)
        u = self.dw(u)
        u = self.act(u)
        out_local = self.pw_expand(u)  # (B, dim_out, H, W)

        # global SE
        g = self.global_pool(x)
        g = self.se_act(self.se_reduce(g))
        g = torch.sigmoid(self.se_expand(g))  # (B, dim_out,1,1)

        # attention path
        if self.attn_s:
            ws = self.window_size
            pad_r = (ws - W % ws) % ws
            pad_b = (ws - H % ws) % ws
            if pad_r != 0 or pad_b != 0:
                x_pad = F.pad(x, (0, pad_r, 0, pad_b))
            else:
                x_pad = x
            Hp, Wp = x_pad.shape[2], x_pad.shape[3]
            n_h = Hp // ws
            n_w = Wp // ws
            x_win = rearrange(x_pad, 'b c (nh h) (nw w) -> (b nh nw) c h w', nh=n_h, nw=n_w)
            b1, c1, h1, w1 = x_win.shape

            # qk
            qk = self.qk(x_win)
            qk = rearrange(qk, 'b (two heads dh) h w -> two b heads (h w) dh',
                           two=2, heads=self.attn_heads_eff, dh=self.dim_head)
            q, k = qk[0], qk[1]  # shapes: (b, heads_eff, HW, dim_head)
            # optional: L2-normalize q,k for stability (recommended)
            q = F.normalize(q, p=2, dim=-1)
            k = F.normalize(k, p=2, dim=-1)

            attn = (q @ k.transpose(-2, -1)) * self.scale  # (b, heads_eff, HW, HW)
            attn = attn.softmax(dim=-1)
            attn = self.attn_dropout(attn)

            v = self.v(x_win)  # (b, attn_out_ch, h, w)
            v = rearrange(v, 'b (heads dh) h w -> b heads (h w) dh',
                          heads=self.attn_heads_eff, dh=self.dim_head)
            x_spa = attn @ v  # (b, heads_eff, HW, dimh)
            x_spa = rearrange(x_spa, 'b heads (h w) dimh -> b (heads dimh) h w', h=h1, w=w1)

            # fold back
            x_attn = rearrange(x_spa, '(b nh nw) c h w -> b c (h nh) (w nw)', nh=n_h, nw=n_w)
            if pad_r != 0 or pad_b != 0:
                x_attn = x_attn[:, :, :H, :W]

            # --- ensure channel match: use attn_proj if created ---
            if hasattr(self, 'attn_proj') and self.attn_proj is not None:
                x_attn = self.attn_proj(x_attn)  # now (B, dim_out, H, W)
        else:
            x_attn = 0

        # fuse paths
        if self.attn_s:
            out = out_local + x_attn
        else:
            out = out_local
        out = out * g

        if self.has_skip:
            return identity + out
        else:
            return out




# zero-parameter DropPath
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = x.new_empty(shape).bernoulli_(keep)
        return x * rand / keep

class LSAE(nn.Module):
    """
    Improved LSAE:
    - rel_pos_bias per head (tiny params)
    - v depthwise conv (local fusion)
    - q/k L2-normalize
    - LayerScale after attention (per-channel small learnable scale)
    - optional projection residual if has_skip is False but dims differ
    """
    def __init__(self, dim_in, dim_out, norm_in=True, has_skip=True, exp_ratio=1.0, norm_layer='bn_2d',
                 act_layer='relu', v_proj=True, dw_ks=3, stride=1, dilation=1, se_ratio=0.0,
                 dim_head=16, window_size=7, attn_s=True, qkv_bias=False, attn_drop=0.2, drop=0.1,
                 drop_path=0.2, v_group=False, attn_pre=False, use_rel_pos=True, use_v_dw=True,
                 layer_scale_init=1e-5):
        super().__init__()
        self.norm = get_norm(norm_layer)(dim_in) if norm_in else nn.Identity()
        self.has_skip = (dim_in == dim_out and stride == 1) and has_skip
        self.dim_in = dim_in
        self.dim_out = dim_out

        dim_mid = int(dim_in * exp_ratio)
        self.attn_s = attn_s
        self.drop = nn.Dropout(drop) if drop > 0. else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.use_rel_pos = use_rel_pos
        self.use_v_dw = use_v_dw
        self.dim_head = dim_head

        # if skip not available but dim changes, provide 1x1 proj for residual alignment
        if not self.has_skip and dim_in != dim_out:
            self.res_proj = nn.Conv2d(dim_in, dim_out, kernel_size=1, bias=False)
        else:
            self.res_proj = None

        if self.attn_s:
            assert dim_in % dim_head == 0, "dim_in must be divisible by dim_head"
            self.window_size = window_size
            self.num_head = dim_in // dim_head
            self.scale = (dim_head ** -0.5)
            self.attn_pre = attn_pre

            # qk proj: same shape as original (2*dim_in)
            self.qk = ConvNormAct(dim_in, int(dim_in * 2), kernel_size=1, bias=qkv_bias,
                                  norm_layer='none', act_layer='none')

            # v proj (pointwise) -> dim_mid
            self.v = ConvNormAct(dim_in, dim_mid, kernel_size=1,
                                 groups=self.num_head if v_group else 1, bias=qkv_bias,
                                 norm_layer='none', act_layer=act_layer, inplace=True)

            # lightweight depthwise conv on v to inject local context
            if self.use_v_dw:
                pad = dw_ks // 2
                # depthwise conv applied per-channel on v output (cheap)
                self.v_dw = nn.Conv2d(dim_mid, dim_mid, kernel_size=dw_ks, padding=pad, groups=dim_mid, bias=True)
                # small nonlinearity
                self.v_dw_act = nn.GELU()
            else:
                self.v_dw = nn.Identity()
                self.v_dw_act = nn.Identity()

            # relative positional bias per head: (heads, M, M)
            if self.use_rel_pos and self.window_size > 0:
                M = self.window_size * self.window_size
                self.rel_pos_bias = nn.Parameter(torch.zeros(self.num_head, M, M))
                nn.init.trunc_normal_(self.rel_pos_bias, std=0.02)
            else:
                self.rel_pos_bias = None

            self.attn_drop = nn.Dropout(attn_drop) if attn_drop > 0. else nn.Identity()

            # LayerScale (per-channel) applied to attention output: tiny params (dim_mid)
            if layer_scale_init > 0:
                self.layer_scale = nn.Parameter(layer_scale_init * torch.ones((1, dim_mid, 1, 1)))
            else:
                self.layer_scale = None
        else:
            # non-attention branch: keep behavior similar to original
            self.v = ConvNormAct(dim_in, dim_mid, kernel_size=1, bias=qkv_bias,
                                 norm_layer='none', act_layer=act_layer, inplace=True) if v_proj else nn.Identity()
            self.v_dw = nn.Identity()
            self.v_dw_act = nn.Identity()
            self.rel_pos_bias = None
            self.layer_scale = None

    def forward(self, xin):
        # xin: (B, C, H, W)
        residual = xin
        if self.res_proj is not None:
            residual = self.res_proj(residual)

        x = self.norm(xin)
        B, C, H, W = x.shape

        if self.attn_s:
            # windowing & padding (keeps same semantics)
            if self.window_size <= 0:
                wH, wW = H, W
            else:
                wH, wW = self.window_size, self.window_size

            pad_r = (wW - W % wW) % wW
            pad_b = (wH - H % wH) % wH
            if pad_r != 0 or pad_b != 0:
                x = F.pad(x, (0, pad_r, 0, pad_b))

            Hp, Wp = x.shape[2], x.shape[3]
            n1 = Hp // wH
            n2 = Wp // wW

            # windows: (B*n1*n2, C, h, w)
            x_win = rearrange(x, 'b c (h n1) (w n2) -> (b n1 n2) c h w', n1=n1, n2=n2)

            # qk proj
            qk = self.qk(x_win)  # (Bwin, 2*C, h, w)
            qk = rearrange(qk, 'b (qk heads dh) h w -> qk b heads (h w) dh', qk=2, heads=self.num_head, dh=self.dim_head)
            q, k = qk[0], qk[1]  # each (Bwin, heads, HW, dh)

            # L2 normalize q,k for stable attention; optional small temperature handled by self.scale
            q = F.normalize(q, p=2, dim=-1)
            k = F.normalize(k, p=2, dim=-1)

            # attention scores
            attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (Bwin, heads, HW, HW)

            # add rel pos bias if exists
            if self.rel_pos_bias is not None:
                # rel_pos_bias: (heads, M, M) where M = h*w
                M = wH * wW
                # attn shape: (Bwin, heads, M, M) -> add broadcast from (1, heads, M, M)
                attn = attn + self.rel_pos_bias.unsqueeze(0)

            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)

            # v path: project then local dw conv (applied on window)
            v = self.v(x_win)  # (Bwin, Cmid, h, w)
            if not isinstance(self.v_dw, nn.Identity):
                v = self.v_dw_act(self.v_dw(v))

            v = rearrange(v, 'b (heads dh) h w -> b heads (h w) dh', heads=self.num_head)
            out = torch.matmul(attn, v)  # (Bwin, heads, HW, dh)
            out = rearrange(out, 'b heads (h w) dh -> b (heads dh) h w', heads=self.num_head, h=x_win.shape[2], w=x_win.shape[3])

            # fold back to image
            x_out = rearrange(out, '(b n1 n2) c h w -> b c (h n1) (w n2)', n1=n1, n2=n2)
            if pad_r != 0 or pad_b != 0:
                x_out = x_out[:, :, :H, :W]

            # LayerScale + dropout
            if self.layer_scale is not None:
                x_out = x_out * self.layer_scale
            x_out = self.drop(x_out)
        else:
            x_out = self.v(x)
            if pad_r != 0 or pad_b != 0:
                x_out = x_out[:, :, :H, :W]

        # residual add
        if self.has_skip:
            x_out = x_out + residual
        else:
            # when no skip, still keep residual projection handled before
            x_out = x_out + residual

        # optional stochastic depth
        x_out = self.drop_path(x_out)
        return x_out


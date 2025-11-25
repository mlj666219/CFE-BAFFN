import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmdet.registry import MODELS
from mmengine.model import BaseModule

class CFE_Module(nn.Module):
    def __init__(self,
                 in_channels: int,
                 mid_ratio: int = 4,
                 norm_cfg=dict(type='BN'),
                 act_cfg=dict(type='ReLU')):
        super().__init__()
        mid_channels = in_channels // mid_ratio

        self.dganch1 = nn.Sequential(
            ConvModule(in_channels, mid_channels, 1,
                       norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(mid_channels, mid_channels, (1, 3), padding=(0, 1),
                       norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(mid_channels, mid_channels, (3, 1), padding=(1, 0),
                       norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(mid_channels, mid_channels, 3, padding=1,
                       groups=mid_channels,           # Depthwise
                       norm_cfg=norm_cfg, act_cfg=None)
        )

        self.dganch2 = nn.Sequential(
            ConvModule(in_channels, mid_channels, 1,
                       norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(mid_channels, mid_channels, (1, 5), padding=(0, 2),
                       norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(mid_channels, mid_channels, (5, 1), padding=(2, 0),
                       norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(mid_channels, mid_channels, 3, padding=1,
                       groups=mid_channels,
                       norm_cfg=norm_cfg, act_cfg=None)
        )

        self.dganch3 = nn.Sequential(
            ConvModule(in_channels, mid_channels, 1,
                       norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(mid_channels, mid_channels, (1, 3), padding=(0, 1),
                       norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(mid_channels, mid_channels, (3, 1), padding=(1, 0),
                       norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(mid_channels, mid_channels, 3, padding=1,
                       conv_cfg=dict(type='DCNv2', deform_groups=1),
                       norm_cfg=norm_cfg, act_cfg=None)
        )

        self.concat_conv = ConvModule(mid_channels * 3, in_channels, 1,
                                      norm_cfg=norm_cfg, act_cfg=None)

        self.res_conv = ConvModule(in_channels, in_channels, 1,
                                   norm_cfg=norm_cfg, act_cfg=None)

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b1 = self.dganch1(x)
        b2 = self.dganch2(x)
        b3 = self.dganch3(x)
        fused = self.concat_conv(torch.cat([b1, b2, b3], dim=1))
        identity = self.res_conv(x)
        return identity + self.gamma * fused


class DGA(nn.Module):
    def __init__(self, in_channels, reduction=4,
                 region_size=7, num_heads=4, topk=8):
        super().__init__()
        self.in_channels = in_channels
        self.reduction = reduction
        self.region_size = region_size
        self.num_heads = num_heads
        self.topk = topk
        self.head_dim = in_channels // num_heads
        assert in_channels % num_heads == 0
        # Projection layers
        self.qkv_proj = nn.Conv2d(in_channels, in_channels * 3, 1)
        self.output_proj = nn.Conv2d(in_channels, in_channels, 1)

      # Region-to-region routing attention (lightweight squeeze-excite)
        self.region_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid()
        )
        # Local Context Enhancement (LCE)
        self.lce_dganch = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels),
            nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, 1)
        )

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.size()
        R = self.region_size
        x_res = x
        # Pad so H and W divisible by R
        pad_h = (R - H % R) % R
        pad_w = (R - W % R) % R
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        Hp, Wp = x.shape[2:]
        # QKV projection
        qkv = self.qkv_proj(x)
        q, k, v = torch.chunk(qkv, 3, dim=1)

        def to_heads(t):
            B_, C_, H_, W_ = t.shape
            return t.view(B_, self.num_heads, self.head_dim, H_, W_)
        q, k, v = map(to_heads, (q, k, v))
        # Window partition
        def win_partition(t):
            B_, Hh, D, H_, W_ = t.shape
            t = t.view(B_, Hh, D, H_ // R, R, W_ // R, R)
            t = t.permute(0, 1, 3, 5, 4, 6, 2).contiguous()
            return t.view(-1, R * R, D)
        q_w, k_w, v_w = map(win_partition, (q, k, v))
      # Top-k routing within windows
        qn = F.normalize(q_w, dim=-1)
        kn = F.normalize(k_w, dim=-1)
        scores = torch.bmm(qn, kn.transpose(1, 2))
        _, idx = torch.topk(scores, self.topk, dim=-1)

        k_top = torch.gather(
            k_w.unsqueeze(1).expand(-1, q_w.size(1), -1, -1),
            2, idx.unsqueeze(-1).expand(-1, -1, -1, self.head_dim))
        v_top = torch.gather(
            v_w.unsqueeze(1).expand(-1, q_w.size(1), -1, -1),
            2, idx.unsqueeze(-1).expand(-1, -1, -1, self.head_dim))

        attn = (q_w.unsqueeze(2) * k_top).sum(-1) / (self.head_dim ** 0.5)
        attn = F.softmax(attn, dim=-1)
        out_w = (attn.unsqueeze(-1) * v_top).sum(2)
        # Window reverse
        def win_reverse(t):
            Nw, N_, D_ = t.shape
            B_ = x.size(0)
            t = t.view(B_, self.num_heads, Hp // R, Wp // R, R, R, self.head_dim)
            t = t.permute(0, 1, 6, 2, 4, 3, 5).contiguous()
            return t.view(B_, C, Hp, Wp)[:, :, :H, :W]
        out = win_reverse(out_w)
       # Region attention and output projection
        out = self.output_proj(out) * self.region_attn(x)
            # LCE dganch
        lce = self.lce_dganch(x)
        if out.shape[2:] != x_res.shape[2:]:
            out = F.interpolate(out, size=x_res.shape[2:], mode='bilinear', align_corners=False)
        if lce.shape[2:] != x_res.shape[2:]:
            lce = F.interpolate(lce, size=x_res.shape[2:], mode='bilinear', align_corners=False)

        return x_res + self.gamma * (out + lce)

@MODELS.register_module()
class CFE_BAFFN(BaseModule):
    def __init__(self,
                 in_channels,          
                 out_channels: int = 256,
                 num_outs: int = 4,
                 stack_convs: int = 3,
                 epsilon: float = 1e-4,
                 use_p8: bool = False,
                 use_dga: bool = True,
                 use_fem: bool = True,
                 fem_mid_ratio: int = 4,
                 dga_reduction: int = 4,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 act_cfg=dict(type='ReLU')):
        super().__init__()
        self.use_fem = use_fem
        self.use_dga = use_dga
        self.epsilon = epsilon

        if self.use_fem:
            self.fem_modules = nn.ModuleList(
                [CFE_Module(ch, mid_ratio=fem_mid_ratio,
                            norm_cfg=norm_cfg, act_cfg=act_cfg)
                 for ch in in_channels])

        self.lateral_convs = nn.ModuleList(
            [ConvModule(ch, out_channels, 1,
                        conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=None)
             for ch in in_channels])

        if self.use_dga:
            self.dga_layers = nn.ModuleDict({
                'p4': DGA(out_channels, dga_reduction, region_size=7,
                          num_heads=4, topk=8),
                'p3': DGA(out_channels, dga_reduction, region_size=7,
                          num_heads=4, topk=8)
            })


        self.fpn_convs = nn.ModuleList(
            [ConvModule(out_channels, out_channels, 3, padding=1,
                        conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
             for _ in range(stack_convs)])

        self.weights = nn.ParameterList(
            [nn.Parameter(torch.ones(2) * 0.5)          
             for _ in range(len(in_channels) * 2)])
        
    def forward(self, inputs):
        if self.use_fem:
            inputs = [m(x) for m, x in zip(self.fem_modules, inputs)]

        laterals = [conv(x) for conv, x in zip(self.lateral_convs, inputs)]
        n_levels = len(laterals)

        for i in range(n_levels - 1, 0, -1):
            w = F.relu(self.weights[i])
            w = w / (w.sum() + self.epsilon)
            up = F.interpolate(laterals[i], size=laterals[i - 1].shape[2:],
                               mode='bilinear', align_corners=False)
            laterals[i - 1] = laterals[i - 1] + w[0] * laterals[i - 1] + w[1] * up
        for i in range(n_levels - 1):
            w = F.relu(self.weights[n_levels + i])
            w = w / (w.sum() + self.epsilon)
            down = F.interpolate(laterals[i + 1], size=laterals[i].shape[2:],
                                 mode='bilinear', align_corners=False)
            fused = w[0] * laterals[i] + w[1] * down
            laterals[i] = laterals[i] + fused
            if self.use_dga:
                if i == n_levels - 2:       # P4
                    laterals[i] = self.dga_layers['p4'](laterals[i])
                elif i == n_levels - 3:     # P3
                    laterals[i] = self.dga_layers['p3'](laterals[i])
        outs = []
        for lat in laterals:
            x = lat
            for conv in self.fpn_convs:
                x = conv(x)
            outs.append(x)

        return tuple(outs)        
from mmengine.model  import BaseModule 
from mmdet.registry  import MODELS 
from mmcv.cnn  import build_conv_layer, build_norm_layer 
import torch.nn  as nn 
import torch.nn.functional  as F 
import torch 
 
@MODELS.register_module()   
class TransformerBiFPN(BaseModule):
    def __init__(self,
                 in_channels,      # [256,512,1024,2048]
                 out_channels,     # 256 
                 target_size=(64, 64),  # 新增：统一目标尺寸 
                 num_heads=8,
                 ffn_ratio=4,
                 dropout=0.1,
                 fusion_epsilon=1e-4,
                 norm_cfg=dict(type='BN'),
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        
        # 新增尺寸对齐模块 
        self.target_size  = target_size 
        self.align_convs  = nn.ModuleList([
            nn.Sequential(
                build_conv_layer(dict(type='Conv2d'), ch, out_channels, 1),
                nn.AdaptiveAvgPool2d(target_size)  # 强制统一尺寸 
            ) for ch in in_channels 
        ])
        
        # 优化后的跨尺度连接模块 
        self.cross_scale_convs  = nn.ModuleList([
            nn.Sequential(
                build_conv_layer(dict(type='Conv2d'), out_channels, out_channels, 3, padding=1),
                nn.Upsample(scale_factor=2**i, mode='bilinear', align_corners=False)  # 动态上采样 
            ) if i < len(in_channels)-1 else 
            nn.Sequential(
                build_conv_layer(dict(type='Conv2d'), out_channels, out_channels, 3, stride=2, padding=1)
            ) for i in range(2*len(in_channels)-1)  # 双向连接 
        ])
        
        # 动态融合权重（维度修正）
        self.weights  = nn.ParameterList([  # 分层权重更合理 
            nn.Parameter(torch.ones(3,  dtype=torch.float32))  
            for _ in range(2*len(in_channels)-1)
        ])
        self.epsilon  = fusion_epsilon 
        
        # Transformer模块优化 
        self.attention  = nn.ModuleList([  # 分层注意力 
            nn.MultiheadAttention(out_channels, num_heads, dropout=dropout, batch_first=True)
            for _ in range(3)
        ])
        
        # 标准化层增强 
        self.norms  = nn.ModuleList([
            build_norm_layer(norm_cfg, out_channels)[1]
            for _ in range(2*(2*len(in_channels)-1))  # 每个连接点两个norm 
        ])
 
    def init_weights(self):
        # 保持原有初始化逻辑 
        for m in self.modules(): 
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight,  mode='fan_out', nonlinearity='relu')
                if m.bias  is not None:
                    nn.init.constant_(m.bias,  0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight,  1)
                nn.init.constant_(m.bias,  0)
 
    def forward(self, inputs):
        # Step 0: 统一输入尺寸 
        aligned_features = [conv(feat) for conv, feat in zip(self.align_convs,  inputs)]
        
        # Step 1: 构建双向特征流 
        features = []
        for i in range(len(self.cross_scale_convs)): 
            # 上采样分支 
            if i < len(aligned_features)-1:
                feat = self.cross_scale_convs[i](aligned_features[i]) 
            # 下采样分支    
            else:
                idx = i - (len(aligned_features)-1)
                feat = self.cross_scale_convs[i](aligned_features[-idx-1]) 
            features.append(feat) 
        
        # Step 2: 层次化加权融合 
        fused_features = []
        for level in range(len(aligned_features)):
            # 获取当前层级相关特征 
            prev_feat = features[level-1] if level > 0 else None 
            curr_feat = features[level]
            next_feat = features[level+1] if level < len(features)-1 else None 
            
            # 动态权重融合 
            valid_weights = [w for w, f in zip(self.weights[level],  [prev_feat, curr_feat, next_feat]) 
                           if f is not None]
            valid_feats = [f for f in [prev_feat, curr_feat, next_feat] if f is not None]
            
            weights = F.softmax(torch.stack(valid_weights),  dim=0)
            fused = sum(w * f for w, f in zip(weights, valid_feats)) / (weights.sum()  + self.epsilon) 
            fused_features.append(fused) 
        
        # Step 3: 分层Transformer增强 
        enhanced_features = []
        for idx, feat in enumerate(fused_features):
            # 空间序列化 
            b, c, h, w = feat.shape  
            feat_flat = feat.view(b,  c, -1).permute(0, 2, 1)
            
            # 注意力机制 
            attn_out, _ = self.attention[idx](feat_flat,  feat_flat, feat_flat)
            attn_out = self.norms[2*idx](attn_out  + feat_flat)
            
            # FFN增强 
            ffn_out = self.ffn(attn_out) 
            ffn_out = self.norms[2*idx+1](ffn_out  + attn_out)
            
            # 恢复空间维度 
            ffn_out = ffn_out.permute(0,  2, 1).view(b, c, h, w)
            enhanced_features.append(ffn_out) 
        
        return tuple(enhanced_features)
 
    def ffn(self, x):
        # 共享FFN模块 
        return self.ffn_block(x)  if hasattr(self, 'ffn_block') else x 
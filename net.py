import torch
import torch.nn as nn
import torch.nn.functional as F

class AM(nn.Module):
    def __init__(self, input_dim, num_classes, num_heads, num_layers, dim_feedforward):
        super(AM, self).__init__()
        
        self.input_dim = input_dim
        
        # 更好的输入投影
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, dim_feedforward),
            nn.LayerNorm(dim_feedforward),
            nn.Dropout(0.1)
        )
        
        # 更浅的Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim_feedforward,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=0.1,
            activation='gelu'
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers
        )
        
        # 修复：分类头输入维度是 dim_feedforward * 2
        self.classifier = nn.Sequential(
            nn.LayerNorm(dim_feedforward * 2),  # 因为拼接了x_max和x_avg
            nn.Linear(dim_feedforward * 2, dim_feedforward),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(dim_feedforward, num_classes)
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        
    def forward(self, x):
        # x: [batch, 13, time] -> [batch, time, 13]
        if x.dim() == 3:
            x = x.transpose(1, 2)
        
        # 输入投影
        x = self.input_proj(x)
        
        # Transformer
        x = self.transformer_encoder(x)
        
        # 使用最大池化+平均池化
        x_max, _ = torch.max(x, dim=1)  # [batch, dim_feedforward]
        x_avg = torch.mean(x, dim=1)    # [batch, dim_feedforward]
        x = torch.cat([x_max, x_avg], dim=1)  # [batch, dim_feedforward * 2]
        
        # 分类
        return self.classifier(x)

if __name__ == "__main__":
    model = AM(13, 2, 4, 2, 256)
    test_input = torch.randn(4, 13, 313)
    output = model(test_input)
    print(f"模型测试通过")
    print(f"输入: {test_input.shape}")
    print(f"输出: {output.shape}")
    
    # 检查中间维度
    x = test_input.transpose(1, 2)
    x = model.input_proj(x)
    print(f"投影后: {x.shape}")
    
    x = model.transformer_encoder(x)
    print(f"Transformer后: {x.shape}")
    
    x_max, _ = torch.max(x, dim=1)
    x_avg = torch.mean(x, dim=1)
    x = torch.cat([x_max, x_avg], dim=1)
    print(f"池化拼接后: {x.shape}")
    
    output = model.classifier(x)
    print(f"分类后: {output.shape}")

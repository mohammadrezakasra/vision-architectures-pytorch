import torch
import torch.nn as nn

class IncepNexSe(nn.Module):
    def __init__(self,in_channel,out_channel,stride=1,cardinality = 16):
        super().__init__()
        assert in_channel % cardinality == 0, f"in_channel ({in_channel}) must be divisible by cardinality ({cardinality})"
        assert out_channel % cardinality == 0, f"out_channel ({out_channel}) must be divisible by cardinality ({cardinality})"

        self.preact  = nn.Sequential(
            nn.BatchNorm2d(in_channel),
            nn.ReLU()
        )

        self.feature_extractor_1in1 = nn.Sequential(
            nn.Conv2d(
                in_channel,
                out_channel,
                kernel_size = 1,
                stride = stride,
                groups= cardinality,
                bias = False
            )
        )

        self.feature_extractor_3in3 = nn.Sequential(
            nn.Conv2d(
                in_channel,
                out_channel,
                kernel_size = 3,
                padding= 1,
                stride = stride,
                groups= cardinality,
                bias = False
            )
        )

        self.feature_extractor_5in5 = nn.Sequential(
            nn.Conv2d(
                in_channel,
                out_channel,
                kernel_size = 5,
                padding= 2,
                stride = stride,
                groups= cardinality,
                bias = False
            )
        )

        self.feature_mixer = nn.Sequential(
            nn.BatchNorm2d(out_channel),
            nn.ReLU(),
            nn.Conv2d(
                out_channel,
                out_channel,
                kernel_size= 1,
                stride = 1,
                groups = 1,
                bias = False
            )
        )

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channel  != out_channel:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channel,
                    out_channel,
                    kernel_size= 1,
                    stride = stride,
                    bias= False
                )
            )

        self.global_avg = nn.AdaptiveAvgPool2d((1,1))

        self.fc_se = nn.Sequential(
            nn.Flatten(),
            nn.Linear(
                out_channel,
                out_channel//2
            ),
            nn.ReLU(),

            nn.Linear(
                out_channel//2,
                out_channel//2
            ),
            nn.ReLU(),

            nn.Linear(
                out_channel//2,
                out_channel
            ),
            nn.Sigmoid()
        )

    def forward(self,x):
        out = self.preact(x)
        multi_scale = (
            self.feature_extractor_1in1(out) +
            self.feature_extractor_3in3(out) +
            self.feature_extractor_5in5(out)
        )
        mixed_out = self.feature_mixer(multi_scale)
        global_avgpool = self.global_avg(mixed_out)
        se_out = self.fc_se(global_avgpool)
        out = mixed_out * se_out.unsqueeze(-1).unsqueeze(-1) # B , C , 1 ,1
        out = out + self.shortcut(x)
        return out


class KasraNet_V2_IncepNeXt_SE_FC3(nn.Module):
    def __init__(self,in_channels,num_class,num_layers,cardinality = 16 , wide_factor = 2):
        super().__init__()
        num_block = (num_layers - 4) // 6
        c1 = 16 * wide_factor
        c2 = 32 * wide_factor
        c3 = 64 * wide_factor
        c4 = 128 * wide_factor

        self.conv1 = nn.Conv2d(in_channels,c1,kernel_size=3,padding=1,bias=False)
        self.stage1 = self._make_layer(IncepNexSe,c1,c2,1,cardinality,num_block= num_block)
        self.stage2 = self._make_layer(IncepNexSe,c2,c3,2,cardinality,num_block= num_block)
        self.stage3 = self._make_layer(IncepNexSe,c3,c4,2,cardinality,num_block= num_block)

        self.bn1 = nn.BatchNorm2d(c4)
        self.relu = nn.ReLU()

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(c4,num_class)



    def _make_layer(self, block, in_channel, out_channel, stride, cardinality, num_block):
        layers = []
        layers.append(block(in_channel, out_channel, stride, cardinality))

        for _ in range(1,num_block):
            layers.append(block(out_channel, out_channel, 1, cardinality))

        return nn.Sequential(*layers)

    def forward(self,x):
        x = self.conv1(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.avgpool(x)
        x = x.view(x.size(0),-1)
        x = self.fc(x)
        return x
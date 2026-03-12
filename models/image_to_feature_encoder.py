import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)

        return x

class ResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        # adattamento dimensioni per lo skip connection
        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x):

        identity = self.skip(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)

        return out

class BuildingBlock(nn.Module):

    def __init__(self, num_blocks, in_channels, out_channels):
        super().__init__()

        blocks = []

        # primo blocco può cambiare i canali
        blocks.append(
            ResidualBlock(in_channels, out_channels)
        )

        for _ in range(num_blocks - 1):
            blocks.append(
                ResidualBlock(out_channels, out_channels)
            )

        self.stage = nn.Sequential(*blocks)

    def forward(self, x):
        return self.stage(x)

class Image2FeatureEncoder(nn.Module):

    def __init__(self, in_channels=1):
        super().__init__()

        self.conv1 = ConvBlock(in_channels, 64)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = ConvBlock(64, 128)

        self.stage1 = BuildingBlock(
            num_blocks=3,
            in_channels=128,
            out_channels=256
        )

        self.stage2 = BuildingBlock(
            num_blocks=4,
            in_channels=256,
            out_channels=256
        )

        self.stage3 = BuildingBlock(
            num_blocks=6,
            in_channels=256,
            out_channels=512
        )

        self.stage4 = BuildingBlock(
            num_blocks=3,
            in_channels=512,
            out_channels=1024
        )

        # riduzione finale come nel paper
        self.proj = nn.Conv2d(1024, 512, kernel_size=1)

    def forward(self, x):

        # input
        # [B,1,32,32]

        x = self.conv1(x)

        x = self.pool(x)

        # [B,64,16,16]

        x = self.conv2(x)

        # [B,128,16,16]

        x = self.stage1(x)

        # [B,256,16,16]

        x = self.stage2(x)

        # [B,256,16,16]

        x = self.stage3(x)

        # [B,512,16,16]

        x = self.stage4(x)

        # [B,1024,16,16]

        x = self.proj(x)

        # [B,512,16,16]

        return x
    
        # output feature map
        # spatial positions = 256 tokens for transformer
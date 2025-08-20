# ================================
# ✅ Conditional GAN (U-Net Generator + PatchGAN Discriminator)
# Implementation for Google Colab
# ================================

!pip install torch torchvision --quiet

import torch
import torch.nn as nn

# -------------------------------
# 🔹 Generator (U-Net Style)
# -------------------------------
class UNetGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super(UNetGenerator, self).__init__()

        # Encoder (Downsampling)
        def down_block(in_c, out_c, normalize=True):
            layers = [nn.Conv2d(in_c, out_c, kernel_size=4, stride=2, padding=1, bias=False)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        # Decoder (Upsampling)
        def up_block(in_c, out_c, dropout=False):
            layers = [
                nn.ConvTranspose2d(in_c, out_c, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True)
            ]
            if dropout:
                layers.append(nn.Dropout(0.5))
            return nn.Sequential(*layers)

        # Encoder path
        self.down1 = down_block(in_channels, 64, normalize=False)   # 3 -> 64
        self.down2 = down_block(64, 128)                           # 64 -> 128
        self.down3 = down_block(128, 256)                          # 128 -> 256
        self.down4 = down_block(256, 512)                          # 256 -> 512
        self.down5 = down_block(512, 512)                          # 512 -> 512
        self.down6 = down_block(512, 512)                          # 512 -> 512
        self.down7 = down_block(512, 512)                          # 512 -> 512
        self.bottleneck = down_block(512, 512, normalize=False)    # 512 -> 512

        # Decoder path
        self.up1 = up_block(512, 512, dropout=True)
        self.up2 = up_block(1024, 512, dropout=True)
        self.up3 = up_block(1024, 512, dropout=True)
        self.up4 = up_block(1024, 512)
        self.up5 = up_block(1024, 256)
        self.up6 = up_block(512, 128)
        self.up7 = up_block(256, 64)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        # Encoder
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        bn = self.bottleneck(d7)

        # Decoder with skip connections
        u1 = self.up1(bn)
        u1 = torch.cat([u1, d7], dim=1)
        u2 = self.up2(u1)
        u2 = torch.cat([u2, d6], dim=1)
        u3 = self.up3(u2)
        u3 = torch.cat([u3, d5], dim=1)
        u4 = self.up4(u3)
        u4 = torch.cat([u4, d4], dim=1)
        u5 = self.up5(u4)
        u5 = torch.cat([u5, d3], dim=1)
        u6 = self.up6(u5)
        u6 = torch.cat([u6, d2], dim=1)
        u7 = self.up7(u6)
        u7 = torch.cat([u7, d1], dim=1)
        return self.final(u7)


# -------------------------------
# 🔹 Discriminator (PatchGAN)
# -------------------------------
class PatchGANDiscriminator(nn.Module):
    def __init__(self, in_channels=3):
        super(PatchGANDiscriminator, self).__init__()

        def disc_block(in_c, out_c, normalize=True):
            layers = [nn.Conv2d(in_c, out_c, kernel_size=4, stride=2, padding=1, bias=False)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.model = nn.Sequential(
            disc_block(in_channels*2, 64, normalize=False), # input = real + fake (6 channels)
            disc_block(64, 128),
            disc_block(128, 256),
            disc_block(256, 512),
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)  # Patch output
        )

    def forward(self, x, y):
        # Concatenate real input and generated output (or real target)
        z = torch.cat([x, y], dim=1)
        return self.model(z)


# -------------------------------
# 🔹 Quick Sanity Check
# -------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

G = UNetGenerator().to(device)
D = PatchGANDiscriminator().to(device)

# Dummy input
x = torch.randn(1, 3, 256, 256).to(device)
fake = G(x)
pred = D(x, fake)

print("Generator Output:", fake.shape)  # Expected: (1, 3, 256, 256)
print("Discriminator Output:", pred.shape)  # Expected: (1, 1, 15, 15)

# ===========================================
# ✅ Conditional GAN with U-Net Generator + PatchGAN Discriminator
# Training Script for Google Colab
# Author Guide included
# ===========================================

!pip install torch torchvision matplotlib --quiet

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import numpy as np

# -------------------------------
# 🔹 Dataset (Dummy Example)
# Replace with your Drone Dataset
# -------------------------------
class DummyDataset(Dataset):
    def __init__(self, length=1000, image_size=256):
        self.length = length
        self.image_size = image_size
        self.transform = T.Compose([
            T.ToTensor(),
            T.Resize((image_size, image_size)),
            T.Normalize((0.5,), (0.5,))  # [-1, 1]
        ])

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Replace with your (input_image, target_image) pair
        x = torch.randn(3, self.image_size, self.image_size)
        y = torch.randn(3, self.image_size, self.image_size)
        return x, y

# -------------------------------
# 🔹 Generator (U-Net)
# -------------------------------
class UNetGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super(UNetGenerator, self).__init__()

        def down_block(in_c, out_c, normalize=True):
            layers = [nn.Conv2d(in_c, out_c, 4, 2, 1, bias=False)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        def up_block(in_c, out_c, dropout=False):
            layers = [
                nn.ConvTranspose2d(in_c, out_c, 4, 2, 1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True)
            ]
            if dropout:
                layers.append(nn.Dropout(0.5))
            return nn.Sequential(*layers)

        # Encoder
        self.down1 = down_block(in_channels, 64, normalize=False)
        self.down2 = down_block(64, 128)
        self.down3 = down_block(128, 256)
        self.down4 = down_block(256, 512)
        self.down5 = down_block(512, 512)
        self.down6 = down_block(512, 512)
        self.down7 = down_block(512, 512)
        self.bottleneck = down_block(512, 512, normalize=False)

        # Decoder
        self.up1 = up_block(512, 512, dropout=True)
        self.up2 = up_block(1024, 512, dropout=True)
        self.up3 = up_block(1024, 512, dropout=True)
        self.up4 = up_block(1024, 512)
        self.up5 = up_block(1024, 256)
        self.up6 = up_block(512, 128)
        self.up7 = up_block(256, 64)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        d1 = self.down1(x); d2 = self.down2(d1); d3 = self.down3(d2)
        d4 = self.down4(d3); d5 = self.down5(d4); d6 = self.down6(d5)
        d7 = self.down7(d6); bn = self.bottleneck(d7)

        u1 = self.up1(bn); u1 = torch.cat([u1, d7], 1)
        u2 = self.up2(u1); u2 = torch.cat([u2, d6], 1)
        u3 = self.up3(u2); u3 = torch.cat([u3, d5], 1)
        u4 = self.up4(u3); u4 = torch.cat([u4, d4], 1)
        u5 = self.up5(u4); u5 = torch.cat([u5, d3], 1)
        u6 = self.up6(u5); u6 = torch.cat([u6, d2], 1)
        u7 = self.up7(u6); u7 = torch.cat([u7, d1], 1)
        return self.final(u7)

# -------------------------------
# 🔹 Discriminator (PatchGAN)
# -------------------------------
class PatchGANDiscriminator(nn.Module):
    def __init__(self, in_channels=3):
        super(PatchGANDiscriminator, self).__init__()
        def disc_block(in_c, out_c, normalize=True):
            layers = [nn.Conv2d(in_c, out_c, 4, 2, 1, bias=False)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.model = nn.Sequential(
            disc_block(in_channels*2, 64, normalize=False),
            disc_block(64, 128),
            disc_block(128, 256),
            disc_block(256, 512),
            nn.Conv2d(512, 1, 4, 1, 1)
        )

    def forward(self, x, y):
        z = torch.cat([x, y], dim=1)
        return self.model(z)

# -------------------------------
# 🔹 Training Setup
# -------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# Models
G = UNetGenerator().to(device)
D = PatchGANDiscriminator().to(device)

# Loss functions
criterion_GAN = nn.BCEWithLogitsLoss()
criterion_L1 = nn.L1Loss()

# Optimizers
lr = 0.0002
beta1, beta2 = 0.5, 0.999
optimizer_G = optim.Adam(G.parameters(), lr=lr, betas=(beta1, beta2))
optimizer_D = optim.Adam(D.parameters(), lr=lr, betas=(beta1, beta2))

# Dataloader
dataset = DummyDataset()
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

# -------------------------------
# 🔹 Training Loop
# -------------------------------
epochs = 5
lambda_L1 = 100   # L1 weight

for epoch in range(epochs):
    for i, (x, y) in enumerate(dataloader):
        x, y = x.to(device), y.to(device)

        # --------------------
        # Train Generator
        # --------------------
        optimizer_G.zero_grad()
        fake_y = G(x)
        pred_fake = D(x, fake_y)
        valid = torch.ones_like(pred_fake, device=device)

        loss_GAN = criterion_GAN(pred_fake, valid)
        loss_L1 = criterion_L1(fake_y, y) * lambda_L1
        loss_G = loss_GAN + loss_L1

        loss_G.backward()
        optimizer_G.step()

        # --------------------
        # Train Discriminator
        # --------------------
        optimizer_D.zero_grad()
        pred_real = D(x, y)
        loss_real = criterion_GAN(pred_real, valid)

        pred_fake = D(x, fake_y.detach())
        fake = torch.zeros_like(pred_fake, device=device)
        loss_fake = criterion_GAN(pred_fake, fake)

        loss_D = (loss_real + loss_fake) * 0.5
        loss_D.backward()
        optimizer_D.step()

        if i % 50 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] Batch [{i}/{len(dataloader)}] "
                  f"Loss_D: {loss_D.item():.4f} Loss_G: {loss_G.item():.4f}")

    # Save generated samples every epoch
    vutils.save_image((fake_y[:4]*0.5+0.5), f"epoch_{epoch+1}.png")

print("✅ Training Finished")

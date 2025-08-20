import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import numpy as np

# -----------------------------
# 1. Generator (U-Net Architecture)
# -----------------------------

class UNetDown(nn.Module):
    def __init__(self, in_channels, out_channels, normalize=True):
        super(UNetDown, self).__init__()
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False)]
        if normalize:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.LeakyReLU(0.2))
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x)


class UNetUp(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super(UNetUp, self).__init__()
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)
    
    def forward(self, x, skip_input):
        x = self.model(x)
        # Concatenate with skip connection from encoder
        x = torch.cat((x, skip_input), 1)
        return x


class GeneratorUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super(GeneratorUNet, self).__init__()

        # Encoder (Downsampling)
        self.down1 = UNetDown(in_channels, 64, normalize=False)    # no batchnorm in first layer
        self.down2 = UNetDown(64, 128)
        self.down3 = UNetDown(128, 256)
        self.down4 = UNetDown(256, 512)
        self.down5 = UNetDown(512, 512)
        self.down6 = UNetDown(512, 512)
        self.down7 = UNetDown(512, 512)
        self.down8 = UNetDown(512, 512, normalize=False)          # bottleneck, no batchnorm

        # Decoder (Upsampling)
        self.up1 = UNetUp(512, 512, dropout=0.5)
        self.up2 = UNetUp(1024, 512, dropout=0.5)
        self.up3 = UNetUp(1024, 512, dropout=0.5)
        self.up4 = UNetUp(1024, 512)
        self.up5 = UNetUp(1024, 256)
        self.up6 = UNetUp(512, 128)
        self.up7 = UNetUp(256, 64)

        # Final output layer
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh()  # Output normalized between [-1,1]
        )
    
    def forward(self, x):
        # Encoder forward pass with saving skip connections
        d1 = self.down1(x)   # 64 x H/2 x W/2
        d2 = self.down2(d1)  # 128 x H/4 x W/4
        d3 = self.down3(d2)  # 256 x H/8 x W/8
        d4 = self.down4(d3)  # 512 x H/16 x W/16
        d5 = self.down5(d4)  # 512 x H/32 x W/32
        d6 = self.down6(d5)  # 512 x H/64 x W/64
        d7 = self.down7(d6)  # 512 x H/128 x W/128
        d8 = self.down8(d7)  # 512 x H/256 x W/256 (bottleneck)

        # Decoder forward pass with skip connections
        u1 = self.up1(d8, d7)  # 1024 channels input due to concat
        u2 = self.up2(u1, d6)
        u3 = self.up3(u2, d5)
        u4 = self.up4(u3, d4)
        u5 = self.up5(u4, d3)
        u6 = self.up6(u5, d2)
        u7 = self.up7(u6, d1)

        output = self.final(u7)
        return output


# -----------------------------
# 2. Discriminator (PatchGAN)
# -----------------------------

class DiscriminatorCNN(nn.Module):
    def __init__(self, in_channels=6):  # Concatenate input and target => 3+3=6 channels
        super(DiscriminatorCNN, self).__init__()

        def discriminator_block(in_filters, out_filters, normalize=True):
            layers = [nn.Conv2d(in_filters, out_filters, kernel_size=4, stride=2, padding=1)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        
        self.model = nn.Sequential(
            *discriminator_block(in_channels, 64, normalize=False), # 64 x H/2 x W/2
            *discriminator_block(64, 128),                         # 128 x H/4 x W/4
            *discriminator_block(128, 256),                        # 256 x H/8 x W/8
            *discriminator_block(256, 512),                        # 512 x H/16 x W/16
            nn.Conv2d(512, 1, kernel_size=4, padding=1)            # Output 1-channel patch matrix
        )
    
    def forward(self, img_A, img_B):
        # Concatenate images channel-wise
        x = torch.cat((img_A, img_B), 1)
        return self.model(x)


# -----------------------------
# 3. Model Layers
# -----------------------------

import pandas as pd

def get_generator_layers():
    layers = [
        ("Down1", "Conv2d", 3, 64, 4, 2, 1, "LeakyReLU(0.2), no BatchNorm"),
        ("Down2", "Conv2d", 64, 128, 4, 2, 1, "LeakyReLU(0.2), BatchNorm"),
        ("Down3", "Conv2d", 128, 256, 4, 2, 1, "LeakyReLU(0.2), BatchNorm"),
        ("Down4", "Conv2d", 256, 512, 4, 2, 1, "LeakyReLU(0.2), BatchNorm"),
        ("Down5", "Conv2d", 512, 512, 4, 2, 1, "LeakyReLU(0.2), BatchNorm"),
        ("Down6", "Conv2d", 512, 512, 4, 2, 1, "LeakyReLU(0.2), BatchNorm"),
        ("Down7", "Conv2d", 512, 512, 4, 2, 1, "LeakyReLU(0.2), BatchNorm"),
        ("Down8", "Conv2d", 512, 512, 4, 2, 1, "LeakyReLU(0.2), no BatchNorm"),
        ("Up1", "ConvTranspose2d", 512, 512, 4, 2, 1, "ReLU, BatchNorm, Dropout(0.5)"),
        ("Up2", "ConvTranspose2d", 1024, 512, 4, 2, 1, "ReLU, BatchNorm, Dropout(0.5)"),
        ("Up3", "ConvTranspose2d", 1024, 512, 4, 2, 1, "ReLU, BatchNorm, Dropout(0.5)"),
        ("Up4", "ConvTranspose2d", 1024, 512, 4, 2, 1, "ReLU, BatchNorm"),
        ("Up5", "ConvTranspose2d", 1024, 256, 4, 2, 1, "ReLU, BatchNorm"),
        ("Up6", "ConvTranspose2d", 512, 128, 4, 2, 1, "ReLU, BatchNorm"),
        ("Up7", "ConvTranspose2d", 256, 64, 4, 2, 1, "ReLU, BatchNorm"),
        ("Final", "ConvTranspose2d", 128, 3, 4, 2, 1, "Tanh")
    ]
    df = pd.DataFrame(layers, columns=["Layer", "Type", "In Channels", "Out Channels", "Kernel", "Stride", "Padding", "Activation/Notes"])
    return df

def get_discriminator_layers():
    layers = [
        ("Conv1", "Conv2d", 6, 64, 4, 2, 1, "LeakyReLU(0.2), no BatchNorm"),
        ("Conv2", "Conv2d", 64, 128, 4, 2, 1, "LeakyReLU(0.2), BatchNorm"),
        ("Conv3", "Conv2d", 128, 256, 4, 2, 1, "LeakyReLU(0.2), BatchNorm"),
        ("Conv4", "Conv2d", 256, 512, 4, 2, 1, "LeakyReLU(0.2), BatchNorm"),
        ("Conv5", "Conv2d", 512, 1, 4, 1, 1, "Sigmoid-like output")
    ]
    df = pd.DataFrame(layers, columns=["Layer", "Type", "In Channels", "Out Channels", "Kernel", "Stride", "Padding", "Activation/Notes"])
    return df

print("Generator Architecture:\n", get_generator_layers())
print("\nDiscriminator Architecture:\n", get_discriminator_layers())


# -----------------------------
# 4. Training Loop (simplified)
# -----------------------------

def train(dataloader, generator, discriminator, epochs=100, lr=2e-4, lambda_l1=100):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator.to(device)
    discriminator.to(device)

    criterion_GAN = nn.BCEWithLogitsLoss()
    criterion_L1 = nn.L1Loss()

    optimizer_G = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

    for epoch in range(epochs):
        for i, (img_low, img_high) in enumerate(dataloader):
            img_low = img_low.to(device)
            img_high = img_high.to(device)

            # Normalize inputs between -1 and 1
            img_low = (img_low - 0.5) * 2
            img_high = (img_high - 0.5) * 2

            # Generate enhanced images
            fake_high = generator(img_low)

            # Adversarial ground truths
            valid = torch.ones(img_low.size(0), 1, 30, 30).to(device)  # PatchGAN output size depends on input resolution
            fake = torch.zeros(img_low.size(0), 1, 30, 30).to(device)

            # ------------------
            # Train Discriminator
            # ------------------
            optimizer_D.zero_grad()

            # Real loss
            pred_real = discriminator(img_high, img_low)
            loss_real = criterion_GAN(pred_real, valid)

            # Fake loss
            pred_fake = discriminator(fake_high.detach(), img_low)
            loss_fake = criterion_GAN(pred_fake, fake)

            loss_D = 0.5 * (loss_real + loss_fake)
            loss_D.backward()
            optimizer_D.step()

            # ------------------
            # Train Generator
            # ------------------
            optimizer_G.zero_grad()

            # Adversarial loss
            pred_fake = discriminator(fake_high, img_low)
            loss_GAN = criterion_GAN(pred_fake, valid)

            # L1 loss
            loss_L1 = criterion_L1(fake_high, img_high)

            # Total loss
            loss_G = loss_GAN + lambda_l1 * loss_L1
            loss_G.backward()
            optimizer_G.step()

            if i % 100 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Batch [{i}], Loss_D: {loss_D.item():.4f}, Loss_G: {loss_G.item():.4f}")

    print("Training complete.")


# -----------------------------
# 5. Dataset (placeholder)
# -----------------------------

class DroneDataset(Dataset):
    def __init__(self, low_images, high_images, transform=None):
        self.low_images = low_images
        self.high_images = high_images
        self.transform = transform
    
    def __len__(self):
        return len(self.low_images)
    
    def __getitem__(self, idx):
        low_img = self.low_images[idx]
        high_img = self.high_images[idx]
        if self.transform:
            low_img = self.transform(low_img)
            high_img = self.transform(high_img)
        return low_img, high_img

# transform (normalize to [0,1])
transform = transforms.Compose([
    transforms.ToTensor(),
])

# Load your datasets here, for example:
# train_dataset = DroneDataset(low_images, high_images, transform=transform)
# train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

# -----------------------------
# 6. Run training
# -----------------------------
# generator = GeneratorUNet()
# discriminator = DiscriminatorCNN()
# train(train_loader, generator, discriminator)


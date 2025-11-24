# vit_cifar10.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import math
import time

# ----------------------------
# Config / Hyperparameters
# ----------------------------
device = torch.device("cpu")   # ← CPU ONLY MODE
batch_size = 128
lr = 3e-4
epochs = 12
image_size = 32          
patch_size = 4           
num_classes = 10
embed_dim = 192         
num_heads = 3
mlp_dim = 384
num_layers = 6
dropout = 0.1
seed = 42
torch.manual_seed(seed)

# ----------------------------
# Utilities: Patch embedding
# ----------------------------
class PatchEmbed(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=192):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        return x

# ----------------------------
# Small Vision Transformer
# ----------------------------
class TinyViT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, num_classes=10,
                 embed_dim=192, num_heads=3, mlp_dim=384, num_layers=6, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        x = self.transformer(x)
        cls_out = x[:, 0]
        out = self.norm(cls_out)
        out = self.head(out)
        return out

# ----------------------------
# Dataset / Dataloaders
# ----------------------------
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

train_dataset = datasets.CIFAR10(root="./data", train=True, transform=transform_train, download=True)
test_dataset  = datasets.CIFAR10(root="./data", train=False, transform=transform_test, download=True)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

# ----------------------------
# Training / Validation
# ----------------------------
def train_one_epoch(model, optimizer, criterion, loader, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    start = time.time()
    for i, (images, targets) in enumerate(loader):
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += images.size(0)

    epoch_loss = running_loss / total
    acc = correct / total
    took = time.time() - start
    print(f"[Train] Epoch {epoch}: Loss={epoch_loss:.4f} Acc={acc*100:.2f}% Time={took:.1f}s")
    return epoch_loss, acc

def evaluate(model, criterion, loader, device, epoch, split="Val"):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            running_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(targets).sum().item()
            total += images.size(0)

    epoch_loss = running_loss / total
    acc = correct / total
    print(f"[{split}] Epoch {epoch}: Loss={epoch_loss:.4f} Acc={acc*100:.2f}%")
    return epoch_loss, acc

# ----------------------------
# Main training loop
# ----------------------------
def main():
    model = TinyViT(
        img_size=image_size, patch_size=patch_size, in_chans=3,
        num_classes=num_classes, embed_dim=embed_dim,
        num_heads=num_heads, mlp_dim=mlp_dim,
        num_layers=num_layers, dropout=dropout
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        train_one_epoch(model, optimizer, criterion, train_loader, device, epoch)
        val_loss, val_acc = evaluate(model, criterion, test_loader, device, epoch, split="Test")
        scheduler.step()

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_tinyvit_cifar10.pth")
            print(f"  -> Saved new best model (acc {best_acc*100:.2f}%)")

    print("Training finished. Best test accuracy: {:.2f}%".format(best_acc * 100))

if __name__ == "__main__":
    main()

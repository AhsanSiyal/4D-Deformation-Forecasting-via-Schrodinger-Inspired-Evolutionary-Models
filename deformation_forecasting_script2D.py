# -*- coding: utf-8 -*-
"""
Created on Fri Sep  5 12:38:29 2025

@author: ahsan
"""

import os
import numpy as np
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from skimage.metrics import structural_similarity as ssim_metric
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from scipy.ndimage import gaussian_filter

# =========================================
#               DATASET (2D)
# =========================================
class SyntheticTumorDataset2D(Dataset):
    """
    Generates 2D tumor sequences of length 6 (t=0..5).
    Returns:
      input_seq: first 5 frames, shape (5, H, W)
      target:    6th frame,     shape (H, W)
    """
    def __init__(self, num_samples=3500, image_size=128, timesteps=6):
        self.num_samples = num_samples
        self.image_size = image_size
        self.timesteps = timesteps

    def generate_tumor(self, t, growth_rate, rotation_speed, irregularity, center_shift):
        Nx, Ny = self.image_size, self.image_size
        x = np.linspace(-Nx//2, Nx//2, Nx)
        y = np.linspace(-Ny//2, Ny//2, Ny)
        X, Y = np.meshgrid(x, y, indexing='ij')

        center_x, center_y = center_shift
        radius = 10 + t * growth_rate

        angle = np.arctan2(Y - center_y, X - center_x)
        perturbation = irregularity * np.sin(3 * (angle + rotation_speed * t))
        effective_radius = radius * (1 + perturbation)

        dist = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
        tumor = np.exp(-((dist - effective_radius) ** 2) / 10.0)

        # Smooth for realism
        tumor = gaussian_filter(tumor, sigma=2.0)

        # Normalize to [0,1] robustly
        tmin, tmax = tumor.min(), tumor.max()
        if tmax > tmin:
            tumor = (tumor - tmin) / (tmax - tmin)
        else:
            tumor = np.zeros_like(tumor, dtype=np.float32)
        return tumor.astype(np.float32)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Sample dynamics for one sequence
        growth_rate   = np.random.uniform(1.5, 3.0)
        rotation_speed= np.random.uniform(0.1, 0.4)
        irregularity  = np.random.uniform(0.1, 0.3)
        center_shift  = np.random.uniform(-10, 10, size=2)

        seq = [self.generate_tumor(t, growth_rate, rotation_speed, irregularity, center_shift)
               for t in range(self.timesteps)]

        input_seq = np.stack(seq[:5], axis=0)   # (5, H, W)
        target    = seq[5]                      # (H, W)
        return torch.tensor(input_seq, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)

# =========================================
#           MODEL: Deep Schrödinger 2D
# =========================================
class DeepConvBlock2D(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class DeepSchrodingerNet2D(nn.Module):
    """
    Encodes input sequence -> amplitude/phase/potential -> unrolled Schrödinger steps (2D)
    Returns normalized intensity |psi|^2 in [0,1].
    """
    def __init__(self, in_channels=5, unroll_steps=50, dt=0.01):
        super().__init__()
        self.encoder = nn.Sequential(
            DeepConvBlock2D(in_channels, 16),
            DeepConvBlock2D(16, 32),
            DeepConvBlock2D(32, 64)
        )
        self.amp   = nn.Conv2d(64, 1, 1)
        self.phase = nn.Conv2d(64, 1, 1)
        self.V     = nn.Conv2d(64, 1, 1)
        self.unroll_steps = unroll_steps
        self.dt = dt

    @staticmethod
    def laplacian_2d(x):
        # x: (B, 1, H, W) complex
        return (
            -4 * x
            + torch.roll(x,  1, dims=2) + torch.roll(x, -1, dims=2)  # up, down
            + torch.roll(x,  1, dims=3) + torch.roll(x, -1, dims=3)  # left, right
        )

    def schrodinger_step_crank_nicolson(self, psi, V, dt):
        # Semi-implicit like step (Crank-Nicolson-style approximation)
        lap_psi  = self.laplacian_2d(psi)
        H_psi    = -0.5 * lap_psi + V * psi
        psi_rhs  = psi + 0.5j * dt * H_psi

        lap_rhs  = self.laplacian_2d(psi_rhs)
        H_rhs    = -0.5 * lap_rhs + V * psi_rhs
        psi_new  = psi + 0.5j * dt * H_rhs
        return psi_new

    def forward(self, x):
        # x: (B, 5, H, W)
        feat  = self.encoder(x)                      # (B,64,H,W)
        amp   = torch.relu(self.amp(feat))           # (B,1,H,W), >= 0
        phase = torch.tanh(self.phase(feat)) * np.pi # (B,1,H,W), [-pi, pi]
        V     = torch.tanh(self.V(feat))             # (B,1,H,W), [-1, 1]

        psi = amp * torch.exp(1j * phase)            # complex (B,1,H,W)

        for _ in range(self.unroll_steps):
            psi = self.schrodinger_step_crank_nicolson(psi, V, self.dt)

        intensity = torch.abs(psi) ** 2              # (B,1,H,W)
        # Normalize per-sample to [0,1]
        maxv = intensity.amax(dim=(2,3), keepdim=True)
        intensity = intensity / (maxv + 1e-8)
        return intensity

# =========================================
#                LOSSES
# =========================================
def total_variation_2d(x):
    # x: (B,1,H,W)
    tv_h = torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))
    tv_w = torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]))
    return tv_h + tv_w

# =========================================
#           TRAINING CONFIG & DATA
# =========================================
output_dir = "output_2d_new50_001"
os.makedirs(output_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

dataset = SyntheticTumorDataset2D(num_samples=2500, image_size=128, timesteps=6)

# 70/15/15 split like before
train_size = int(0.7 * len(dataset))
val_size   = int(0.15 * len(dataset))
test_size  = len(dataset) - train_size - val_size
train_set, val_set, test_set = random_split(dataset, [train_size, val_size, test_size])

train_loader = DataLoader(train_set, batch_size=8, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_set,   batch_size=8, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_set,  batch_size=1, shuffle=False, num_workers=0)

# =========================================
#               MODEL & OPTIM
# =========================================
model = DeepSchrodingerNet2D(in_channels=5, unroll_steps=50, dt=0.01).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

# =========================================
#               TRAINING LOOP
# =========================================
epochs = 200
best_val = float('inf')
for epoch in range(1, epochs+1):
    model.train()
    running = 0.0
    for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [train]"):
        x = x.to(device)                 # (B,5,H,W)
        y = y.to(device).unsqueeze(1)    # (B,1,H,W)

        pred = model(x)                  # (B,1,H,W)
        loss = loss_fn(pred, y) + 0.01 * total_variation_2d(pred)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running += loss.item()

    avg_train = running / max(1, len(train_loader))

    # quick val
    model.eval()
    val_running = 0.0
    with torch.no_grad():
        for xv, yv in tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [val]"):
            xv = xv.to(device)
            yv = yv.to(device).unsqueeze(1)
            pv = model(xv)
            lv = loss_fn(pv, yv)
            val_running += lv.item()
    avg_val = val_running / max(1, len(val_loader))

    print(f"Epoch {epoch}: train loss={avg_train:.4f} | val loss={avg_val:.4f}")

# =========================================
#                 SAVE MODEL
# =========================================
model_path = os.path.join(output_dir, "deep_schrodinger_2d_model.pt")
torch.save(model.state_dict(), model_path)
print(f"Model saved to: {model_path}")

# =========================================
#          EVALUATION + VISUALIZATION
# =========================================
model.eval()
ssim_scores, psnr_scores, mse_scores = [], [], []
mse_fn = nn.MSELoss(reduction='mean')
all_errors = []
samples = []  # store up to 5 samples (input t=4, pred, gt, error)

with torch.no_grad():
    for x_test, y_test in tqdm(test_loader, desc="Testing"):
        x_test = x_test.to(device)               # (1,5,H,W)
        y_test = y_test.to(device).unsqueeze(1)  # (1,1,H,W)
        pred = model(x_test)                     # (1,1,H,W)

        pred_np = pred.squeeze().cpu().numpy()   # (H,W)
        gt_np   = y_test.squeeze().cpu().numpy() # (H,W)

        # Metrics on full images
        ssim_val = ssim_metric(gt_np, pred_np, data_range=1.0)
        psnr_val = psnr_metric(gt_np, pred_np, data_range=1.0)
        mse_val  = mse_fn(torch.tensor(pred_np), torch.tensor(gt_np)).item()

        ssim_scores.append(ssim_val)
        psnr_scores.append(psnr_val)
        mse_scores.append(mse_val)

        # Collect errors for histogram
        err_map = (pred - y_test).squeeze().cpu().numpy()
        all_errors.append(err_map.flatten())

        # Keep a few samples for grid (show input t=4, pred, gt, error)
        if len(samples) < 5:
            input_t4 = x_test.squeeze().cpu().numpy()[4]  # (H,W) - last input frame
            samples.append((input_t4, pred_np, gt_np))

avg_ssim = float(np.mean(ssim_scores)) if ssim_scores else 0.0
avg_psnr = float(np.mean(psnr_scores)) if psnr_scores else 0.0
avg_mse  = float(np.mean(mse_scores))  if mse_scores  else 0.0
print(f"\nAvg SSIM: {avg_ssim:.4f}, Avg PSNR: {avg_psnr:.2f} dB, Avg MSE: {avg_mse:.6f}")

# ---- Save Metrics to CSV ----
metrics_df = pd.DataFrame({
    'SSIM': ssim_scores,
    'PSNR': psnr_scores,
    'MSE': mse_scores
})
metrics_df.loc['mean'] = metrics_df.mean(numeric_only=True)
csv_path = os.path.join(output_dir, "test_metrics_2d.csv")
metrics_df.to_csv(csv_path, index=True)
print(f"Test metrics saved to: {csv_path}")

# ---- Visualization Grid: Input t=4, Pred, GT, Error ----
if len(samples) > 0:
    fig, axes = plt.subplots(4, len(samples), figsize=(3*len(samples), 12))
    if len(samples) == 1:
        # Ensure 2D indexing even for single column
        axes = np.expand_dims(axes, axis=1)

    for i, (inp, pred_mid, gt_mid) in enumerate(samples):
        err_mid = pred_mid - gt_mid

        axes[0, i].imshow(inp, cmap='magma')
        axes[0, i].set_title("Input t=4", fontsize=14)

        axes[1, i].imshow(pred_mid, cmap='magma')
        axes[1, i].set_title("Predicted t=5", fontsize=14)

        axes[2, i].imshow(gt_mid, cmap='magma')
        axes[2, i].set_title("Ground Truth t=5", fontsize=14)

        im = axes[3, i].imshow(err_mid, cmap='coolwarm')
        axes[3, i].set_title("Error (Pred-GT)", fontsize=14)

        for r in range(4):
            axes[r, i].axis('off')

    fig.suptitle("Visual Comparison of Forecasted and Ground Truth Deformations at t = 5", fontsize=18)
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plot_path = os.path.join(output_dir, "visual_forecast_vs_gt_2d.png")
    plt.savefig(plot_path, dpi=150)
    print(f"Visualization saved to: {plot_path}")
    plt.show()

# ---- Histogram of Prediction Errors ----
all_errors = np.concatenate(all_errors) if len(all_errors) > 0 else np.array([0.0])
error_mean = float(np.mean(all_errors))
error_std  = float(np.std(all_errors))

plt.figure(figsize=(10, 6))
plt.hist(all_errors, bins=100, edgecolor='black', alpha=0.75)
plt.title("Distribution of Forecasting Errors Over Test Set", fontsize=16)
plt.xlabel("Prediction Error (Predicted - Ground Truth)", fontsize=14)
plt.ylabel("Pixel Count", fontsize=14)
plt.grid(True)
plt.axvline(error_mean, color='red', linestyle='dashed', linewidth=1.5, label=f'Mean = {error_mean:.4f}')
plt.axvline(error_mean + error_std, color='orange', linestyle='dashed', linewidth=1.5, label=f'+1 STD = {error_mean + error_std:.4f}')
plt.axvline(error_mean - error_std, color='orange', linestyle='dashed', linewidth=1.5, label=f'-1 STD = {error_mean - error_std:.4f}')
plt.xlim(-0.2, 0.2)  # clearer visualization as you prefer
plt.legend()

hist_path = os.path.join(output_dir, "forecasting_error_histogram_2d.png")
plt.savefig(hist_path, dpi=150)
print(f"Prediction error histogram saved to: {hist_path}")
plt.show()

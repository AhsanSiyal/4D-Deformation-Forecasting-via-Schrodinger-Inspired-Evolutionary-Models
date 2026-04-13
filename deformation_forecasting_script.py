# -*- coding: utf-8 -*-
"""
Created on Sat Jul 19 13:31:35 2025

@author: ahsan
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim_metric
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from tqdm import tqdm
import os
import pandas as pd

# ---------------- 3D Synthetic Dataset ----------------
class SyntheticTumorDataset3D(Dataset):
    def __init__(self, num_samples=1200, volume_size=64, timesteps=6):
        self.num_samples = num_samples
        self.volume_size = volume_size
        self.timesteps = timesteps

    def generate_tumor_volume(self, t, growth_rate, rotation_speed, irregularity, center_shift):
        Nx = Ny = Nz = self.volume_size
        x = np.linspace(-Nx//2, Nx//2, Nx)
        y = np.linspace(-Ny//2, Ny//2, Ny)
        z = np.linspace(-Nz//2, Nz//2, Nz)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

        cx, cy, cz = center_shift
        radius = 8 + t * growth_rate
        theta = np.arctan2(Y - cy, X - cx)
        phi = np.arctan2(Z - cz, np.sqrt((X - cx)**2 + (Y - cy)**2))
        perturbation = irregularity * np.sin(3 * (theta + rotation_speed * t)) * np.cos(2 * phi)

        effective_radius = radius * (1 + perturbation)
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2 + (Z - cz)**2)
        volume = np.exp(-((dist - effective_radius) ** 2) / 5.0)
        return gaussian_filter(volume, sigma=1.5)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        growth_rate = np.random.uniform(1.0, 2.5)
        rotation_speed = np.random.uniform(0.1, 0.4)
        irregularity = np.random.uniform(0.1, 0.3)
        center_shift = np.random.uniform(-5, 5, size=3)

        seq = [self.generate_tumor_volume(t, growth_rate, rotation_speed, irregularity, center_shift)
               for t in range(self.timesteps)]
        input_seq = np.stack(seq[:5], axis=0)
        target = seq[5]
        return torch.tensor(input_seq, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)

# ---------------- 3D Deep Schrödinger Net ----------------
class DeepConvBlock3D(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_c, out_c, 3, padding=1), nn.BatchNorm3d(out_c), nn.ReLU(),
            nn.Conv3d(out_c, out_c, 3, padding=1), nn.BatchNorm3d(out_c), nn.ReLU()
        )

    def forward(self, x):
        return self.block(x)

class DeepSchrodingerNet3D(nn.Module):
    def __init__(self, in_channels=5, unroll_steps=50):
        super().__init__()
        self.encoder = nn.Sequential(
            DeepConvBlock3D(in_channels, 16),
            DeepConvBlock3D(16, 32),
            DeepConvBlock3D(32, 64)
        )
        self.amp = nn.Conv3d(64, 1, 1)
        self.phase = nn.Conv3d(64, 1, 1)
        self.V = nn.Conv3d(64, 1, 1)
        self.unroll_steps = unroll_steps

    def schrodinger_step_crank_nicolson(self, psi, V, dt=0.01):
        laplacian = (
            -6 * psi
            + torch.roll(psi, 1, dims=2) + torch.roll(psi, -1, dims=2)
            + torch.roll(psi, 1, dims=3) + torch.roll(psi, -1, dims=3)
            + torch.roll(psi, 1, dims=4) + torch.roll(psi, -1, dims=4)
        )
        H_psi = -0.5 * laplacian + V * psi
        psi_rhs = psi + 0.5j * dt * H_psi

        laplacian_2 = (
            -6 * psi_rhs
            + torch.roll(psi_rhs, 1, dims=2) + torch.roll(psi_rhs, -1, dims=2)
            + torch.roll(psi_rhs, 1, dims=3) + torch.roll(psi_rhs, -1, dims=3)
            + torch.roll(psi_rhs, 1, dims=4) + torch.roll(psi_rhs, -1, dims=4)
        )
        H_psi_rhs = -0.5 * laplacian_2 + V * psi_rhs
        psi_new = psi + 0.5j * dt * H_psi_rhs
        return psi_new

    def forward(self, x):
        feat = self.encoder(x)
        amp = torch.relu(self.amp(feat))
        phase = torch.tanh(self.phase(feat)) * np.pi
        V = torch.tanh(self.V(feat))
        psi = amp * torch.exp(1j * phase)

        for _ in range(self.unroll_steps):
            psi = self.schrodinger_step_crank_nicolson(psi, V)

        intensity = torch.abs(psi) ** 2
        return intensity / (intensity.amax(dim=(2, 3, 4), keepdim=True) + 1e-8)

# ---------------- Loss ----------------
def total_variation_3d(x):
    return (
        torch.mean(torch.abs(x[:, :, 1:] - x[:, :, :-1])) +
        torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])) +
        torch.mean(torch.abs(x[:, :, :, :, 1:] - x[:, :, :, :, :-1]))
    )

# ---------------- Main Training & Evaluation ----------------
output_dir = "output_ep200_dt_0.01"
os.makedirs(output_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset = SyntheticTumorDataset3D()
train_size = int(0.7 * len(dataset))
val_size = int(0.15 * len(dataset))
test_size = len(dataset) - train_size - val_size
train_set, val_set, test_set = random_split(dataset, [train_size, val_size, test_size])
train_loader = DataLoader(train_set, batch_size=2, shuffle=True)
test_loader = DataLoader(test_set, batch_size=1)

model = DeepSchrodingerNet3D().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

# ---- Training Loop ----
for epoch in range(200):
    model.train()
    total_loss = 0
    for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        x, y = x.to(device), y.to(device).unsqueeze(1)
        pred = model(x)
        loss = loss_fn(pred, y) + 0.01 * total_variation_3d(pred)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1} Loss: {total_loss / len(train_loader):.4f}")

# ---- Save Model ----
model_path = os.path.join(output_dir, "deep_schrodinger_3d_model.pt")
torch.save(model.state_dict(), model_path)
print(f"Model saved to: {model_path}")

# ---- Evaluation + Visualization ----
model.eval()
ssim_scores, psnr_scores, mse_scores = [], [], []
samples = []
mse_fn = nn.MSELoss(reduction='mean')
all_errors = []

with torch.no_grad():
    for x_test, y_test in test_loader:
        x_test = x_test.to(device)
        y_test = y_test.to(device).unsqueeze(1)
        pred = model(x_test)

        pred_np = pred.squeeze().cpu().numpy()
        gt_np = y_test.squeeze().cpu().numpy()
        mid = pred_np.shape[0] // 2

        # Compute metrics
        ssim_val = ssim_metric(gt_np[mid], pred_np[mid], data_range=1.0)
        psnr_val = psnr_metric(gt_np[mid], pred_np[mid], data_range=1.0)
        mse_val = mse_fn(torch.tensor(pred_np), torch.tensor(gt_np)).item()
        ssim_scores.append(ssim_val)
        psnr_scores.append(psnr_val)
        mse_scores.append(mse_val)

        # Collect error for histogram
        error = pred - y_test
        all_errors.append(error.squeeze().cpu().numpy().flatten())

        if len(samples) < 5:
            samples.append((x_test.cpu().numpy()[0, -1, mid], pred_np[mid], gt_np[mid]))

print(f"\nAvg SSIM: {np.mean(ssim_scores):.4f}, Avg PSNR: {np.mean(psnr_scores):.2f} dB, Avg MSE: {np.mean(mse_scores):.6f}")

# ---- Save Metrics to CSV ----
metrics_df = pd.DataFrame({
    'SSIM': ssim_scores,
    'PSNR': psnr_scores,
    'MSE': mse_scores
})
metrics_df.loc['mean'] = metrics_df.mean()
csv_path = os.path.join(output_dir, "test_metrics.csv")
metrics_df.to_csv(csv_path, index=True)
print(f"Test metrics saved to: {csv_path}")

# ---- Visualization with Error Row ---- 
fig, axes = plt.subplots(4, 5, figsize=(15, 12))  # Changed from 3 rows to 4

for i, (input_mid, pred_mid, gt_mid) in enumerate(samples):
    error_mid = pred_mid - gt_mid

    axes[0, i].imshow(input_mid, cmap='magma')
    axes[0, i].set_title("Input t=4", fontsize=18)

    axes[1, i].imshow(pred_mid, cmap='magma')
    axes[1, i].set_title("Predicted t=5", fontsize=18)

    axes[2, i].imshow(gt_mid, cmap='magma')
    axes[2, i].set_title("Ground Truth t=5", fontsize=18)

    axes[3, i].imshow(error_mid, cmap='coolwarm')
    axes[3, i].set_title("Error (Pred-GT)", fontsize=18)

    for row in range(4):
        axes[row, i].axis('off')

fig.suptitle("Visual Comparison of Forecasted and Ground Truth Deformations at t = 5", fontsize=20)
plt.tight_layout()
plt.subplots_adjust(top=0.92)
plot_path = os.path.join(output_dir, "visual_forecast_vs_gt.png")
plt.savefig(plot_path, dpi=150)
print(f"Visualization saved to: {plot_path}")
plt.show()

# ---- Histogram of Prediction Errors ----
all_errors = np.concatenate(all_errors)
error_mean = np.mean(all_errors)
error_std = np.std(all_errors)

plt.figure(figsize=(10, 6))
plt.hist(all_errors, bins=100, color='steelblue', edgecolor='black', alpha=0.75)
plt.title("Distribution of Forecasting Errors Over Test Set", fontsize=16)
plt.xlabel("Prediction Error (Predicted - Ground Truth)", fontsize=14)
plt.ylabel("Voxel Count", fontsize=14)
plt.grid(True)
plt.axvline(error_mean, color='red', linestyle='dashed', linewidth=1.5, label=f'Mean = {error_mean:.4f}')
plt.axvline(error_mean + error_std, color='orange', linestyle='dashed', linewidth=1.5, label=f'+1 STD = {error_mean + error_std:.4f}')
plt.axvline(error_mean - error_std, color='orange', linestyle='dashed', linewidth=1.5, label=f'-1 STD = {error_mean - error_std:.4f}')
plt.legend()

hist_path = os.path.join(output_dir, "forecasting_error_histogram.png")
plt.savefig(hist_path, dpi=150)
print(f"Prediction error histogram saved to: {hist_path}")
plt.show()


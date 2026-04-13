# -*- coding: utf-8 -*-
"""
Created on Wed Sep 10 11:42:36 2025

@author: ahsan
"""
# Result plots
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim_metric
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from tqdm import tqdm
import os, math
import pandas as pd

# ---------------- 3D Synthetic Dataset ----------------
class SyntheticTumorDataset3D(Dataset):
    """
    Returns:
      x: FloatTensor [5, D, H, W] normalized to [0,1]
      y: FloatTensor [D, H, W]   normalized to [0,1]
      meta: dict with growth_rate, rotation_speed, irregularity, center_shift
    """
    def __init__(self, num_samples=80, volume_size=64, timesteps=6, normalize=True):
        self.num_samples = num_samples
        self.volume_size = volume_size
        self.timesteps = timesteps
        self.normalize = normalize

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
        growth_rate   = np.random.uniform(1.0, 2.5)
        rotation_speed= np.random.uniform(0.1, 0.4)
        irregularity  = np.random.uniform(0.1, 0.3)
        center_shift  = np.random.uniform(-5, 5, size=3)

        seq = [self.generate_tumor_volume(t, growth_rate, rotation_speed, irregularity, center_shift)
               for t in range(self.timesteps)]
        input_seq = np.stack(seq[:5], axis=0)   # [5,D,H,W]
        target = seq[5]                         # [D,H,W]

        if self.normalize:
            mx = max(input_seq.max(), target.max(), 1e-8)
            input_seq = input_seq / mx
            target = target / mx

        x = torch.tensor(input_seq, dtype=torch.float32)
        y = torch.tensor(target, dtype=torch.float32)
        meta = dict(
            growth_rate=float(growth_rate),
            rotation_speed=float(rotation_speed),
            irregularity=float(irregularity),
            center_shift=list(map(float, center_shift))
        )
        return x, y, meta

# ----------------------------
# Model (with latent-access forward)
# ----------------------------
class DeepConvBlock3D(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_c, out_c, 3, padding=1), nn.BatchNorm3d(out_c), nn.ReLU(inplace=True),
            nn.Conv3d(out_c, out_c, 3, padding=1), nn.BatchNorm3d(out_c), nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.block(x)

class DeepSchrodingerNet3D(nn.Module):
    def __init__(self, in_channels=5, unroll_steps=50, dt=0.05):
        super().__init__()
        self.encoder = nn.Sequential(
            DeepConvBlock3D(in_channels, 16),
            DeepConvBlock3D(16, 32),
            DeepConvBlock3D(32, 64),
        )
        self.amp   = nn.Conv3d(64, 1, 1)
        self.phase = nn.Conv3d(64, 1, 1)
        self.V     = nn.Conv3d(64, 1, 1)
        self.unroll_steps = unroll_steps
        self.dt = dt

    @staticmethod
    def _laplacian_periodic(x):
        return (
            -6 * x
            + torch.roll(x, 1, 2) + torch.roll(x, -1, 2)
            + torch.roll(x, 1, 3) + torch.roll(x, -1, 3)
            + torch.roll(x, 1, 4) + torch.roll(x, -1, 4)
        )

    def _step(self, psi, V):
        Hpsi = -0.5 * self._laplacian_periodic(psi) + V * psi
        psi_rhs = psi + 0.5j * self.dt * Hpsi
        Hpsi_rhs = -0.5 * self._laplacian_periodic(psi_rhs) + V * psi_rhs
        psi_new = psi + 0.5j * self.dt * Hpsi_rhs
        return psi_new

    def forward(self, x):
        feat = self.encoder(x)
        amp   = F.relu(self.amp(feat))
        phase = torch.tanh(self.phase(feat)) * math.pi
        V     = torch.tanh(self.V(feat))
        psi = amp * torch.exp(1j * phase)
        for _ in range(self.unroll_steps):
            psi = self._step(psi, V)
        intensity = torch.abs(psi) ** 2
        maxv = intensity.amax(dim=(2,3,4), keepdim=True) + 1e-8
        return intensity / maxv

    def forward_with_latents(self, x):
        feat = self.encoder(x)
        amp   = F.relu(self.amp(feat))
        phase = torch.tanh(self.phase(feat)) * math.pi
        V     = torch.tanh(self.V(feat))
        psi = amp * torch.exp(1j * phase)
        for _ in range(self.unroll_steps):
            psi = self._step(psi, V)
        intensity = torch.abs(psi) ** 2
        maxv = intensity.amax(dim=(2,3,4), keepdim=True) + 1e-8
        pred = intensity / maxv
        return pred, amp, phase, V

# ---------------- Loss ----------------
def total_variation_3d(x):
    return (
        torch.mean(torch.abs(x[:, :, 1:] - x[:, :, :-1])) +
        torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])) +
        torch.mean(torch.abs(x[:, :, :, :, 1:] - x[:, :, :, :, :-1]))
    )

# ---------------- Evaluation ----------------
output_dir = "outputtest2"
os.makedirs(output_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

test_set = SyntheticTumorDataset3D(num_samples=40, volume_size=64, timesteps=6, normalize=False)
test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0)

# --- Load model ---
model = DeepSchrodingerNet3D(in_channels=5, unroll_steps=50, dt=0.01).to(device)
ckpt_path = "output_ep200_dt_0.01/deep_schrodinger_3d_model.pt"
state = torch.load(ckpt_path, map_location=device)
model.load_state_dict(state)
model.eval()

# ---- Evaluation + Visualization ----
model.eval()
ssim_scores, psnr_scores, mse_scores = [], [], []
samples = []
mse_fn = nn.MSELoss(reduction='mean')
all_errors = []

with torch.no_grad():
    for x_test, y_test, meta in tqdm(test_loader):
        x_test = x_test.to(device)
        y_test = y_test.to(device).unsqueeze(1)
        pred = model(x_test)

        pred_np = pred.squeeze().cpu().numpy()
        gt_np = y_test.squeeze().cpu().numpy()
        mid = pred_np.shape[0] // 2


        # Collect error for histogram
        error = pred - y_test
        all_errors.append(error.squeeze().cpu().numpy().flatten())

        if len(samples) < 5:
            samples.append((x_test.cpu().numpy()[0, -1, mid], pred_np[mid], gt_np[mid]))

#%%
# cmapp = "magma"
cmapp = "hot"
# ---- Visualization with Error Row ---- 
fig, axes = plt.subplots(4, 5, figsize=(15, 12))  

for i, (input_mid, pred_mid, gt_mid) in enumerate(samples):
    error_mid = np.abs(pred_mid - gt_mid)

    axes[0, i].imshow(input_mid, cmap=cmapp)
    axes[0, i].set_title("Input t=4", fontsize=18)

    axes[1, i].imshow(pred_mid, cmap=cmapp)
    axes[1, i].set_title("Predicted t=5", fontsize=18)

    axes[2, i].imshow(gt_mid, cmap=cmapp)
    axes[2, i].set_title("Ground Truth t=5", fontsize=18)

    axes[3, i].imshow(error_mid, cmap='Accent')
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
#%%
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
plt.xlim(-0.03, 0.03)
plt.legend()

hist_path = os.path.join(output_dir, "forecasting_error_histogram.png")
plt.savefig(hist_path, dpi=150)
print(f"Prediction error histogram saved to: {hist_path}")
plt.show()

#%% 3d volume rendering
import os
import numpy as np
import matplotlib.pyplot as plt
from skimage.measure import marching_cubes

# Assumes SyntheticTumorDataset3D is already defined (from your code above)
# dataset with 80 samples
dataset = SyntheticTumorDataset3D(num_samples=80, volume_size=64, timesteps=6, normalize=True)


# Pick 8 random unique samples
rng = np.random.default_rng()  # set rng = np.random.default_rng(42) for reproducibility
indices = rng.choice(len(dataset), size=8, replace=False)

# Create 2x4 grid figure
fig = plt.figure(figsize=(16, 8))
fig.patch.set_facecolor("white")  # pale background (optional)

for i, idx in enumerate(indices, start=1):
    x, y, meta = dataset[idx]
    vol = x[4].numpy()  # timestep t=4

    # Adaptive isosurface threshold
    level = float(np.clip(np.quantile(vol, 0.60), 0.1, 0.8))

    verts, faces, normals, values = marching_cubes(vol, level=level, spacing=(1.0, 1.0, 1.0))

    ax = fig.add_subplot(2, 4, i, projection="3d")
    ax.plot_trisurf(
        verts[:, 0], verts[:, 1], faces, verts[:, 2],
        linewidth=0.05, antialiased=True,
        color="whitesmoke", edgecolor="none", alpha=1.0
    )

    # Keep aspect ratio and a consistent view
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=20, azim=35)

    # Turn everything off: ticks, labels, frames, panes
    # ax.set_xticks([])
    # ax.set_yticks([])
    # ax.set_zticks([])
    # ax.set_xlabel("")
    # ax.set_ylabel("")
    # ax.set_zlabel("")
    # ax.axis("off")

plt.suptitle("Isosurface Visualization of 8 Random Samples at t=4", fontsize=18)
plt.tight_layout()

# Save figure
rend_path = os.path.join(output_dir, "forecasting_render_plot.png")
plt.savefig(rend_path, dpi=150, bbox_inches="tight")
plt.show()

print(f"Saved: {rend_path}")

#%% box plots

import os
import pandas as pd
import matplotlib.pyplot as plt

# ---------- Config ----------
csv_path = "paper_results3/quality_metrics_by_unroll.csv"   # uploaded file
output_dir = "outputtest2"           # where to save figures
os.makedirs(output_dir, exist_ok=True)

# ---------- Load CSV ----------
df = pd.read_csv(csv_path)

# ---------- Helper to make and save a single box plot with colored boxes and grid ----------
def save_boxplot(df, metric, output_path):
    steps = sorted(df["UnrollSteps"].unique())
    data = [df[df["UnrollSteps"] == s][metric].dropna().values for s in steps]

    plt.figure(figsize=(8, 6))
    box = plt.boxplot(
        data,
        labels=[str(s) for s in steps],
        showmeans=True,
        patch_artist=True  # enable color filling
    )

    # Apply colors to boxes
    colors = plt.cm.Set3.colors  # use a colormap with distinct colors
    for patch, color in zip(box['boxes'], colors * (len(box['boxes']) // len(colors) + 1)):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    # Grid
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.xlabel("Unroll Steps")
    plt.ylabel(metric if metric != "Dice" else "Dice Score")
    plt.title(f"{metric if metric != 'Dice' else 'Dice'} vs Unroll Steps")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()

# ---------- Generate and save the three figures ----------
ssim_path = os.path.join(output_dir, "boxplot_ssim_vs_unroll_colored.png")
psnr_path = os.path.join(output_dir, "boxplot_psnr_vs_unroll_colored.png")
dice_path = os.path.join(output_dir, "boxplot_dice_vs_unroll_colored.png")

save_boxplot(df, "SSIM", ssim_path)
save_boxplot(df, "PSNR", psnr_path)
save_boxplot(df, "Dice", dice_path)

(ssim_path, psnr_path, dice_path)

#%% spectral dist. error

import pandas as pd
import matplotlib.pyplot as plt
import os

# ---------------- Config ----------------
csv_path = "paper_results3/spectral_error_by_unroll.csv"   # update if path differs
os.makedirs(output_dir, exist_ok=True)
save_path = os.path.join(output_dir, "spectral_error_distribution.png")

# ---------------- Load CSV ----------------
df = pd.read_csv(csv_path)

# ---------------- Plot ----------------
plt.figure(figsize=(8,6))
plt.plot(df["UnrollSteps"], df["HF_Error_Ratio"], marker='o', label="High-Frequency Error Ratio")
plt.plot(df["UnrollSteps"], df["LF_Error_Ratio"], marker='s', label="Low-Frequency Error Ratio")

plt.xlabel("Unroll Steps")
plt.ylabel("Error Ratio")
plt.title("Spectral Error Distribution vs Unroll Steps")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)

# ---------------- Save + Show ----------------
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.show()

print(f"Figure saved to: {save_path}")

#%% 3d new plot
# 3D volume rendering (one sample across all timepoints)
import os
import numpy as np
import matplotlib.pyplot as plt
from skimage.measure import marching_cubes

# Assumes SyntheticTumorDataset3D is already defined
dataset = SyntheticTumorDataset3D(num_samples=80, volume_size=64, timesteps=6)

# Pick one random sample
rng = np.random.default_rng()  # rng = np.random.default_rng(42) for reproducibility
idx = rng.choice(len(dataset), size=1, replace=False)[0]

# Get sample (sequence of 6 timepoints)
x, y, meta = dataset[idx]  # x has shape (5, 64, 64, 64), y is target (64, 64, 64)

# Append y to make 6 timepoints
sequence = list(x.numpy()) + [y.numpy()]

# Create 2x3 grid figure (for 6 timepoints t=0...5)
fig = plt.figure(figsize=(18, 10))
fig.patch.set_facecolor("white")

for t, vol in enumerate(sequence):
    # Adaptive isosurface threshold
    level = float(np.clip(np.quantile(vol, 0.60), 0.1, 0.8))

    verts, faces, normals, values = marching_cubes(vol, level=level, spacing=(1.0, 1.0, 1.0))

    ax = fig.add_subplot(2, 3, t+1, projection="3d")
    ax.plot_trisurf(
        verts[:, 0], verts[:, 1], faces, verts[:, 2],
        linewidth=0.05, antialiased=True,
        color="whitesmoke", edgecolor="none", alpha=1.0
    )

    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=20, azim=35)

    # Hide axes
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_title(f"t = {t}")

plt.suptitle("Isosurface Visualization of One Random Sample Across Timesteps (t=0...5)", fontsize=18)
plt.tight_layout()

# Save figure
output_dir = "figures"
os.makedirs(output_dir, exist_ok=True)
rend_path = os.path.join(output_dir, "sample_across_timesteps.png")
plt.savefig(rend_path, dpi=150, bbox_inches="tight")
plt.show()

print(f"Saved: {rend_path}")

#%%
# %% Drift of ||psi|| vs unroll steps (absolute drift + quantiles) — complete script
import os, math, numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
import pandas as pd

# ================ Synthetic 3D Dataset ================
class SyntheticTumorDataset3D(Dataset):
    """
    Returns:
      x: FloatTensor [5, D, H, W]  (five frames t=0..4, normalized if normalize=True)
      y: FloatTensor [D, H, W]     (target at t=5)
    """
    def __init__(self, num_samples=40, volume_size=32, timesteps=6, normalize=True):
        self.num_samples = num_samples
        self.volume_size = volume_size
        self.timesteps = timesteps
        self.normalize = normalize

    def generate_tumor_volume(self, t, growth_rate, rotation_speed, irregularity, center_shift):
        V = self.volume_size
        x = np.linspace(-V//2, V//2, V)
        y = np.linspace(-V//2, V//2, V)
        z = np.linspace(-V//2, V//2, V)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

        cx, cy, cz = center_shift
        radius = 8 + t * growth_rate
        theta = np.arctan2(Y - cy, X - cx)
        phi   = np.arctan2(Z - cz, np.sqrt((X - cx)**2 + (Y - cy)**2))
        perturbation = irregularity * np.sin(3 * (theta + rotation_speed * t)) * np.cos(2 * phi)

        effective_radius = radius * (1 + perturbation)
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2 + (Z - cz)**2)
        volume = np.exp(-((dist - effective_radius) ** 2) / 5.0)
        return gaussian_filter(volume, sigma=1.5)

    def __len__(self): return self.num_samples

    def __getitem__(self, idx):
        growth_rate    = np.random.uniform(1.0, 2.5)
        rotation_speed = np.random.uniform(0.1, 0.4)
        irregularity   = np.random.uniform(0.1, 0.3)
        center_shift   = np.random.uniform(-5, 5, size=3)

        seq = [self.generate_tumor_volume(t, growth_rate, rotation_speed, irregularity, center_shift)
               for t in range(self.timesteps)]
        x = np.stack(seq[:5], axis=0)   # [5,D,H,W]
        y = seq[5]                      # [D,H,W]

        if self.normalize:
            mx = max(x.max(), y.max(), 1e-8)
            x = x / mx
            y = y / mx

        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

# ================ Model ================
class DeepConvBlock3D(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_c, out_c, 3, padding=1), nn.BatchNorm3d(out_c), nn.ReLU(inplace=True),
            nn.Conv3d(out_c, out_c, 3, padding=1), nn.BatchNorm3d(out_c), nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.block(x)

class DeepSchrodingerNet3D(nn.Module):
    def __init__(self, in_channels=5, dt=0.01):
        super().__init__()
        self.encoder = nn.Sequential(
            DeepConvBlock3D(in_channels, 16),
            DeepConvBlock3D(16, 32),
            DeepConvBlock3D(32, 64),
        )
        self.amp   = nn.Conv3d(64, 1, 1)
        self.phase = nn.Conv3d(64, 1, 1)
        self.V     = nn.Conv3d(64, 1, 1)
        self.dt = dt

    @staticmethod
    def _laplacian_periodic(x):
        # x: [B,1,D,H,W] complex
        return (
            -6 * x
            + torch.roll(x,  1, 2) + torch.roll(x, -1, 2)
            + torch.roll(x,  1, 3) + torch.roll(x, -1, 3)
            + torch.roll(x,  1, 4) + torch.roll(x, -1, 4)
        )

    def step(self, psi, V):
        # Predictor–corrector (approx. Crank–Nicolson)
        Hpsi     = -0.5 * self._laplacian_periodic(psi) + V * psi
        psi_rhs  = psi + 0.5j * self.dt * Hpsi
        Hpsi_rhs = -0.5 * self._laplacian_periodic(psi_rhs) + V * psi_rhs
        return psi + 0.5j * self.dt * Hpsi_rhs

    def encode_latents(self, x):
        """
        x: [B,C,D,H,W] real
        returns:
          psi0: [B,1,D,H,W] complex
          V   : [B,1,D,H,W] real (bounded)
        """
        feat  = self.encoder(x)
        amp   = F.relu(self.amp(feat))
        phase = torch.tanh(self.phase(feat)) * math.pi
        V     = torch.tanh(self.V(feat))
        psi0  = amp * torch.exp(1j * phase)
        return psi0, V

# ================ Drift utilities ================
def psi_norm2(psi):
    # per-sample L2 norm squared over spatial dims + channel
    return torch.sum(torch.abs(psi)**2, dim=(1,2,3,4))

@torch.no_grad()
def collect_abs_drift_samples(model, loader, steps_list, max_samples=20, device="cpu", use_float64=False):
    """
    For each sample, build psi0 from encoder, evolve psi for S steps, measure ABSOLUTE % drift:
      100 * |(||psi_S||^2 - ||psi_0||^2) / ||psi_0||^2|
    Returns dict: {S: list of absolute drifts (%) across samples}
    """
    results_abs = {S: [] for S in steps_list}
    n_seen = 0
    for batch in loader:
        x = batch[0]
        # Ensure [B, C, D, H, W]
        if x.ndim == 4:  # [C,D,H,W]
            x = x.unsqueeze(0)
        x = x.to(device)

        psi0, V = model.encode_latents(x)
        if use_float64:
            psi0 = psi0.to(torch.complex128)
            V    = V.to(torch.float64)

        n0 = psi_norm2(psi0)  # [B]
        for S in steps_list:
            psi = psi0.clone()
            for _ in range(S):
                psi = model.step(psi, V)
            nS = psi_norm2(psi)
            drift_signed = (nS - n0) / (n0 + 1e-12) * 100.0
            drift_abs    = torch.abs(drift_signed)
            results_abs[S].extend(drift_abs.detach().cpu().numpy().tolist())

        n_seen += x.shape[0]
        if n_seen >= max_samples:
            break
    return results_abs

def summarize_quantiles(drift_abs_dict, quantiles=(0.5, 0.9, 0.95)):
    """
    Returns a DataFrame with mean, std, and requested quantiles for each S.
    """
    rows = []
    for S, vals in drift_abs_dict.items():
        arr = np.asarray(vals, dtype=float)
        mean = float(np.mean(arr)) if arr.size else float('nan')
        std  = float(np.std(arr))  if arr.size else float('nan')
        qvals = np.quantile(arr, quantiles) if arr.size else [float('nan')]*len(quantiles)
        row = {"unroll_steps": S, "mean_abs_drift_%": mean, "std_abs_drift_%": std}
        for q, v in zip(quantiles, qvals):
            row[f"q{int(q*100)}_abs_drift_%"] = float(v)
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("unroll_steps")
    return df

# ================ Main ================
if __name__ == "__main__":
    output_dir = "output_drift"
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data & model
    test_set = SyntheticTumorDataset3D(num_samples=60, volume_size=32, timesteps=6, normalize=True)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0)

    model = DeepSchrodingerNet3D(in_channels=5, dt=0.01).to(device).eval()

    # Diagnostic settings (adjust to probe drift more strongly)
    steps_list = [1, 5, 10, 20, 50, 100]
    use_float64 = False   # set True to reduce numerical noise in measurement
    max_samples = 30      # increase for tighter confidence bands

    # Collect absolute drifts
    drift_abs = collect_abs_drift_samples(
        model, test_loader, steps_list,
        max_samples=max_samples, device=device, use_float64=use_float64
    )

    # Summarize: mean, std, median (q50), q90, q95
    summary_df = summarize_quantiles(drift_abs, quantiles=(0.5, 0.9, 0.95))
    print(summary_df.to_string(index=False))

    # Save CSV
    csv_path = os.path.join(output_dir, "psi_norm_abs_drift_summary.csv")
    summary_df.to_csv(csv_path, index=False)
    print("Saved CSV:", csv_path)

    # Plot: mean abs drift with error bars (std) + band for q50–q95
    steps = summary_df["unroll_steps"].values
    means = summary_df["mean_abs_drift_%"].values
    stds  = summary_df["std_abs_drift_%"].values
    med   = summary_df["q50_abs_drift_%"].values
    q90   = summary_df["q90_abs_drift_%"].values
    q95   = summary_df["q95_abs_drift_%"].values

    plt.figure(figsize=(6,4))
    # errorbar for mean ± std
    plt.errorbar(steps, means, yerr=stds, fmt='-o', label='Mean ± std')
    # shaded quantile band between median and q95
    plt.fill_between(steps, med, q95, alpha=0.2, label='Median–q95 band')
    # cosmetic line at zero
    plt.axhline(0.0, linestyle='--', color='gray', linewidth=1)

    plt.xlabel("Unroll steps")
    plt.ylabel("Absolute drift of $\\|\\psi\\|^2$ (%)")
    plt.title("Absolute norm drift vs. unroll depth (mean/quantiles)")
    plt.tight_layout()

    plot_path = os.path.join(output_dir, "psi_norm_abs_drift_vs_unroll.png")
    plt.savefig(plot_path, dpi=150)
    plt.show()
    print("Saved plot:", plot_path)

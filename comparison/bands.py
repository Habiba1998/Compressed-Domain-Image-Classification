import time
import numpy as np
import torch
import torch.nn as nn


def create_8x8_band_mask(band_type="low", device="cpu"):
    zigzag_indices = [
        (0,0), (0,1), (1,0), (2,0), (1,1), (0,2), (0,3), (1,2),
        (2,1), (3,0), (4,0), (3,1), (2,2), (1,3), (0,4), (0,5),
        (1,4), (2,3), (3,2), (4,1), (5,0), (6,0), (5,1), (4,2),
        (3,3), (2,4), (1,5), (0,6), (0,7), (1,6), (2,5), (3,4),
        (4,3), (5,2), (6,1), (7,0), (7,1), (6,2), (5,3), (4,4),
        (3,5), (2,6), (1,7), (2,7), (3,6), (4,5), (5,4), (6,3),
        (7,2), (7,3), (6,4), (5,5), (4,6), (3,7), (4,7), (5,6),
        (6,5), (7,4), (7,5), (6,6), (5,7), (6,7), (7,6), (7,7)
    ]

    if band_type == "low":
        selected = zigzag_indices[:10]
    elif band_type == "mid":
        selected = zigzag_indices[10:28]
    elif band_type == "high":
        selected = zigzag_indices[28:]
    elif band_type == "all":
        selected = zigzag_indices
    else:
        raise ValueError("band_type must be one of: 'low', 'mid', 'high', 'all'")

    mask_8x8 = torch.zeros((8, 8), dtype=torch.float32, device=device)
    for r, c in selected:
        mask_8x8[r, c] = 1.0
    return mask_8x8



def make_masked_dct_loader(g, prep, band_type="all", batch_size=256, device="cuda"):
    mask_8x8 = create_8x8_band_mask(band_type=band_type, device=device)
    mask_64 = mask_8x8.reshape(1, 64, 1, 1)

    n = g["yte"].shape[0]
    with torch.no_grad():
        for i in range(0, n, batch_size):
        
            y_raw = g["Yte"][i:i + batch_size].float() * mask_64
            cb_raw = g["Cbte"][i:i + batch_size].float() * mask_64
            cr_raw = g["Crte"][i:i + batch_size].float() * mask_64
            targets = g["yte"][i:i + batch_size]

         
            y_in, cb_in, cr_in = prep(y_raw, cb_raw, cr_raw, train=False)
            yield (y_in, cb_in, cr_in), targets


@torch.no_grad()
def calculate_accuracy(model, data_loader, device="cuda"):
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    use_amp = (device.type == "cuda")

    correct = 0
    total = 0

    for (y, cb, cr), targets in data_loader:
        y, cb, cr = y.to(device), cb.to(device), cr.to(device)
        targets = targets.to(device)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(y, cb, cr)

        _, predicted = torch.max(outputs, dim=1)
        total += targets.size(0)
        correct += (predicted == targets).sum().item()

    return (correct / total) * 100.0 if total > 0 else 0.0


def run_ablation(data, ckpt_path=CKPT_PATH, batch_size=256, device=DEVICE):
    device_obj = torch.device(device)
    g, prep = setup_gpu_data(data, device, noise_std=0.0, block_drop=0.0)

    eval_model = build_model(len(data["classes"]), img_size=IMG_SIZE, wf=WF, device=device, verbose=False)
    ckpt = torch.load(ckpt_path, map_location=device_obj)
    eval_model.load_state_dict(ckpt["model"])
    eval_model.eval()

    print("\n=== Student C: DCT Frequency Band Ablation (CIFAR-10) ===")
    ablation_results = {}
    for band in ["all", "low", "mid", "high"]:
        loader = make_masked_dct_loader(g, prep, band_type=band, batch_size=batch_size, device=device)
        acc = calculate_accuracy(eval_model, loader, device=device)
        non_zero = int((create_8x8_band_mask(band) != 0).sum().item())
        ablation_results[band] = round(acc, 2)
        print(f"Band [{band:4s}] ({non_zero:2d}/64 coeffs) -> Top-1 Accuracy: {acc:6.2f}%")

    return ablation_results

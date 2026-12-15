import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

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



def make_masked_loader(dct_loader, band_type, batch_size=64, device="cpu"):
    mask_8x8 = create_8x8_band_mask(band_type=band_type, device=device)
    with torch.no_grad():
        for inputs, targets in dct_loader:
            _, _, h, w = inputs.shape
            assert h % 8 == 0 and w % 8 == 0, "Height and width must be multiples of 8"
            tiled_mask = mask_8x8.repeat(1, 1, h // 8, w // 8).unsqueeze(0)
            masked_inputs = inputs.to(device) * tiled_mask
            yield masked_inputs, targets.to(device)


@torch.no_grad()
def calculate_accuracy(model, data_loader, device="cpu"):
    device = torch.device(device)
    model = model.to(device)
    model.eval()

    correct = 0
    total = 0

    for inputs, targets in data_loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        outputs = model(inputs)
        if isinstance(outputs, tuple):
            outputs = outputs[0]

        _, predicted = torch.max(outputs, dim=1)
        total += targets.size(0)
        correct += (predicted == targets).sum().item()

    if total == 0:
        return 0.0

    return (correct / total) * 100.0

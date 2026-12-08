import torch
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
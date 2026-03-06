import torch
import os

def save_checkpoint(model, optimizer, x_normalizer, y_normalizer, epoch, val_loss, path="fno_jit_checkpoint.pth"):
    """
    Saves a comprehensive checkpoint. 
    Uses .detach() and .item() to break the autograd graph, which prevents 
    PicklingErrors in interactive environments (Jupyter/Notebooks).
    """
    print(f"Saving checkpoint to {path}...")
    
    # Extract only the raw scalar value for loss to prevent pickling the grad_fn graph
    loss_value = val_loss.item() if torch.is_tensor(val_loss) else val_loss

    # Extract tensors and explicitly detach them from any computation graph
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'x_norm_state': {
            'mean': x_normalizer.mean.detach().cpu().clone(), 
            'std': x_normalizer.std.detach().cpu().clone()
        },
        'y_norm_state': {
            'mean': y_normalizer.mean.detach().cpu().clone(), 
            'std': y_normalizer.std.detach().cpu().clone()
        },
        'val_loss': loss_value,
        'config': {
            'modes1': int(model.modes1),
            'modes2': int(model.modes2),
            'width': int(model.width)
        }
    }
    
    # We use a try-except block to provide a clear error message if the environment is still messy
    try:
        torch.save(checkpoint, path)
        print(f"Successfully saved to {path}")
    except Exception as e:
        print(f"Save failed due to environment state: {e}")
        print("Tip: If you re-defined your classes, try restarting the kernel or 'Deep Copying' your normalizers.")

def load_checkpoint(path, device, normalizer_class):
    """
    Loads everything needed to resume training or perform inference.
    
    Args:
        path: path to the .pth file
        device: torch.device
        normalizer_class: The class definition for your normalizer (e.g., UnitGaussianNormalizer)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"No checkpoint found at {path}")

    print(f"Loading checkpoint from {path}...")
    checkpoint = torch.load(path, map_location=device)
    
    config = checkpoint['config']
    
    # Reconstruct normalizers by creating a dummy and injecting saved tensors
    dummy_tensor = torch.zeros(1, 1, 1, 2)
    
    x_norm = normalizer_class(dummy_tensor)
    x_norm.mean = checkpoint['x_norm_state']['mean'].to(device)
    x_norm.std = checkpoint['x_norm_state']['std'].to(device)
    
    y_norm = normalizer_class(dummy_tensor)
    y_norm.mean = checkpoint['y_norm_state']['mean'].to(device)
    y_norm.std = checkpoint['y_norm_state']['std'].to(device)
    
    return checkpoint, x_norm, y_norm, config

# --- EXAMPLE USAGE IN YOUR TRAINING LOOP ---
"""
# After training loop finishes:
save_checkpoint(
    model=model,
    optimizer=optimizer,
    x_normalizer=x_normalizer,
    y_normalizer=y_normalizer,
    epoch=epoch,
    val_loss=avg_val_err,
    path="gs_fno_model_v1.pth"
)

# To load later:
checkpoint, x_normalizer, y_normalizer, config = load_checkpoint("gs_fno_model_v1.pth", device)
model = FNO2d(modes1=config['modes1'], modes2=config['modes2'], width=config['width']).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
"""
import os
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

class GrayScottDataManager:
    """
    Handles generation, saving, and loading of Gray-Scott trajectories.
    Designed for JiT/Flow models by providing snapshots along the evolution path.
    """
    def __init__(self, filename="gs_trajectories_val.npz", size=64, num_samples=1000, num_frames=11, steps_per_frame=80):
        # Default: 11 frames (t=0 + 10 steps) * 80 steps/frame = 800 total steps
        self.filename = filename
        self.size = size
        self.num_samples = num_samples
        self.num_frames = num_frames
        self.steps_per_frame = steps_per_frame
        self.data = None

    def solve_gs_trajectory(self):
        """Simulates one Gray-Scott trajectory and returns all frames."""
        u, v = np.ones((self.size, self.size)), np.zeros((self.size, self.size))
        # Random initial blobs
        for _ in range(np.random.randint(2, 5)):
            r = np.random.randint(3, 8)
            cx, cy = np.random.randint(r, self.size-r, 2)
            u[cx-r:cx+r, cy-r:cy+r], v[cx-r:cx+r, cy-r:cy+r] = 0.5, 0.25
        
        dt, Du, Dv, F, k = 1.0, 0.16, 0.08, 0.035, 0.06
        trajectory = []
        
        # Capture the initial state (Step 0)
        trajectory.append(np.stack([u.copy(), v.copy()], axis=-1))
        
        # Evolve and capture frames
        for _ in range(self.num_frames - 1):
            for _ in range(self.steps_per_frame):
                lu = (np.roll(u,1,0)+np.roll(u,-1,0)+np.roll(u,1,1)+np.roll(u,-1,1)-4*u)
                lv = (np.roll(v,1,0)+np.roll(v,-1,0)+np.roll(v,1,1)+np.roll(v,-1,1)-4*v)
                uv2 = u*v**2
                u += (Du*lu - uv2 + F*(1-u))*dt
                v += (Dv*lv + uv2 - (F+k)*v)*dt
            trajectory.append(np.stack([u.copy(), v.copy()], axis=-1))
            
        return np.array(trajectory)

    def generate_and_save(self):
        """Generates the full dataset and saves to a compressed file."""
        print(f"Generating {self.num_samples} trajectories...")
        print(f"Total evolution per sample: {(self.num_frames-1) * self.steps_per_frame} steps.")
        
        all_trajectories = []
        for _ in tqdm(range(self.num_samples)):
            all_trajectories.append(self.solve_gs_trajectory())
        
        all_trajectories = np.array(all_trajectories, dtype=np.float32)
        
        print(f"Saving dataset to {self.filename}...")
        np.savez_compressed(self.filename, trajectories=all_trajectories)
        self.data = all_trajectories
        return all_trajectories

    def load_or_generate(self):
        """Loads data from disk if it exists, otherwise generates it."""
        if os.path.exists(self.filename):
            print(f"Loading existing dataset from {self.filename}...")
            with np.load(self.filename) as data:
                self.data = data['trajectories']
            return self.data
        else:
            return self.generate_and_save()

# --- PyTorch Dataset Wrapper ---

class TrajectoryDataset(Dataset):
    def __init__(self, data):
        # data shape: (N, T, H, W, C)
        self.trajectories = torch.tensor(data)

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        # Return initial state x0 and the rest of the sequence x1...xT
        # x0 shape: (H, W, C)
        # traj shape: (num_frames-1, H, W, C)
        return self.trajectories[idx, 0], self.trajectories[idx, 1:]

# --- USAGE EXAMPLE ---
if __name__ == "__main__":
    # Configure for 800 steps total
    manager = GrayScottDataManager(num_samples=200, num_frames=41, steps_per_frame=20)
    
    dataset_np = manager.load_or_generate()
    dataset = TrajectoryDataset(dataset_np)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    print(f"Dataset ready. Total trajectories: {len(dataset)}")
    x0, xtrajectory = next(iter(loader))
    
    # Validation of the logic:
    print(f"Initial state shape: {x0.shape}") 
    print(f"Remaining trajectory frames: {xtrajectory.shape[1]}") 
    print(f"Final frame (Step 800) shape: {xtrajectory[:, -1].shape}")
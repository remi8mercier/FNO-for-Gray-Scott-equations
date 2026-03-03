# **JiT-FNO: Jump-to-Image Fourier Neural Operator for Gray-Scott Reaction-Diffusion**

This project implements a high-performance Fourier Neural Operator (FNO) designed to predict the long-term evolution of the Gray-Scott Reaction-Diffusion system.

Unlike traditional autoregressive models that suffer from cumulative error drift, this repository utilizes a Jump-to-Image Transformation (JiT) with Velocity Mapping. This allows the model to predict the final steady-state or complex pattern of the PDE from any intermediate time-step in a single "one-shot" forward pass.

## **🚀 Key Features**

- **Neural Operator Architecture:** Uses 2D Spectral Convolutions to learn mappings between infinite-dimensional functional spaces, ensuring resolution independence.

- **JiT-Velocity Mapping:** Implements the "Jump-to-Image" principle. Instead of learning $x_t \to x_{t+1}$, the model learns the velocity field pointing towards the target $x_1$.

- **Spectral Dropout:** A specialized regularization technique that randomly masks Fourier modes during training to prevent the model from "memorizing" specific training spectral signatures.

- **Physics-Informed Weighting:** Uses a stabilized weighting function $w(t) = (1-t)^2$ to cancel singularities in velocity space and focus the model on meaningful structural formation.

- **Trajectory Management:** Includes a robust data manager for generating, compressing, and persisting PDE trajectories (NumPy .npz format).

## **🧪 The Physics: Gray-Scott Equations**

The system models the reaction and diffusion of two chemical species, $U$ and $V$:

$$\frac{\partial u}{\partial t} = D_u \nabla^2 u - uv^2 + F(1-u)$$

$$\frac{\partial v}{\partial t} = D_v \nabla^2 v + uv^2 - (F+k)v$$

Where:

$D_u, D_v$ are diffusion rates.

$F$ is the feed rate.

$k$ is the kill rate.

## **🧠 Model Architecture**

### **Fourier Neural Operator (FNO2d)**

The backbone is an FNO that processes input in the frequency domain. By using the Fast Fourier Transform (FFT), the model captures global spatial correlations that standard CNNs miss, making it ideal for diffusion patterns.

### **The JiT Objective**

We train the model to find the velocity $v$ such that:


$$v = \frac{x_1 - x_t}{1 - t}$$

To ensure stability, we apply a specific weighting to the loss:


$$\mathcal{L} = (1-t)^2 \| v_{pred} - v_{target} \|^2$$


This weighting is mathematically equivalent to performing MSE directly in the image space, providing the stability of the Jump-to-Image Transformation while utilizing the benefits of flow-based training.

## **📁 Project Structure**

- **data_manager.py:** Handles simulation of Gray-Scott trajectories and disk persistence.

- **fno_training_pipeline.ipynb:** Interactive Jupyter environment for training and visualization.

- **.npz files:** Compressed dataset containing simulated PDE evolutions. Not included in the repo, but can be generated with `data_manager`.

## **🛠 Usage**

1. **Generate Data**

Run the data manager file to create your training, validation, and test sets.

2. **Train the Model**

Open the notebook and initialize the FNO2d. The training loop uses a stochastic sampling of time-steps $t$ across the trajectories to ensure the model generalizes across the entire evolution path.

3. **Inference**

To predict the 800-step evolution from an initial state:

```
pred_final = model(x_initial, t=0)
```


## **📊 Results**

The model successfully generalizes to unseen initial blob configurations, producing the characteristic "labyrinth" and "fingerprint" patterns of the Gray-Scott system without the need for iterative numerical solvers.

Note: This project was developed as an exploration of Neural Operators and flow-matching techniques for solving complex non-linear PDEs.
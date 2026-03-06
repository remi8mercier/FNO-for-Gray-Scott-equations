# **FNO: Temporal Snapshot Training for Gray-Scott Reaction-Diffusion**

This is a small exploratory project using **Fourier Neural Operators (FNO)** to predict the final patterns of the Gray-Scott Reaction-Diffusion system. The primary goal is to evaluate how incorporating a temporal component $t$ can serve as a powerful form of data augmentation for training neural operators on physical systems.

## **🚀 Key Concept: Data Augmentation via Snapshots**

In standard PDE modeling, a dataset often consists of fixed pairs $(x_{initial}, x_{final})$. This project uses a **Time Component ($t$)** as an input channel to solve the mapping:

$$f_{\theta}(x_t, t) \approx x_{final}$$

By treating every intermediate frame of a simulation as a valid starting point, we effectively multiply the training data. Instead of one sample per simulation, the model learns the formation process from dozens of snapshots, making it much more robust and efficient even with a limited number of raw simulation trajectories.

## **🧪 The Physics: Gray-Scott Equations**

The model is trained on the reaction and diffusion of two chemical species, $U$ and $V$:

$$\frac{\partial u}{\partial t} = D_u \nabla^2 u - uv^2 + F(1-u)$$

$$\frac{\partial v}{\partial t} = D_v \nabla^2 v + uv^2 - (F+k)v$$

Where $D_u, D_v$ are diffusion rates, $F$ is the feed rate, and $k$ is the kill rate.

## **📁 Project Structure**

Based on the repository organization:

* **`fno_model.ipynb`**: The main notebook containing the FNO model definitions, training loops, and statistical evaluations.
* **`generate_data.py`**: A numerical solver used to generate the Gray-Scott trajectories and save them as `.npz` files.
* **`model_io.py`**: A utility script for saving and loading model checkpoints. It saves normalizer states as raw tensors to avoid pickling errors in interactive sessions.

## **🧠 Models and Evaluation**

### **Standard vs. Lean Model**

We implemented two versions of the architecture:

1. **Standard FNO:** Includes regularization like spectral dropout and normalization to stabilize learning across complex chemical gradients.
2. **Lean FNO:** A stripped-down version with less regularization.
*Observation:* In our tests, the **lean model performed slightly worse**, suggesting that a degree of regularization is necessary to generalize across different initial blob configurations.

### **Temporal Error Stats**

The project includes an evaluation suite that checks the **Relative L2 Error** at different starting timestamps $t$. This allows us to verify that the model correctly "refines" its prediction as the input state $x_t$ moves closer to the final pattern ($t \to 1$).

## **🛠 Usage**

1. **Generate Data**: Run `generate_data.py` to create the simulation trajectories.
2. **Training**: Use `fno_model.ipynb` to train the FNO using the snapshot sampling logic.
3. **Save/Load**: The notebook utilizes `model_io.py` to ensure normalizer means and standard deviations are persisted correctly along with the weights.

---

*Note: This project was developed as a small side-project about Neural Operators.*
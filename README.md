# PINN Capacitor with Fringing Effects

A **Physics-Informed Neural Network (PINN)** implementation for solving the electric potential distribution in a finite parallel plate capacitor.

## Overview

This project uses a **physics-informed neural network (PINN)** to solve **Laplace's equation**

$$
\nabla^2 \phi(x,y) = 0
$$

for the electric potential in a parallel-plate capacitor. With only the **PDE** and **boundary conditions** on the plates, the model learns both the **linear potential profile** between the plates and the **fringing effects** at the edges.

## Files

- **`data.py`** - Data generation with **adaptive sampling** and **boundary point placement**
- **`pinn_model.py`** - **Neural network model** and **training loop**
- **`utils.py`** - **Visualization functions** using **Plotly**
- **`plots/`** - Generated visualization outputs

## Requirements

```bash
pip install torch numpy plotly kaleido matplotlib
```

## Usage

1. **Generate data points**:

   ```bash
   python data.py
   ```
2. **Train the PINN model**:

   ```bash
   python pinn_model.py
   ```

The training will output **loss values** and generate **visualization plots** in the `plots/` directory.

## Physics

- **Governing Equation**: $\nabla^2 \phi = 0$ (**Laplace's equation** for electric potential)
- **Boundary Conditions**:
  - **Plates**: $\phi = 0$ (bottom), $\phi = V_0$ (top)
  - **Outer boundaries**: $\frac{\partial \phi}{\partial n} = 0$ (**Neumann conditions**)

## Results

![PINN Results](plots/pinn_results_50_50.png)

- **Left plot**: **Equipotential contour lines** with clear **fringing effects**
- **Right plot**: **Electric field vectors** showing **field direction** and **strength**
-

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os

from data import CapacitorDataGenerator
from utils import visualize_results

class PINN_Model(nn.Module):
    def __init__(self, layers=[2, 64, 64, 64, 1]):
        super(PINN_Model, self).__init__()
        
        self.layers = nn.ModuleList()
        for i in range(len(layers)-1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))
        
        self.activation = torch.tanh

    def forward(self, x):
        # forward pass
        for i in range(len(self.layers)-1):
            x = self.activation(self.layers[i](x))
        return self.layers[-1](x)  # output phi(x,y)

# Data preparation

data_gen = CapacitorDataGenerator()
data_gen.generate_all_data()

model = PINN_Model()

# Define loss function using Poisson's equation
def pde_loss(model, data_gen):
    coord = torch.tensor(data_gen.collocation_points, dtype=torch.float32, requires_grad=True)
    phi = model(coord)
    
    # Compute first derivatives
    phi_x = torch.autograd.grad(phi, coord, grad_outputs=torch.ones_like(phi), 
                               create_graph=True, retain_graph=True)[0][:, 0:1]
    phi_y = torch.autograd.grad(phi, coord, grad_outputs=torch.ones_like(phi), 
                               create_graph=True, retain_graph=True)[0][:, 1:2]
    
    # Compute second derivatives
    phi_xx = torch.autograd.grad(phi_x, coord, grad_outputs=torch.ones_like(phi_x), 
                                create_graph=True, retain_graph=True)[0][:, 0:1]
    phi_yy = torch.autograd.grad(phi_y, coord, grad_outputs=torch.ones_like(phi_y), 
                                create_graph=True)[0][:, 1:2]
    
    # Poisson's equation: ∇²φ = 0 (Laplacian = 0)
    return torch.mean((phi_xx + phi_yy)**2)

def bc_loss(model, data_gen):
    # Dirichlet boundary conditions on plates (fixed potentials)
    bottom_plate = torch.tensor(data_gen.bottom_plate, dtype=torch.float32, requires_grad=True)
    top_plate = torch.tensor(data_gen.top_plate, dtype=torch.float32, requires_grad=True)
    bottom_plate_phi = model(bottom_plate)
    top_plate_phi = model(top_plate)
    
    # Dirichlet loss for plates (strong enforcement)
    dirichlet_loss = torch.mean((bottom_plate_phi - 0.0)**2 + (top_plate_phi - data_gen.V0)**2)
    
    # Neumann boundary conditions on outer boundaries (∂φ/∂n = 0)
    outer_boundary = torch.tensor(data_gen.outer_boundary, dtype=torch.float32, requires_grad=True)
    phi_outer = model(outer_boundary)
    
    # Compute normal derivatives on outer boundaries
    phi_grad = torch.autograd.grad(phi_outer, outer_boundary, 
                                  grad_outputs=torch.ones_like(phi_outer), 
                                  create_graph=True, retain_graph=True)[0]
    
    # Normal vectors for each boundary
    x_min, x_max, y_min, y_max = data_gen.bbox
    neumann_loss = 0.0
    
    # Left boundary (x = x_min): normal = (-1, 0)
    left_mask = torch.abs(outer_boundary[:, 0] - x_min) < 1e-6
    if left_mask.any():
        left_grad = phi_grad[left_mask, 0]  # ∂φ/∂x
        neumann_loss += torch.mean(left_grad**2)
    
    # Right boundary (x = x_max): normal = (1, 0)
    right_mask = torch.abs(outer_boundary[:, 0] - x_max) < 1e-6
    if right_mask.any():
        right_grad = phi_grad[right_mask, 0]  # ∂φ/∂x
        neumann_loss += torch.mean(right_grad**2)
    
    # Bottom boundary (y = y_min): normal = (0, -1)
    bottom_mask = torch.abs(outer_boundary[:, 1] - y_min) < 1e-6
    if bottom_mask.any():
        bottom_grad = phi_grad[bottom_mask, 1]  # ∂φ/∂y
        neumann_loss += torch.mean(bottom_grad**2)
    
    # Top boundary (y = y_max): normal = (0, 1)
    top_mask = torch.abs(outer_boundary[:, 1] - y_max) < 1e-6
    if top_mask.any():
        top_grad = phi_grad[top_mask, 1]  # ∂φ/∂y
        neumann_loss += torch.mean(top_grad**2)
    
    return dirichlet_loss + neumann_loss
    
def total_loss(model, data_gen, lambda_pde = 2.0, lambda_bc = 1.0):
    """
    Total loss with adjusted weights for better fringing effects.
    Higher lambda_bc ensures plates maintain fixed potentials while allowing
    natural field decay at outer boundaries.
    """
    return lambda_pde * pde_loss(model, data_gen) + lambda_bc * bc_loss(model, data_gen)

# Training loop
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
for i in range(1000):
    loss = total_loss(model, data_gen)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if i % 100 == 0:
        print(f"Iteration {i}, Loss: {loss.item()}")

# Visualization predictions
print("Training complete")
print("Total loss: ", total_loss(model, data_gen))
print("PDE loss: ", pde_loss(model, data_gen))
print("BC loss: ", bc_loss(model, data_gen))

# Visualize the results
visualize_results(model, data_gen, save_plot=True)
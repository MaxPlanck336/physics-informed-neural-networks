import torch
import torch.nn as nn
import numpy as np

from data_generator import DataGenerator
from plotting_utils import create_pinn_visualization

# Define capacitor
L = 4
D = 1.0
V0 = 5

# Define points for training
BBOX = [-7.0, 7.0, -5.0, 5.0] # x_min, x_max, y_min, y_max
N_TRAIN_POINTS = 15000
N_BOUNDARY_POINTS = 200
N_DIRICHLET_POINTS = 500

data_gen = DataGenerator(BBOX, N_TRAIN_POINTS, N_BOUNDARY_POINTS, N_DIRICHLET_POINTS, L, D, V0)
# data_gen.visualize()

# Define the model
class PINN(nn.Module):
    "Defines a Neural Network with Physics-Informed Neural Network (PINN) architecture"
    
    def __init__(self, N_INPUT, N_OUTPUT, N_HIDDEN, N_LAYERS):
        """
        Parameters:
        -----------
        N_INPUT : int
            Number of input features
        N_OUTPUT : int
            Number of output features
        N_HIDDEN : int
            Number of hidden units
        N_LAYERS : int
            Number of hidden layers
        """
        super().__init__()
        activation = nn.Tanh
        self.input_layer = nn.Sequential(*[
                        nn.Linear(N_INPUT, N_HIDDEN),
                        activation()])
        self.hidden_layers = nn.Sequential(*[
                        nn.Sequential(*[
                            nn.Linear(N_HIDDEN, N_HIDDEN),
                            activation()]) for _ in range(N_LAYERS-1)])
        self.output_layer = nn.Linear(N_HIDDEN, N_OUTPUT)
        
    def forward(self, x):
        # Apply symmetry: predict only for top half, then reflect to bottom half with sign flip
        x_sym = x.clone()
        
        # For points in bottom half (y < 0), reflect to top half
        bottom_mask = x_sym[:, 1] <= 0
        x_sym[bottom_mask, 1] = -x_sym[bottom_mask, 1]  # Reflect y coordinate
        
        # Forward pass on the symmetric coordinates
        x_sym = self.input_layer(x_sym)
        x_sym = self.hidden_layers(x_sym)
        x_sym = self.output_layer(x_sym)
        
        # Apply sign flip for bottom half
        x_sym[bottom_mask] = -x_sym[bottom_mask]
        
        return x_sym


def compute_loss(model, data_gen, V0):
    """Compute the total loss for the PINN model"""
    
    # PDE loss
    train_tensor = torch.tensor(data_gen.train_points, dtype=torch.float32, requires_grad=True)
    phi_pred_train = model(train_tensor)
    dx_phi_pred = torch.autograd.grad(phi_pred_train, train_tensor, grad_outputs=torch.ones_like(phi_pred_train), create_graph=True)[0][:, 0:1]
    dy_phi_pred = torch.autograd.grad(phi_pred_train, train_tensor, grad_outputs=torch.ones_like(phi_pred_train), create_graph=True)[0][:, 1:2]
    dxx_phi_pred = torch.autograd.grad(dx_phi_pred, train_tensor, grad_outputs=torch.ones_like(dx_phi_pred), create_graph=True)[0][:, 0:1]
    dyy_phi_pred = torch.autograd.grad(dy_phi_pred, train_tensor, grad_outputs=torch.ones_like(dy_phi_pred), create_graph=True)[0][:, 1:2]
    pde_loss = torch.mean((dxx_phi_pred + dyy_phi_pred)**2)
    
    # Dirichlet loss - Top plate
    top_plate_tensor = torch.tensor(data_gen.top_plate, dtype=torch.float32, requires_grad=True)
    phi_pred_top_plate = model(top_plate_tensor)
    top_plate_loss = torch.mean((phi_pred_top_plate - V0)**2)
    
    # Dirichlet loss - Bottom plate
    bottom_plate_tensor = torch.tensor(data_gen.bottom_plate, dtype=torch.float32, requires_grad=True)
    phi_pred_bottom_plate = model(bottom_plate_tensor)
    bottom_plate_loss = torch.mean((phi_pred_bottom_plate + V0)**2)
    
    # Center line loss - enforce φ = 0 at y = 0
    center_line_x = np.linspace(BBOX[0], BBOX[1], N_DIRICHLET_POINTS)
    center_line_points = np.column_stack([center_line_x, np.zeros_like(center_line_x)])
    center_line_tensor = torch.tensor(center_line_points, dtype=torch.float32, requires_grad=True)
    phi_pred_center_line = model(center_line_tensor)
    center_line_loss = torch.mean(phi_pred_center_line**2)

    # Far field loss
    far_field_tensor = torch.tensor(data_gen.far_field_points, dtype=torch.float32, requires_grad=True)
    phi_pred_far_field = model(far_field_tensor)
    far_field_loss = torch.mean(phi_pred_far_field**2)

    # Loss weights
    w_pde = 5.0
    w_plate = 1.0
    w_center_line = 1.0
    w_far_field = 1.0
    
    total_loss = (w_pde * pde_loss + 
                  w_plate * top_plate_loss + 
                  w_center_line * center_line_loss + 
                  w_far_field * far_field_loss)
    
    return total_loss, pde_loss, top_plate_loss, bottom_plate_loss, center_line_loss, far_field_loss


EPOCHS = 1000

model = PINN(N_INPUT=2, N_OUTPUT=1, N_HIDDEN=64, N_LAYERS=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
torch.manual_seed(42)

for i in range(EPOCHS):
    optimizer.zero_grad()
    
    # Compute loss using the extracted function
    loss, pde_loss, top_plate_loss, bottom_plate_loss, center_line_loss, far_field_loss = compute_loss(model, data_gen, V0)

    loss.backward()
    optimizer.step()

    if i % 50 == 0:
        print(f"Iteration {i}, Total Loss: {loss.item()}")
        print(f"PDE Loss: {pde_loss.item()}")
        print(f"Top Plate Loss: {top_plate_loss.item()}")
        print(f"Bottom Plate Loss: {bottom_plate_loss.item()}")
        print(f"Center Line Loss: {center_line_loss.item()}")
        print(f"Far Field Loss: {far_field_loss.item()}")
        print("--------------------------------")

# Create visualization using the plotting utility
fig = create_pinn_visualization(model, data_gen, BBOX, "plots/pinn_results.html")

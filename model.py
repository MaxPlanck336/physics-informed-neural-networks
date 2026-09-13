import torch
import torch.nn as nn
import numpy as np
import plotly.graph_objects as go

from data_generator import DataGenerator

# Define capacitor
L = 1
D = 0.5
V0 = 1

# Define points for training
BBOX = [-3.0, 3.0, 5.0, -5.0] # x_min, x_max, y_min, y_max
N_TRAIN_POINTS = 15000
N_BOUNDARY_POINTS = 200
N_DIRICHLET_POINTS = 500

data_gen = DataGenerator(BBOX, N_TRAIN_POINTS, N_BOUNDARY_POINTS, N_DIRICHLET_POINTS, L, D, V0)
data_gen.visualize()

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
        self.output_layer = nn.Sequential(*[
                        nn.Linear(N_HIDDEN, N_OUTPUT),
                        activation()])
        
    def forward(self, x):
        # Apply symmetry: predict only for top half, then reflect to bottom half with sign flip
        x_sym = x.clone()
        
        # For points in bottom half (y < 0), reflect to top half
        bottom_mask = x_sym[:, 1] <= 0
        x_sym = x_sym.clone()  # Create a new tensor to avoid in-place operations
        x_sym[bottom_mask, 1] = -x_sym[bottom_mask, 1]  # Reflect y coordinate
        
        # Forward pass on the symmetric coordinates
        x_sym = self.input_layer(x_sym)
        x_sym = self.hidden_layers(x_sym)
        x_sym = self.output_layer(x_sym)
        
        # Apply sign flip for bottom half (non-in-place)
        result = x_sym.clone()
        result[bottom_mask] = -x_sym[bottom_mask]
        
        return result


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
    w_pde = 1.0
    w_plate = 100.0
    w_center_line = 3.0
    w_far_field = 2.0
    
    total_loss = (w_pde * pde_loss + 
                  w_plate * top_plate_loss + 
                  w_center_line * center_line_loss + 
                  w_far_field * far_field_loss)
    
    return total_loss, pde_loss, top_plate_loss, bottom_plate_loss, center_line_loss, far_field_loss


EPOCHS = 1000

model = PINN(N_INPUT=2, N_OUTPUT=1, N_HIDDEN=64, N_LAYERS=3)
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

# Create visualization with side-by-side plots
from plotly.subplots import make_subplots

x = np.linspace(BBOX[0], BBOX[1], 100)
y = np.linspace(BBOX[3], BBOX[2], 100)  # Fixed: BBOX[3] to BBOX[2] for proper y-axis
X, Y = np.meshgrid(x, y)
coord_tensor = torch.tensor(np.hstack((X.ravel().reshape(-1, 1), Y.ravel().reshape(-1, 1))), dtype=torch.float32, requires_grad=True)

# Get potential predictions
phi_pred_tensor = model(coord_tensor)
phi_pred = phi_pred_tensor.reshape(X.shape).detach().numpy()

# Calculate electric field as negative gradient of potential
# E = -∇φ
phi_grad = torch.autograd.grad(phi_pred_tensor, coord_tensor, 
                              grad_outputs=torch.ones_like(phi_pred_tensor), 
                              create_graph=True, retain_graph=True)[0]

# Reshape gradients to match grid
Ex = -phi_grad[:, 0].detach().numpy().reshape(X.shape)  # E_x = -∂φ/∂x
Ey = -phi_grad[:, 1].detach().numpy().reshape(X.shape)  # E_y = -∂φ/∂y

# Calculate electric field magnitude
E_magnitude = np.sqrt(Ex**2 + Ey**2)

# Create subplots
fig = make_subplots(
    rows=1, cols=2,
    subplot_titles=('Electric Potential φ(x,y)', 'Electric Field |E| with Direction'),
    specs=[[{"type": "heatmap"}, {"type": "heatmap"}]],
    horizontal_spacing=0.15
)

# Plot 1: Electric Potential
fig.add_trace(go.Heatmap(
    z=phi_pred,
    x=x,
    y=y,
    colorscale='RdBu',
    name='Potential',
    colorbar=dict(x=0.45, title="Potential (V)")
), row=1, col=1)

# Add capacitor plates to potential plot
fig.add_trace(go.Scatter(
    x=data_gen.top_plate[:, 0],
    y=data_gen.top_plate[:, 1],
    mode='markers',
    marker=dict(
        color='red',
        size=6,
        symbol='square'
    ),
    name=f'Top Plate (+{V0}V)',
    showlegend=True
), row=1, col=1)

fig.add_trace(go.Scatter(
    x=data_gen.bottom_plate[:, 0],
    y=data_gen.bottom_plate[:, 1],
    mode='markers',
    marker=dict(
        color='blue',
        size=6,
        symbol='square'
    ),
    name=f'Bottom Plate (-{V0}V)',
    showlegend=True
), row=1, col=1)

# Plot 2: Electric Field Magnitude Heatmap
fig.add_trace(go.Heatmap(
    z=E_magnitude,
    x=x,
    y=y,
    colorscale='Viridis',
    name='Field Magnitude',
    colorbar=dict(x=1.02, title="|E| (V/m)")
), row=1, col=2)

# Add electric field direction arrows
# Sample points for arrows (every 4th point to avoid overcrowding)
arrow_spacing = 4
arrow_x = []
arrow_y = []
arrow_dx = []
arrow_dy = []
arrow_colors = []

for i in range(0, X.shape[0], arrow_spacing):
    for j in range(0, X.shape[1], arrow_spacing):
        if E_magnitude[i, j] > 0.01:  # Only show arrows where field is significant
            # Normalize the field vector for consistent arrow length
            Ex_norm = Ex[i, j] / E_magnitude[i, j]
            Ey_norm = Ey[i, j] / E_magnitude[i, j]
            
            # Arrow length proportional to field magnitude
            max_field = np.max(E_magnitude)
            arrow_length = 0.15 * (E_magnitude[i, j] / max_field)
            
            arrow_x.append(X[i, j])
            arrow_y.append(Y[i, j])
            arrow_dx.append(Ex_norm * arrow_length)
            arrow_dy.append(Ey_norm * arrow_length)
            
            # Color based on field magnitude
            intensity = E_magnitude[i, j] / max_field
            arrow_colors.append(f'rgba(255, 0, 0, {0.3 + 0.7 * intensity})')

# Add arrows as individual line segments
for i in range(len(arrow_x)):
    fig.add_trace(
        go.Scatter(
            x=[arrow_x[i], arrow_x[i] + arrow_dx[i]],
            y=[arrow_y[i], arrow_y[i] + arrow_dy[i]],
            mode='lines',
            line=dict(color=arrow_colors[i], width=2),
            showlegend=False
        ),
        row=1, col=2
    )
    
    # Add arrowhead
    if arrow_dx[i] != 0 or arrow_dy[i] != 0:
        # Calculate arrowhead points
        head_length = 0.02
        angle = np.arctan2(arrow_dy[i], arrow_dx[i])
        
        # Arrowhead points
        head_x1 = arrow_x[i] + arrow_dx[i] - head_length * np.cos(angle - np.pi/6)
        head_y1 = arrow_y[i] + arrow_dy[i] - head_length * np.sin(angle - np.pi/6)
        head_x2 = arrow_x[i] + arrow_dx[i] - head_length * np.cos(angle + np.pi/6)
        head_y2 = arrow_y[i] + arrow_dy[i] - head_length * np.sin(angle + np.pi/6)
        
        # Add arrowhead
        fig.add_trace(
            go.Scatter(
                x=[arrow_x[i] + arrow_dx[i], head_x1, arrow_x[i] + arrow_dx[i], head_x2],
                y=[arrow_y[i] + arrow_dy[i], head_y1, arrow_y[i] + arrow_dy[i], head_y2],
                mode='lines',
                line=dict(color=arrow_colors[i], width=2),
                showlegend=False
            ),
            row=1, col=2
        )

# Add capacitor plates to field plot
fig.add_trace(go.Scatter(
    x=data_gen.top_plate[:, 0],
    y=data_gen.top_plate[:, 1],
    mode='markers',
    marker=dict(
        color='red',
        size=6,
        symbol='square'
    ),
    name='Top Plate',
    showlegend=False
), row=1, col=2)

fig.add_trace(go.Scatter(
    x=data_gen.bottom_plate[:, 0],
    y=data_gen.bottom_plate[:, 1],
    mode='markers',
    marker=dict(
        color='blue',
        size=6,
        symbol='square'
    ),
    name='Bottom Plate',
    showlegend=False
), row=1, col=2)

# Update layout
fig.update_layout(
    title='Electric Potential and Field Distribution',
    width=1600,
    height=700,
    legend=dict(
        yanchor="top",
        y=0.99,
        xanchor="left",
        x=0.01
    )
)

# Set equal aspect ratio for both subplots
fig.update_xaxes(scaleanchor="y", scaleratio=1, row=1, col=1)
fig.update_xaxes(scaleanchor="y", scaleratio=1, row=1, col=2)

fig.show()
# save as html
fig.write_html("plots/pinn_results.html")

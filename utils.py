import numpy as np
import matplotlib.pyplot as plt
import os
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

import torch

def visualize_results(model, data_gen, resolution=100, save_plot=True, filename="pinn_results.png"):
    """
    Visualize the PINN results with equipotential lines and electric field vectors.
    
    Parameters:
    -----------
    model : PINN_Model
        Trained PINN model
    data_gen : CapacitorDataGenerator
        Data generator with domain information
    resolution : int
        Resolution of the grid for visualization
    save_plot : bool
        Whether to save the plot to file
    filename : str
        Filename for the saved plot
    """
    # Create a grid for visualization
    x_min, x_max, y_min, y_max = data_gen.bbox
    x = np.linspace(x_min, x_max, resolution)
    y = np.linspace(y_min, y_max, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Flatten the grid for model prediction
    grid_points = np.column_stack([X.ravel(), Y.ravel()])
    
    # Convert to tensor and get predictions
    grid_tensor = torch.tensor(grid_points, dtype=torch.float32, requires_grad=True)
    phi_pred = model(grid_tensor)
    
    # Compute electric field (negative gradient of potential)
    phi_grad = torch.autograd.grad(phi_pred, grid_tensor, 
                                  grad_outputs=torch.ones_like(phi_pred), 
                                  create_graph=True, retain_graph=True)[0]
    
    # Convert to numpy
    phi_grid = phi_pred.detach().numpy().reshape(X.shape)
    Ex = -phi_grad[:, 0].detach().numpy().reshape(X.shape)  # E_x = -∂φ/∂x
    Ey = -phi_grad[:, 1].detach().numpy().reshape(X.shape)  # E_y = -∂φ/∂y
    
    # Create plotly figure with subplots
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Electric Potential φ(x,y)', 'Electric Field Vectors'),
        specs=[[{"type": "contour"}, {"type": "scatter"}]]
    )
    
    # Plot 1: Potential with equipotential lines
    fig.add_trace(
        go.Contour(
            x=x, y=y, z=phi_grid,
            colorscale='Viridis',
            contours=dict(
                showlines=True,
                labelfont=dict(size=12, color="white"),
            ),
            colorbar=dict(x=0.45, title="Potential φ"),
            name="Potential"
        ),
        row=1, col=1
    )
    
    # Add plate boundaries to potential plot
    L = data_gen.L
    # Add bottom plate
    fig.add_trace(
        go.Scatter(
            x=[-L/2, L/2], y=[-0.5, -0.5],
            mode='lines',
            line=dict(color="red", width=4),
            name="Bottom Plate (φ=0)",
            showlegend=True
        ),
        row=1, col=1
    )
    # Add top plate
    fig.add_trace(
        go.Scatter(
            x=[-L/2, L/2], y=[0.5, 0.5],
            mode='lines',
            line=dict(color="red", width=4),
            name="Top Plate (φ=1)",
            showlegend=True
        ),
        row=1, col=1
    )
    
    # Plot 2: Electric field vectors (subsampled for clarity)
    skip = 4  # Subsample for cleaner vector plot
    x_vec = X[::skip, ::skip]
    y_vec = Y[::skip, ::skip]
    Ex_vec = Ex[::skip, ::skip]
    Ey_vec = Ey[::skip, ::skip]
    
    # Normalize field vectors for better visualization
    field_magnitude = np.sqrt(Ex_vec**2 + Ey_vec**2)
    max_field = np.max(field_magnitude)
    if max_field > 0:
        Ex_vec = Ex_vec / max_field * 0.1  # Scale for visibility
        Ey_vec = Ey_vec / max_field * 0.1
    
    fig.add_trace(
        go.Scatter(
            x=x_vec.flatten(),
            y=y_vec.flatten(),
            mode='markers',
            marker=dict(size=1, color='lightgray'),
            showlegend=False
        ),
        row=1, col=2
    )
    
    # Add field vectors
    for i in range(x_vec.shape[0]):
        for j in range(x_vec.shape[1]):
            if field_magnitude[i, j] > 0.01 * max_field:  # Only show significant fields
                fig.add_trace(
                    go.Scatter(
                        x=[x_vec[i, j], x_vec[i, j] + Ex_vec[i, j]],
                        y=[y_vec[i, j], y_vec[i, j] + Ey_vec[i, j]],
                        mode='lines',
                        line=dict(color='red', width=2),
                        showlegend=False
                    ),
                    row=1, col=2
                )
    
    # Add plate boundaries to field plot
    fig.add_trace(
        go.Scatter(
            x=[-L/2, L/2], y=[-0.5, -0.5],
            mode='lines',
            line=dict(color="black", width=4),
            name="Bottom Plate",
            showlegend=False
        ),
        row=1, col=2
    )
    fig.add_trace(
        go.Scatter(
            x=[-L/2, L/2], y=[0.5, 0.5],
            mode='lines',
            line=dict(color="black", width=4),
            name="Top Plate",
            showlegend=False
        ),
        row=1, col=2
    )
    
    # Update layout
    fig.update_layout(
        title='PINN Solution: Capacitor with Fringing Effects',
        width=1200,
        height=600,
        showlegend=False
    )
    
    # Set equal aspect ratio
    fig.update_xaxes(scaleanchor="y", scaleratio=1, row=1, col=1)
    fig.update_xaxes(scaleanchor="y", scaleratio=1, row=1, col=2)
    
    if save_plot:
        # Create plots directory if it doesn't exist
        plots_dir = "plots"
        if not os.path.exists(plots_dir):
            os.makedirs(plots_dir)
        
        # Save plot
        plot_path = os.path.join(plots_dir, filename)
        fig.write_image(plot_path)
        print(f"Results plot saved to: {plot_path}")
    
    fig.show()
    return fig

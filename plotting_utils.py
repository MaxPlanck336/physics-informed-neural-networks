import torch
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def create_pinn_visualization(model, data_gen, bbox, output_file="plots/pinn_results.html"):
    """Create a simple visualization of the PINN results"""
    
    # Create coordinate grid
    x = np.linspace(bbox[0], bbox[1], 100)
    y = np.linspace(bbox[2], bbox[3], 100)
    X, Y = np.meshgrid(x, y)
    coord_tensor = torch.tensor(np.hstack((X.ravel().reshape(-1, 1), Y.ravel().reshape(-1, 1))), 
                               dtype=torch.float32, requires_grad=True)

    # Get potential predictions
    phi_pred_tensor = model(coord_tensor)
    phi_pred = phi_pred_tensor.reshape(X.shape).detach().numpy()

    # Calculate electric field
    phi_grad = torch.autograd.grad(phi_pred_tensor, coord_tensor, 
                                  grad_outputs=torch.ones_like(phi_pred_tensor), 
                                  create_graph=True, retain_graph=True)[0]
    Ex = -phi_grad[:, 0].detach().numpy().reshape(X.shape)
    Ey = -phi_grad[:, 1].detach().numpy().reshape(X.shape)
    E_magnitude = np.sqrt(Ex**2 + Ey**2)

    # Calculate second derivatives
    dxx_phi = torch.autograd.grad(phi_grad[:, 0:1], coord_tensor, 
                                 grad_outputs=torch.ones_like(phi_grad[:, 0:1]), 
                                 create_graph=True, retain_graph=True)[0][:, 0:1]
    dyy_phi = torch.autograd.grad(phi_grad[:, 1:2], coord_tensor, 
                                 grad_outputs=torch.ones_like(phi_grad[:, 1:2]), 
                                 create_graph=True, retain_graph=True)[0][:, 1:2]
    second_deriv_magnitude = torch.sqrt(dxx_phi**2 + dyy_phi**2)
    second_deriv_magnitude = second_deriv_magnitude.reshape(X.shape).detach().numpy()

    # Create subplots with proper spacing
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=('Electric Potential', 'Electric Field |E|', 'Second Derivatives |∇²φ|'),
        specs=[[{"type": "heatmap"}, {"type": "heatmap"}, {"type": "heatmap"}]],
        horizontal_spacing=0.05,
        column_widths=[1, 1, 1]
    )

    # Plot 1: Electric Potential
    fig.add_trace(go.Heatmap(
        z=phi_pred,
        x=x,
        y=y,
        colorscale='RdBu',
        colorbar=dict(x=0.28, title="Potential (V)", len=0.6, y=0.5, thickness=15)
    ), row=1, col=1)

    # Add capacitor plates to potential plot
    _add_capacitor_plates(fig, data_gen, row=1, col=1, show_legend=True)

    # Plot 2: Electric Field Magnitude
    fig.add_trace(go.Heatmap(
        z=E_magnitude,
        x=x,
        y=y,
        colorscale='Viridis',
        colorbar=dict(x=0.65, title="|E| (V/m)", len=0.6, y=0.5, thickness=15)
    ), row=1, col=2)

    # Add capacitor plates to field plot
    _add_capacitor_plates(fig, data_gen, row=1, col=2, show_legend=False)
    
    # Add electric field vectors to field plot
    _add_electric_field_vectors(fig, X, Y, Ex, Ey, row=1, col=2)

    # Plot 3: Second Derivatives
    fig.add_trace(go.Heatmap(
        z=second_deriv_magnitude,
        x=x,
        y=y,
        colorscale='Viridis',
        colorbar=dict(x=1.02, title="|∇²φ|", len=0.6, y=0.5, thickness=15)
    ), row=1, col=3)

    # Add capacitor plates to second derivatives plot
    _add_capacitor_plates(fig, data_gen, row=1, col=3, show_legend=False)

    # Update layout with proper sizing and margins
    fig.update_layout(
        title='PINN Results',
        width=2000,
        height=600,
        margin=dict(l=60, r=100, t=80, b=50),
        legend=dict(
            x=0.85,
            y=0.95,
            xanchor="left",
            yanchor="top",
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="black",
            borderwidth=1
        )
    )

    # Set consistent axes for all subplots
    for col in [1, 2, 3]:
        fig.update_xaxes(
            range=[bbox[0], bbox[1]], 
            row=1, col=col,
            autorange=False
        )
        fig.update_yaxes(
            range=[bbox[2], bbox[3]], 
            row=1, col=col,
            autorange=False
        )

    fig.show()
    fig.write_html(output_file)
    
    return fig


def _add_capacitor_plates(fig, data_gen, row, col, show_legend=False):
    """Add capacitor plate markers to a subplot"""
    
    # Top plate
    fig.add_trace(go.Scatter(
        x=data_gen.top_plate[:, 0],
        y=data_gen.top_plate[:, 1],
        mode='markers',
        marker=dict(
            color='red',
            size=6,
            symbol='square'
        ),
        name='Top Plate (+V₀/2)' if show_legend else 'Top Plate',
        showlegend=show_legend
    ), row=row, col=col)

    # Bottom plate
    fig.add_trace(go.Scatter(
        x=data_gen.bottom_plate[:, 0],
        y=data_gen.bottom_plate[:, 1],
        mode='markers',
        marker=dict(
            color='blue',
            size=6,
            symbol='square'
        ),
        name='Bottom Plate (-V₀/2)' if show_legend else 'Bottom Plate',
        showlegend=show_legend
    ), row=row, col=col)


def _add_electric_field_vectors(fig, X, Y, Ex, Ey, row, col, skip=8, scale=0.5):
    """Add electric field vectors to a subplot"""
    
    # Subsample the grid for cleaner visualization
    x_vectors = X[::skip, ::skip]
    y_vectors = Y[::skip, ::skip]
    ex_vectors = Ex[::skip, ::skip]
    ey_vectors = Ey[::skip, ::skip]
    
    # Normalize vectors for consistent length
    vector_lengths = np.sqrt(ex_vectors**2 + ey_vectors**2)
    max_length = np.max(vector_lengths)
    if max_length > 0:
        ex_vectors = ex_vectors / max_length * scale
        ey_vectors = ey_vectors / max_length * scale
    
    # Create vectors using quiver-like approach
    x_start = x_vectors.ravel()
    y_start = y_vectors.ravel()
    x_end = x_start + ex_vectors.ravel()
    y_end = y_start + ey_vectors.ravel()
    
    # Create line segments for arrows
    x_lines = []
    y_lines = []
    
    for i in range(len(x_start)):
        x_lines.extend([x_start[i], x_end[i], None])
        y_lines.extend([y_start[i], y_end[i], None])
    
    fig.add_trace(go.Scatter(
        x=x_lines,
        y=y_lines,
        mode='lines',
        line=dict(color='white', width=2),
        name='Electric Field Vectors',
        showlegend=False
    ), row=row, col=col)
    
    # Add arrow heads (simplified)
    arrow_x = x_end
    arrow_y = y_end
    fig.add_trace(go.Scatter(
        x=arrow_x,
        y=arrow_y,
        mode='markers',
        marker=dict(
            color='white',
            size=3,
            symbol='arrow-up'
        ),
        name='Field Direction',
        showlegend=False
    ), row=row, col=col)
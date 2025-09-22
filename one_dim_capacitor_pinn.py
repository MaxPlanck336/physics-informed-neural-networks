"""
1D Capacitor PINN Implementation

This script implements a Physics-Informed Neural Network (PINN) to solve 
the 1D capacitor problem using PyTorch and Plotly for visualization.
"""

import torch
import torch.nn as nn
import plotly.graph_objects as go
import plotly.io as pio
import numpy as np
from typing import Tuple, List

# Set plotly to open plots in browser
pio.renderers.default = "browser"


class FCN(nn.Module):
    """Fully Connected Network for PINN"""
    
    def __init__(self, N_INPUT: int, N_OUTPUT: int, N_HIDDEN: int, N_LAYERS: int):
        super().__init__()
        activation = nn.Tanh
        
        # First layer
        self.fcs = nn.Sequential(
            nn.Linear(N_INPUT, N_HIDDEN),
            activation()
        )
        
        # Hidden layers
        self.fch = nn.Sequential(*[
            nn.Sequential(
                nn.Linear(N_HIDDEN, N_HIDDEN),
                activation()
            ) for _ in range(N_LAYERS-1)
        ])
        
        # Output layer
        self.fce = nn.Linear(N_HIDDEN, N_OUTPUT)
        
    def forward(self, x):
        x = self.fcs(x)
        x = self.fch(x)
        x = self.fce(x)
        return x


class CapacitorPINN:
    """1D Capacitor PINN Solver"""
    
    def __init__(self, V0: float = 5.0, L: float = 1.0, N: int = 100, 
                 interval: Tuple[float, float] = (-2, 2), tol: float = 1e-2):
        """
        Initialize the Capacitor PINN
        
        Args:
            V0: Voltage at plates
            L: Distance between plates
            N: Number of dense points
            interval: Spatial domain interval
            tol: Tolerance for removing points near plates
        """
        self.V0 = V0
        self.L = L
        self.N = N
        self.interval = interval
        self.tol = tol
        
        # Generate data points
        self._generate_data_points()
        
        # Initialize model
        self.model = None
        self.optimizer = None
        
    def _generate_data_points(self):
        """Generate plate points and dense points for training"""
        # Plate positions
        self.plate_points = np.array([-self.L/2, self.L/2])
        
        # Create dense points grid
        dense_points = np.linspace(self.interval[0], self.interval[1], self.N)
        
        # Remove points too close to plates
        left_plate_mask = np.isclose(dense_points, -self.L/2, atol=self.tol)
        right_plate_mask = np.isclose(dense_points, self.L/2, atol=self.tol)
        self.dense_points = dense_points[~(left_plate_mask | right_plate_mask)]
        
        # Convert to tensors
        self.plate_points_tensor = torch.tensor(self.plate_points, dtype=torch.float32).view(-1, 1)
        self.far_field_points_tensor = torch.tensor(self.interval, dtype=torch.float32).view(-1, 1)
        self.dense_points_tensor = torch.tensor(self.dense_points, dtype=torch.float32).view(-1, 1).requires_grad_(True)
        
    def initialize_model(self, hidden_size: int = 32, num_layers: int = 3, 
                        learning_rate: float = 0.001, seed: int = 42):
        """
        Initialize the neural network model and optimizer
        
        Args:
            hidden_size: Number of neurons in hidden layers
            num_layers: Number of hidden layers
            learning_rate: Learning rate for optimizer
            seed: Random seed for reproducibility
        """
        torch.manual_seed(seed)
        
        self.model = FCN(1, 1, hidden_size, num_layers)
        
        # Initialize weights properly
        self._initialize_weights()
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization"""
        for module in self.model.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
    def compute_loss(self) -> torch.Tensor:
        """
        Compute the total loss for the PINN
        
        Returns:
            Total loss combining boundary conditions and PDE constraints
        """
        if self.model is None:
            raise ValueError("Model not initialized. Call initialize_model() first.")
            
        # Boundary condition loss (plate constraints)
        plate_y = self.model(self.plate_points_tensor)
        loss1 = torch.mean(torch.stack([
            (plate_y[0] + self.V0)**2,  # Left plate: V = -V0
            (plate_y[1] - self.V0)**2   # Right plate: V = +V0
        ]))

        # Boundary condition loss (far field)
        far_field_y = self.model(self.far_field_points_tensor)
        loss3 = torch.mean(torch.stack([
            (far_field_y[0])**2,
            (far_field_y[1])**2
        ]))
        
        # PDE loss (Laplace equation: d²V/dx² = 0)
        dense_y = self.model(self.dense_points_tensor)
        dense_y_x = torch.autograd.grad(
            dense_y, self.dense_points_tensor, 
            grad_outputs=torch.ones_like(dense_y), 
            create_graph=True, retain_graph=True
        )[0]
        dense_y_xx = torch.autograd.grad(
            dense_y_x, self.dense_points_tensor, 
            grad_outputs=torch.ones_like(dense_y_x), 
            create_graph=True, retain_graph=True
        )[0]
        loss2 = torch.mean(dense_y_xx**2)  # Laplace equation: ∇²V = 0
        
        # Total loss with better weighting
        total_loss = 1.0 * loss1 + 1.0 * loss2 + 1.0 * loss3
        
        return total_loss, loss1, loss2, loss3
    
    def train(self, epochs: int = 10000, print_frequency: int = 100) -> List[float]:
        """
        Train the PINN model
        
        Args:
            epochs: Number of training epochs
            print_frequency: How often to print loss (in epochs)
            
        Returns:
            List of loss values during training
        """
        if self.model is None:
            raise ValueError("Model not initialized. Call initialize_model() first.")
            
        loss_history = []
        
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            loss, loss1, loss2, loss3 = self.compute_loss()
            loss.backward()
            self.optimizer.step()
            
            loss_history.append(loss.item())
            
            if epoch % print_frequency == 0:
                print(f"Epoch {epoch}, Loss: {loss.item():.8f}")
                print(f"Loss1: {loss1.item():.8f}, Loss2: {loss2.item():.8f}, Loss3: {loss3.item():.8f}")
        return loss_history
    
    def visualize_data_points(self, title: str = "Points on the Line"):
        """
        Visualize the data points used for training
        
        Args:
            title: Title for the plot
        """
        fig = go.Figure()
        
        # Dense points
        fig.add_trace(go.Scatter(
            x=self.dense_points, 
            y=np.zeros_like(self.dense_points), 
            mode='markers', 
            marker=dict(color='black', size=6),
            name='Dense Points'
        ))
        
        # Plate points
        fig.add_trace(go.Scatter(
            x=self.plate_points, 
            y=np.zeros_like(self.plate_points), 
            mode='markers', 
            marker=dict(color='red', size=10),
            name='Plate Points'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Position',
            yaxis_title='',
            showlegend=True
        )
        
        fig.show()
        
    def visualize_results(self, title: str = "PINN Prediction", save_plot: bool = False, filename: str = "pinn_results_1d.png"):
        """
        Visualize the PINN prediction results including second derivative
        
        Args:
            title: Title for the plot
            save_plot: Whether to save the plot
            filename: Filename for the saved plot
        """
        if self.model is None:
            raise ValueError("Model not initialized. Call initialize_model() first.")
            
        # Get predictions and compute second derivative
        x_dense = self.dense_points_tensor.detach().numpy().flatten()
        x_plate = self.plate_points_tensor.detach().numpy().flatten()
        
        # Enable gradient computation for second derivative
        self.dense_points_tensor.requires_grad_(True)
        
        # Compute potential and its derivatives
        dense_y = self.model(self.dense_points_tensor)
        dense_y_x = torch.autograd.grad(
            dense_y, self.dense_points_tensor, 
            grad_outputs=torch.ones_like(dense_y), 
            create_graph=True, retain_graph=True
        )[0]
        dense_y_xx = torch.autograd.grad(
            dense_y_x, self.dense_points_tensor, 
            grad_outputs=torch.ones_like(dense_y_x), 
            create_graph=True, retain_graph=True
        )[0]
        
        with torch.no_grad():
            y_dense = dense_y.detach().numpy().flatten()
            y_plate = self.model(self.plate_points_tensor).detach().numpy().flatten()
            y_xx_dense = dense_y_xx.detach().numpy().flatten()
        
        # Create figure with subplots
        from plotly.subplots import make_subplots
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Potential V(x)', 'Second Derivative d²V/dx²'),
            vertical_spacing=0.1
        )
        
        # Sort for proper line plotting
        dense_indices = np.argsort(x_dense)
        x_dense_sorted = x_dense[dense_indices]
        y_dense_sorted = y_dense[dense_indices]
        y_xx_dense_sorted = y_xx_dense[dense_indices]
        
        # Plot 1: Potential
        # Dense points prediction (line)
        fig.add_trace(go.Scatter(
            x=x_dense_sorted, 
            y=y_dense_sorted, 
            mode='lines',
            line=dict(color='blue', width=2),
            name='PINN Prediction'
        ), row=1, col=1)
        
        # Plate points (markers)
        fig.add_trace(go.Scatter(
            x=x_plate, 
            y=y_plate, 
            mode='markers', 
            marker=dict(color='red', size=10),
            name='Plate Points'
        ), row=1, col=1)
        
        # Add analytical solution for comparison, linear between plates
        x_analytical = np.linspace(self.interval[0], self.interval[1], 200)
        y_analytical = self.V0 * (2 * x_analytical / self.L)
        y_analytical[x_analytical < -self.L/2] = -self.V0
        y_analytical[x_analytical > self.L/2] = self.V0  # Linear solution for 1D capacitor

        fig.add_trace(go.Scatter(
            x=x_analytical,
            y=y_analytical,
            mode='lines',
            line=dict(color='green', width=2, dash='dash'),
            name='Analytical Solution'
        ), row=1, col=1)
        
        # Plot 2: Second derivative
        fig.add_trace(go.Scatter(
            x=x_dense_sorted, 
            y=y_xx_dense_sorted, 
            mode='lines',
            line=dict(color='purple', width=2),
            name='Second Derivative (PINN)'
        ), row=2, col=1)
        
        # Add horizontal line at y=0 for second derivative (should be close to 0 for Laplace equation)
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)
        
        # Update layout
        fig.update_layout(
            title=title,
            showlegend=True,
            height=800
        )
        
        fig.update_xaxes(title_text='Position', row=2, col=1)
        fig.update_yaxes(title_text='Voltage', row=1, col=1)
        fig.update_yaxes(title_text='d²V/dx²', row=2, col=1)
        
        if save_plot:
            fig.write_html(filename)
        else:
            fig.show()
        
    def get_prediction(self, x_points: np.ndarray) -> np.ndarray:
        """
        Get PINN prediction at specified points
        
        Args:
            x_points: Array of x-coordinates for prediction
            
        Returns:
            Array of predicted voltage values
        """
        if self.model is None:
            raise ValueError("Model not initialized. Call initialize_model() first.")
            
        x_tensor = torch.tensor(x_points, dtype=torch.float32).view(-1, 1)
        
        with torch.no_grad():
            predictions = self.model(x_tensor).detach().numpy().flatten()
            
        return predictions


def main():
    """Main function to run the 1D Capacitor PINN"""
    
    # Initialize PINN
    pinn = CapacitorPINN(V0=5.0, L=1.0, N=100, interval=(-2, 2))
    
    # Visualize data points
    print("Visualizing data points...")
    # pinn.visualize_data_points()
    
    # Initialize model
    pinn.initialize_model(hidden_size=32, num_layers=3, learning_rate=0.001)
    
    # Train the model
    print("Training PINN...")
    loss_history = pinn.train(epochs=50_000, print_frequency=100)
    
    # Visualize results
    print("Visualizing results...")
    pinn.visualize_results(save_plot=True, filename="pinn_results_1d.html")
    
    # Print final loss
    print(f"Final loss: {loss_history[-1]:.8f}")
    print(f"Initial loss: {loss_history[0]:.8f}")
    print(f"Loss reduction: {((loss_history[0] - loss_history[-1]) / loss_history[0] * 100):.2f}%")
    
    return pinn, loss_history


if __name__ == "__main__":
    pinn, loss_history = main()

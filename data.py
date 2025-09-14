import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os

class CapacitorDataGenerator:
    """
    Data generator for PINN training on a parallel plate capacitor problem.
    """
    
    def __init__(self, L=1.0, d=1.0, V0=1.0, bbox=[-3.0, 3.0, -3.0, 3.0], 
                 Nf=15000, Nb_plate=500, Nb_outer=200, tol=1e-3):
        """
        Initialize the capacitor data generator.
        
        Parameters:
        -----------
        L : float
            Plate length
        d : float
            Distance between plates
        V0 : float
            Voltage
        bbox : list
            Bounding box [xmin, xmax, ymin, ymax]
        Nf : int
            Number of collocation points
        Nb_plate : int
            Number of boundary points on plates
        Nb_outer : int
            Number of boundary points on outer box
        tol : float
            Tolerance for removing points on plates
        """
        self.L = L
        self.d = d
        self.V0 = V0
        self.bbox = bbox
        self.Nf = Nf
        self.Nb_plate = Nb_plate
        self.Nb_outer = Nb_outer
        self.tol = tol
        
        # Initialize data attributes
        self.collocation_points = None
        self.boundary_points = None
        self.bottom_plate = None
        self.top_plate = None
        self.outer_boundary = None
        
    def generate_collocation_points(self):
        """Generate collocation points for the domain with adaptive sampling near plate edges."""
        # Base random points in the domain
        N_base = int(0.7 * self.Nf)
        xf = np.random.uniform(self.bbox[0], self.bbox[1], (N_base, 1))
        yf = np.random.uniform(self.bbox[2], self.bbox[3], (N_base, 1))
        collocation_points = np.hstack((xf, yf))
        
        # Add dense sampling near plate edges (fringing regions)
        N_fringe = self.Nf - N_base
        
        # Define fringing regions around plate edges
        fringe_width = 0.3  # Width of fringing region
        
        # Points near left edge of plates
        x_fringe_left = np.random.uniform(-self.L/2 - fringe_width, -self.L/2 + fringe_width, (N_fringe//4, 1))
        y_fringe_left = np.random.uniform(-0.5 - fringe_width, 0.5 + fringe_width, (N_fringe//4, 1))
        fringe_left = np.hstack((x_fringe_left, y_fringe_left))
        
        # Points near right edge of plates
        x_fringe_right = np.random.uniform(self.L/2 - fringe_width, self.L/2 + fringe_width, (N_fringe//4, 1))
        y_fringe_right = np.random.uniform(-0.5 - fringe_width, 0.5 + fringe_width, (N_fringe//4, 1))
        fringe_right = np.hstack((x_fringe_right, y_fringe_right))
        
        # Points above and below plates
        x_fringe_vert = np.random.uniform(-self.L/2 - fringe_width, self.L/2 + fringe_width, (N_fringe//2, 1))
        y_fringe_bottom = np.random.uniform(-0.5 - fringe_width, -0.5 + fringe_width, (N_fringe//4, 1))
        y_fringe_top = np.random.uniform(0.5 - fringe_width, 0.5 + fringe_width, (N_fringe//4, 1))
        fringe_bottom = np.hstack((x_fringe_vert[:N_fringe//4], y_fringe_bottom))
        fringe_top = np.hstack((x_fringe_vert[N_fringe//4:], y_fringe_top))
        
        # Combine all fringe points
        fringe_points = np.vstack((fringe_left, fringe_right, fringe_bottom, fringe_top))
        
        # Combine base and fringe points
        all_points = np.vstack((collocation_points, fringe_points))
        
        # Remove points that fall on plates
        on_bottom_plate = (np.abs(all_points[:, 1:2] - (-0.5)) < self.tol) & (np.abs(all_points[:, 0:1]) <= self.L/2)
        on_top_plate = (np.abs(all_points[:, 1:2] - 0.5) < self.tol) & (np.abs(all_points[:, 0:1]) <= self.L/2)
        
        not_on_plates = ~(on_bottom_plate | on_top_plate)
        self.collocation_points = all_points[not_on_plates.flatten()]
        
        return self.collocation_points
    
    def generate_boundary_points(self):
        """Generate boundary points on plates and outer boundary."""
        # Boundary points on plates (keep dense for fixed potentials)
        x_plate = np.linspace(-self.L/2, self.L/2, self.Nb_plate//2).reshape(-1, 1)
        
        self.bottom_plate = np.hstack((x_plate, -0.5*np.ones_like(x_plate)))
        self.top_plate = np.hstack((x_plate, 0.5*np.ones_like(x_plate)))
        
        # Boundary points on outer box (reduced density for Neumann conditions)
        # Use fewer points on outer boundaries since we'll apply Neumann conditions
        N_outer_per_side = self.Nb_outer // 4
        
        y_left = np.linspace(self.bbox[2], self.bbox[3], N_outer_per_side).reshape(-1, 1)
        
        left_edge = np.hstack((self.bbox[0]*np.ones_like(y_left), y_left))
        right_edge = np.hstack((self.bbox[1]*np.ones_like(y_left), y_left))
        bottom_edge = np.hstack((np.linspace(self.bbox[0], self.bbox[1], N_outer_per_side).reshape(-1, 1),
                                self.bbox[2]*np.ones((N_outer_per_side, 1))))
        top_edge = np.hstack((np.linspace(self.bbox[0], self.bbox[1], N_outer_per_side).reshape(-1, 1),
                             self.bbox[3]*np.ones((N_outer_per_side, 1))))
        
        self.outer_boundary = np.vstack((left_edge, right_edge, bottom_edge, top_edge))
        
        # Collect all boundary data
        self.boundary_points = np.vstack((self.bottom_plate, self.top_plate, self.outer_boundary))
        
        return self.boundary_points
    
    def generate_all_data(self):
        """Generate all data points (collocation and boundary)."""
        self.generate_collocation_points()
        self.generate_boundary_points()
        return self.collocation_points, self.boundary_points
    
    def visualize(self, save_plot=True, filename="capacitor_data.png"):
        """
        Create and optionally save a visualization of the data points.
        
        Parameters:
        -----------
        save_plot : bool
            Whether to save the plot to file
        filename : str
            Filename for the saved plot
        """
        if self.collocation_points is None or self.boundary_points is None:
            self.generate_all_data()
        
        # Create plotly figure
        fig = go.Figure()
        
        # Add collocation points
        fig.add_trace(go.Scatter(
            x=self.collocation_points[:, 0],
            y=self.collocation_points[:, 1],
            mode='markers',
            marker=dict(size=2, color='blue'),
            name='Collocation Points'
        ))
        
        # Add boundary points
        fig.add_trace(go.Scatter(
            x=self.boundary_points[:, 0],
            y=self.boundary_points[:, 1],
            mode='markers',
            marker=dict(size=4, color='red'),
            name='Boundary Points'
        ))
        
        # Update layout
        fig.update_layout(
            title='PINN Data for Capacitor Problem',
            xaxis_title='x',
            yaxis_title='y',
            width=600,
            height=600,
            showlegend=True
        )
        
        # Set equal aspect ratio
        fig.update_xaxes(scaleanchor="y", scaleratio=1)
        
        if save_plot:
            # Create plots directory if it doesn't exist
            plots_dir = "plots"
            if not os.path.exists(plots_dir):
                os.makedirs(plots_dir)
            
            # Save plot
            plot_path = os.path.join(plots_dir, filename)
            fig.write_image(plot_path)
            print(f"Plot saved to: {plot_path}")
        
        fig.show()
        return fig

# Example usage
if __name__ == "__main__":
    # Create data generator
    data_gen = CapacitorDataGenerator()
    
    # Generate all data
    collocation_points, boundary_points = data_gen.generate_all_data()
    
    # Visualize and save plot
    data_gen.visualize(save_plot=True)
    
    print(f"Generated {len(collocation_points)} collocation points")
    print(f"Generated {len(boundary_points)} boundary points")
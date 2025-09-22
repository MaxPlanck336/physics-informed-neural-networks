import numpy as np
import matplotlib.pyplot as plt

class DataGenerator:
    def __init__(self, bbox, n_train_points, n_boundary_points, n_dirichlet_points, l, d, v0):
        self.bbox = bbox
        self.n_train_points = n_train_points
        self.n_boundary_points = n_boundary_points
        self.n_dirichlet_points = n_dirichlet_points
        self.l = l
        self.d = d
        self.v0 = v0

        # Training points inside 
        x_train_points = np.random.uniform(self.bbox[0], self.bbox[1], (self.n_train_points, 1))
        y_train_points = np.random.uniform(self.bbox[2], self.bbox[3], (self.n_train_points, 1))
        self.train_points = np.hstack((x_train_points, y_train_points))

        on_top_plate = (np.abs(self.train_points[:, 1:2] - 0.5) < 1e-2) & (np.abs(self.train_points[:, 0:1]) <= self.l/2 + 1e-2)
        on_bottom_plate = (np.abs(self.train_points[:, 1:2] - 0.5) < 1e-2) & (np.abs(self.train_points[:, 0:1]) <= self.l/2 + 1e-2) & (self.train_points[:, 1:2] < 0)
        not_on_plates = ~(on_top_plate)
        not_on_bottom_plates = ~(on_bottom_plate)
        not_on_plates = not_on_plates & not_on_bottom_plates
        self.train_points = self.train_points[not_on_plates.flatten()]


        # Far field points
        # Left side
        left_side = np.hstack([self.bbox[0] * np.ones((self.n_boundary_points, 1)), np.linspace(self.bbox[2], self.bbox[3], self.n_boundary_points).reshape(-1, 1)])
        # Right side
        right_side = np.hstack([self.bbox[1] * np.ones((self.n_boundary_points, 1)), np.linspace(self.bbox[2], self.bbox[3], self.n_boundary_points).reshape(-1, 1)])
        # Top side
        top_side = np.hstack([np.linspace(self.bbox[0], self.bbox[1], self.n_boundary_points).reshape(-1, 1), self.bbox[3] * np.ones((self.n_boundary_points, 1))])
        # Bottom side
        bottom_side = np.hstack([np.linspace(self.bbox[0], self.bbox[1], self.n_boundary_points).reshape(-1, 1), self.bbox[2] * np.ones((self.n_boundary_points, 1))])
        self.far_field_points = np.vstack((left_side, right_side, top_side, bottom_side))

        # dirichlet conditions
        self.top_plate = np.hstack([np.linspace(-self.l/2, self.l/2, self.n_dirichlet_points).reshape(-1, 1), self.d * np.ones((self.n_dirichlet_points, 1))])
        self.top_plate = self.top_plate
        self.bottom_plate = np.hstack([np.linspace(-self.l/2, self.l/2, self.n_dirichlet_points).reshape(-1, 1), -self.d * np.ones((self.n_dirichlet_points, 1))])
        self.bottom_plate = self.bottom_plate

    def visualize(self):
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(self.train_points[:, 0], self.train_points[:, 1], label="Training Points", s=1)
        ax.scatter(self.far_field_points[:, 0], self.far_field_points[:, 1], label="Far Field Points", s=1)
        ax.scatter(self.top_plate[:, 0], self.top_plate[:, 1], label="Top Plate", s=1)
        ax.scatter(self.bottom_plate[:, 0], self.bottom_plate[:, 1], label="Bottom Plate", s=1)
        ax.legend()
        plt.show()
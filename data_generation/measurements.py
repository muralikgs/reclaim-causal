# %% Importing libraries
import numpy as np


# %% Define the base class for measurement processes
class measurementProcess:
    def __init__(self):
        pass

    def generateMeasurementFromX(self, X: np.ndarray):
        return X


# %% Gaussian additive noise process: Y_i = X_i + e_i
class GANProcess(measurementProcess):
    def __init__(
        self,
        n_nodes: int,
        max_sigma: float = 0.6,
        min_sigma: float = 0.3,
    ):
        super(GANProcess, self).__init__()
        self.n_nodes = n_nodes
        self.max_sigma = max_sigma
        self.min_sigma = min_sigma

        self.sigmas = (
            np.random.rand(self.n_nodes) * (self.max_sigma - self.min_sigma)
            + self.min_sigma
        )

    def generateMeasurementFromX(self, X):

        n_samples = X.shape[0]
        eps = np.random.randn(n_samples, self.n_nodes) * self.sigmas

        return X + eps


# %% Dropout process:
# Y_i = g_i(X) w.p. 1 - pi, and Y_i = 0 w.p. pi
class Dropout(measurementProcess):
    def __init__(
        self,
        n_nodes: int,
        max_pi: float = 0.3,
        min_pi: float = 0.1,
        added_noise: "measurementProcess | None" = None,
    ):
        super(Dropout, self).__init__()

        self.n_nodes = n_nodes
        self.min_pi = min_pi
        self.max_pi = max_pi
        self.added_noise = added_noise

        self.pi = np.random.rand(self.n_nodes) * (max_pi - min_pi) + min_pi

    def generateMeasurementFromX(self, X):

        n_samples = X.shape[0]

        X_tilde = X
        if self.added_noise is not None:
            X_tilde = self.added_noise.generateMeasurementFromX(X)

        R = np.random.binomial(n=1, p=1 - self.pi, size=(n_samples, self.n_nodes))

        return R * X_tilde


# %% Linear Measurement system
class linearMeasurements(measurementProcess):
    def __init__(
        self,
        n_nodes: int,
        n_measurements: int,
        min_sigma: float = 0.3,
        max_sigma: float = 0.6,
        meas_mat_sigma: float = 1.5,
        binary_matrix: bool = False
    ) -> None:

        super(linearMeasurements, self).__init__()

        self.n_nodes = n_nodes
        self.n_measurements = n_measurements
        self.min_sigma = min_sigma
        self.max_sigma = max_sigma
        self.meas_mat_sigma = meas_mat_sigma
        self.binary_matrix = binary_matrix

        self.sigmas = np.random.rand(self.n_measurements) * (self.max_sigma - self.min_sigma) + self.min_sigma

        self.sample_measurement_matrix()

    def sample_measurement_matrix(self, max_iters: int = 1000):

        for _ in range(max_iters):
            if self.binary_matrix:
                A = np.random.binomial(n=1, p=0.5, size=(self.n_measurements, self.n_nodes)) * 2 - 1
            else:
                A = np.random.randn(self.n_measurements, self.n_nodes) * self.meas_mat_sigma
            
            if np.linalg.matrix_rank(A) == self.n_nodes:
                self.A = A
                return

        print(
            f"Wasn't able to sample matrix A within {max_iters} iterations, try increasing the maximum iterations"
        )

    def generateMeasurementFromX(self, X: np.ndarray) -> np.ndarray:

        n_samples = X.shape[0]

        Eps = np.random.randn(n_samples, self.n_measurements) * self.sigmas

        Y = X @ self.A.T + Eps

        return Y

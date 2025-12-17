import numpy as np
import matplotlib.pyplot as plt


class KalmanFilter:
    def __init__(self, dt, Psi, Phi, Sigma_p, Sigma_m, x0, Sigma0):
        self.dt = dt
        self.Psi = Psi
        self.Phi = Phi
        self.Sigma_p = Sigma_p + np.eye(Sigma_p.shape[0]) * 1e-8
        self.Sigma_m = Sigma_m + np.eye(Sigma_m.shape[0]) * 1e-8
        self.current_state = x0
        self.current_covariance = Sigma0

    def predict(self):
        self.predicted_state = self.Psi @ self.current_state
        self.predicted_covariance = (
            self.Psi @ self.current_covariance @ self.Psi.T + self.Sigma_p
        )
        return self.predicted_state, self.predicted_covariance

    def update(self, observation):
        innovation = observation - (self.Phi @ self.predicted_state)
        S = self.Phi @ self.predicted_covariance @ self.Phi.T + self.Sigma_m
        K = self.predicted_covariance @ self.Phi.T @ np.linalg.inv(S)
        self.current_state = self.predicted_state + K @ innovation
        self.current_covariance = (
            np.eye(self.Psi.shape[0]) - K @ self.Phi
        ) @ self.predicted_covariance
        return self.current_state, self.current_covariance


class FixedLagSmoothing:
    def __init__(self, lag, kalman_filter):
        self.lag = lag
        self.kf = kalman_filter
        self.state_history = []
        self.covariance_history = []

    def smooth(self, observations):
        smoothed_states = []

        for t, obs in enumerate(observations):
            predicted_state, _ = self.kf.predict()
            filtered_state, filtered_covariance = self.kf.update(obs)

            # Store the filtered state and covariance
            self.state_history.append(filtered_state)
            self.covariance_history.append(filtered_covariance)

            # Apply smoothing if lag window is full
            if len(self.state_history) > self.lag:
                self._apply_smoothing(t)

            # Append the filtered state after smoothing (if applicable)
            smoothed_states.append(self.state_history[t])

        # After the loop, apply smoothing for the last states
        for i in range(self.lag):
            idx = -(self.lag - i)
            smoothed_states.append(self.state_history[idx])

        return np.array(smoothed_states)

    def _apply_smoothing(self, t):
        idx = t
        idx_lag = idx - self.lag

        # Retrieve states and covariances
        x_k = self.state_history[idx]
        P_k = self.covariance_history[idx]
        x_k_lag = self.state_history[idx_lag]
        P_k_lag = self.covariance_history[idx_lag]

        # Compute smoothing gain
        C = P_k_lag @ self.kf.Psi.T @ np.linalg.inv(
            self.kf.Psi @ P_k_lag @ self.kf.Psi.T + self.kf.Sigma_p)

        # Update lagged state and covariance
        x_k_lag_smoothed = x_k_lag + C @ (x_k - self.kf.Psi @ x_k_lag)
        P_k_lag_smoothed = P_k_lag + \
            C @ (P_k - self.kf.Psi @ P_k_lag @ self.kf.Psi.T) @ C.T

        # Replace lagged state and covariance with smoothed values
        self.state_history[idx_lag] = x_k_lag_smoothed
        self.covariance_history[idx_lag] = P_k_lag_smoothed


if __name__ == "__main__":
    # Time step in seconds
    dt = 0.1

    # State transition matrix (Psi)
    Psi = np.array([
        [1, 0, dt, 0, dt**2 / 2, 0],
        [0, 1, 0, dt, 0, dt**2 / 2],
        [0, 0, 1, 0, dt, 0],
        [0, 0, 0, 1, 0, dt],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
    ])

    # Measurement matrix (Phi)
    Phi = np.array([
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
    ])

    # Process noise covariance
    sp = 0.001
    Sigma_p = sp * np.eye(6)

    # Measurement noise covariance
    sm = 0.05
    Sigma_m = sm * np.eye(2)

    # Initial state and covariance
    x0 = np.array([-10, -150, 1, -2, 0, 0])
    Sigma0 = np.eye(6)

    # Load observations data from file
    observations = np.load('data\observations.npy')  # Shape: (N, 2)

    # Initialize Kalman filter
    kf = KalmanFilter(dt, Psi, Phi, Sigma_p, Sigma_m, x0, Sigma0)

    # Storage for results
    filtered_states = []

    # Run Kalman filter
    for obs in observations:
        predicted_state, _ = kf.predict()
        filtered_state, _ = kf.update(obs)
        filtered_states.append(filtered_state)

    # Convert to arrays for visualization
    filtered_states = np.array(filtered_states)

    # Initialize fixed-lag smoother with lag = 5
    lag = 5
    smoother = FixedLagSmoothing(lag, kf)

    # Perform smoothing
    smoothed_states = smoother.smooth(observations)

    # Visualization
    plt.figure(figsize=(10, 6))
    plt.scatter(range(len(observations)),
                observations[:, 0], label="Observations (Noisy)", color="red", s=5)
    plt.plot(filtered_states[:, 0], label="Filtered Position", color="blue")
    plt.plot(smoothed_states[:, 0], label="Smoothed Position", color="green")
    plt.xlabel("Time Step")
    plt.ylabel("Position")
    plt.legend()
    plt.grid()
    plt.show()

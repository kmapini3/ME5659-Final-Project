from math import tau
import math

import mujoco
import mujoco.viewer
import time
import numpy as np

from scipy.linalg import solve_discrete_are

from data_logger import DataLogger

# Encoder resolution
TICKS_PER_REV = 1024
WHEEL_RADIUS = 0.0375   # m (7.5 cm diameter wheel)


class PyClopsEnv():
    def __init__(self, xml_path="./balancing_bot/scene_dc.xml", seed=None):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        # Populate sensor data for t=0 (otherwise it is all zeros until the first step)
        mujoco.mj_forward(self.model, self.data)

        # Previous encoder state for velocity estimation
        self.prev_right_pos = 0.0
        self.prev_left_pos = 0.0
        self.prev_right_vel = 0.0
        self.prev_left_vel = 0.0
        self.prev_time = 0.0
        
        self.prev_pitch = 0.0

        # Complementary filter state for pitch
        self.pitch_estimate = 0.0
        self.alpha = 0.995  # gyro trust (time constant ~ dt*alpha/(1-alpha) = 0.4 s)

        # MuJoCo stores the XML sensor `noise` attribute in model.sensor_noise
        # but does NOT apply it, so we add zero-mean Gaussian noise ourselves.
        self.rng = np.random.default_rng(seed)

    def read_sensor(self, name):
        """Read a MuJoCo sensor and add Gaussian noise with std from XML config."""
        sensor = self.data.sensor(name)
        reading = sensor.data.copy()
        std = self.model.sensor_noise[sensor.id]
        if std > 0:
            reading += self.rng.normal(0.0, std, size=reading.shape)
        return reading

    def read_encoder(self, name):
        """Encoder angle rounded to the nearest tick (like a real quadrature encoder)."""
        res = 2 * np.pi / TICKS_PER_REV
        angle = self.data.sensor(name).data[0]
        return np.round(angle / res) * res

    def get_imu(self):
        """Read simulated IMU data from MuJoCo sensors (with noise)."""
        accel = self.read_sensor("imu_accel")
        gyro = self.read_sensor("imu_gyro")
        return accel, gyro

    def get_encoders(self):
        """Read simulated wheel encoders (position only) and derive velocity."""
        # Positions from the jointpos sensors, quantized to encoder ticks
        right_pos = self.read_encoder("right_wheel_pos")
        left_pos = self.read_encoder("left_wheel_pos")
        t = self.data.time

        # Derive velocity via backward finite difference
        dt = t - self.prev_time
        if dt > 0:
            right_vel = (right_pos - self.prev_right_pos) / dt
            left_vel = (left_pos - self.prev_left_pos) / dt
        else:
            # First call, or called twice in one step: no new info, reuse last velocity
            right_vel = self.prev_right_vel
            left_vel = self.prev_left_vel

        # Update previous state
        self.prev_right_pos = right_pos
        self.prev_left_pos = left_pos
        self.prev_right_vel = right_vel
        self.prev_left_vel = left_vel
        self.prev_time = t

        return right_pos, left_pos, right_vel, left_vel

    def estimate_pitch(self):
        """Complementary filter: fuse accelerometer and gyro for pitch."""
        accel, gyro = self.get_imu()
        dt = self.model.opt.timestep

        # Gravity vector-based pitch: no drift, but biased whenever the base accelerates
        accel_pitch = np.arctan2(accel[1], accel[2])

        # Trust the integrated gyro short-term, pull slowly toward the accel pitch long-term.
        # Call once per step: each call advances the filter by dt.
        self.pitch_estimate = (self.alpha * (self.pitch_estimate + gyro[0] * dt)
                               + (1 - self.alpha) * accel_pitch)

        return self.pitch_estimate

    def get_true_state(self):
        """Return the true state vector [x, theta, x_dot, theta_dot] from MuJoCo."""
        # Freejoint qpos: [x, y, z, qw, qx, qy, qz]
        quat = self.data.qpos[3:7]  # [w, x, y, z]
        w, x, y, z = quat

        # Extract pitch (rotation about x-axis) from quaternion
        pitch = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))

        # Pitch rate directly from freejoint qvel: [vx, vy, vz, wx, wy, wz]
        pitch_rate = self.data.qvel[3]

        # Absolute wheel angle and rate from encoders
        right_pos = self.data.qpos[-2]
        left_pos = self.data.qpos[-1]
        right_vel = self.data.qvel[-2]
        left_vel = self.data.qvel[-1]

        psi = (right_pos - left_pos) / 2.0
        dpsi = (right_vel - left_vel) / 2.0

        phi = psi + pitch
        dphi = dpsi + pitch_rate

        return np.array([phi, pitch, dphi, pitch_rate])


    def estimate_state(self):
        """Build state vector [x, theta, x_dot, theta_dot] from sensors."""
        _, gyro = self.get_imu()
        right_pos, left_pos, right_vel, left_vel = self.get_encoders()

        # Pitch from accelerometer gravity vector, pitch rate straight from gyro
        # (rotation about the x-axis, matching qvel[3] in get_true_state)
        theta = self.estimate_pitch()
        dtheta = gyro[0]

        # Encoders measure wheel angle RELATIVE to the body (psi). The model state
        # is the ABSOLUTE wheel angle phi (x = r*phi), so phi = psi + theta.
        # Right joint axis = +pitch axis, left joint axis is flipped (see params.json
        # joint_sign), so average right - left.
        psi = (right_pos - left_pos) / 2.0
        dpsi = (right_vel - left_vel) / 2.0

        # Absolute wheel angle (MATLAB state), x = r*phi
        phi = psi + theta
        dphi = dpsi + dtheta

        return np.array([phi, theta, dphi, dtheta])

    def lqr_control(self, state, x_des, K):
        """Compute control input: u = -K @ (state - x_des)"""
        error = state - x_des
        u = -K @ error
        return u

    def apply_control(self, u):
        """Apply motor VOLTAGE u to both wheels (left joint axis is flipped).

        The full voltage goes to each motor (the 2x for two motors is already
        inside the model).
        """
        self.data.ctrl[0] = u
        self.data.ctrl[1] = -u

class PIDController:
    def __init__(self, kp, ki, kd, limit=5.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.limit = limit
        self.integral = 0.0
        self.prev_error = 0.0
 
    def compute(self, error, dt):
        if dt <= 0:
            return 0.0
 
        self.integral += error * dt

        # Anti-windup clamp
        self.integral = np.clip(self.integral, -self.limit / self.ki if self.ki != 0 else 0,
                                                self.limit / self.ki if self.ki != 0 else 0)
        derivative = (error - self.prev_error) / dt
        self.prev_error = error
 
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        return np.clip(output, -self.limit, self.limit)

class LinearStateFeedbackController:
    '''
    A simple linear state feedback controller: u = -K @ (x - x_des)
    where K is the gain matrix, x is the current state, and x_des is the desired state.

    (Could be LQR or Pole placement gains, etc.)
    '''
    def __init__(self, K, limit=5.0):
        self.K = K
        self.limit = limit

    def compute_control(self, state):
        u = -self.K @ state
        return float(np.clip(u, -self.limit, self.limit))

class ObserverBasedController(LinearStateFeedbackController):
    """Observer-based controller using state feedback."""
    def __init__(self, limit=5.0):
        # From MATLAB/balbot_linearized_model_dc.m, x = [phi, theta, dphi, dtheta]
        # Linearized model
        self.A = np.array([[0, 0, 1, 0],
                           [0, 0, 0, 1],
                           [0, -22.23697978, -24.65294593, 24.65294593],
                           [0, 72.17331295, 9.955294172, -9.955294172]])
        
        self.B = np.array([0, 0, 81.27344811, -32.81965112])   # 1-D, input = voltage
        # y = [psi (encoders), theta (accel), dtheta (gyro)]
        self.C = np.array([[1, -1, 0, 0],
                           [0, 1, 0, 0],
                           [0, 0, 0, 1]])

        # Controller gain, poles [-5.1 -5.2 -25.1 -25.2]
        K = np.array([-3.26607237, -46.15369831, -1.831558973, -5.327566475])
        super().__init__(K, limit)

        # Observer gain, poles [-80 -85 -120 -125]
        self.L = np.array([[86.23564808, 86.23564808, 9.383774289],
                           [0, 125, 1],
                           [78.00047253, 55.76349275, 547.7628717],
                           [12.64368088, 84.81699383, 164.1561118]])

        self.x_hat = np.zeros(self.A.shape[0])  # Estimated state

    def compute_control(self, x):
        """Update the observer state estimate based on the output y and input u."""
        A, B, C = self.A, self.B, self.C

        # Observer dynamics: x_hat_dot = A*x_hat + B*u + L*(y - C*x_hat)
        # (Simple Euler integration)
        y = C @ x # Output measurement
        u = -self.K @ self.x_hat
        u = float(np.clip(u, -self.limit, self.limit))
        x_hat_dot = A @ self.x_hat + B * u + self.L @ (y - C @ self.x_hat)
        self.x_hat = self.x_hat + x_hat_dot * DT

        return u



if __name__ == "__main__":
    # State: [phi, theta, dphi, dtheta], poles [-5.1 -5.2 -25.1 -25.2], Ia = 0.002.
    # From MATLAB/balbot_linearized_model_dc.m (Ng=30, Kt=Kb=0.01, Rm=2, b=0.001)
    # Recompute K if armature or motor constants change!
    K = np.array([-3.2661, -46.1537, -1.8316, -5.3276])
    U_LIMIT = 12.6        # V, battery voltage (= actuator ctrlrange)

    env = PyClopsEnv()
    model = env.model
    data = env.data

    DT = model.opt.timestep  # seconds, MuJoCo simulation timestep

    controller = ObserverBasedController(limit=U_LIMIT)
    # controller = LinearStateFeedbackController(K, limit=U_LIMIT)
    # controller = PIDController(kp=20.0, ki=5, kd=2.0, limit=5.0)

    theta_des = 0.0  # Desired pitch angle

    logger = DataLogger(state_names=("x", "theta", "x_dot", "theta_dot"),
                        output_names=("V",))

    # --- Main loop ---
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            step = 0
            print_interval = 1 # int(0.1 / model.opt.timestep)

            while viewer.is_running():
                # Read sensors and compute control
                state = env.get_true_state()
                est_state = env.estimate_state()

                # Plot the observer's x_hat (the estimate u is computed from) if there is one
                if isinstance(controller, ObserverBasedController):
                    plotted_est = controller.x_hat.copy()
                else:
                    plotted_est = est_state

                u = controller.compute_control(est_state)  # Control based on full state feedback

                logger.log(data.time, state, u, est_state=plotted_est)

                if abs(u) >= U_LIMIT:
                    print(f"Voltage saturated at {u:.2f} V")
                env.apply_control(u)

                if step % print_interval == 0:
                    print(f"Time: {data.time:6.2f}  "
                            f"x: {state[0]:7.3f} "
                        f"Theta: {state[1]:7.3f} "
                        f"x_dot: {state[2]:7.3f} "
                        f"theta_dot: {state[3]:7.3f} "
                        f"V: {u:7.3f}")

                # Step physics ONCE
                mujoco.mj_step(model, data)

                step += 1
                viewer.sync()
                time.sleep(model.opt.timestep * 1)
    finally:
        if len(logger):
            logger.plot()  # Save plot of logged data
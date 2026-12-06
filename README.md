# ME5659-Final-Project

Two-wheeled self-balancing robot (Pyclops). The model is built in MATLAB, the gains come from
pole placement, and the controller is tested in MuJoCo.

## Workflow: regenerating gains

1. Edit physical parameters in `balancing_bot/robot.xml`.
2. Run `python get_params.py` to extract `p = [M m r l Ib Iw Ia g]` into `params.json`.
3. Copy the values into `MATLAB/balbot_linearized_model_torque.m` and run it. This regenerates
   `balbot_A.m`, `balbot_B.m`, `balbot_dynamics.m` and computes `K`.
4. Paste `K` into `balancing_bot_env.py`.

`K` is only valid for the parameters it was computed with. In particular, re-run all four steps
whenever the armature changes.

## Model conventions (MATLAB ↔ MuJoCo)

| Quantity | MATLAB model | MuJoCo |
|---|---|---|
| Wheel angle | `phi` = **absolute** wheel angle, `x = r*phi` | joint `qpos` = wheel angle **relative to body**, `psi` |
| Conversion | `phi = psi + theta`, `dphi = dpsi + dtheta` | `psi = (right - left)/2` (left joint axis is flipped) |
| Pitch `theta` | + tips body forward | rotation about world +x (axle, right→left); forward is world −y |
| Input `u` | **total** torque on both wheels, `u = -K x` | `ctrl[0] = u/2`, `ctrl[1] = -u/2` |

State vector: `x = [phi, theta, dphi, dtheta]`.

## Armature must act on the relative wheel angle

MuJoCo's joint `armature` models reflected motor-rotor inertia (N²·J_rotor). The motor housing
is fixed to the body, so the rotor spins with the **joint** angle `psi = phi - theta`, not with
the absolute wheel angle. In the Lagrangian:

```matlab
K_motor = 0.5*Ia*(dphi - dtheta)^2;   % correct
% NOT: lumping Ia into Iw (0.5*Iw*dphi^2)
```

Lumping it into `Iw` gets the wheel–body coupling term `D12` wrong (`M*r*l` instead of
`M*r*l - Ia`) and underestimates the body inertia `D22` by `Ia`. With the original
`armature=0.005`, `D12` came out with the wrong sign, and the "stable" K placed closed-loop
eigenvalues at **+89 and +12.7** on the actual plant.

`armature` is currently a **placeholder of 0.001 kg·m² per wheel** (J_rotor ≈ 1e-6 with a
~30:1 gearbox). Replace it with real motor data.

Current gains (poles `[-5.1 -5.2 -25.1 -25.2]`, `Ia = 0.002` total):
`K = [-0.9798 -13.8461 -0.4585 -1.6893]`. In MuJoCo these recover from 5°, 10° and 15° initial
tilts with a peak total torque of 2.2, 4.5 and 6.9 N·m respectively.

## Steady-state oscillation: Coulomb friction

After the fixes above, the robot balances but keeps oscillating. Measured in MuJoCo from a
5° start, over t = 5–15 s:

| `frictionloss` (per wheel) | θ peak-to-peak | x peak-to-peak | τ peak-to-peak | Frequency |
|---|---|---|---|---|
| 0.10 N·m (current) | 1.58° | 12.4 mm | 0.48 N·m | ~1.2 Hz |
| 0.02 N·m | 0.12° | 0.5 mm | 0.11 N·m | ~3.9 Hz |
| 0.00 N·m | 0.47° | 1.2 mm | 0.07 N·m | ~4.5 Hz |

The large oscillation is a friction limit cycle. `frictionloss` is Coulomb friction,
`0.1·sign(dpsi)`, which is the same order of magnitude as the control torques near
equilibrium.

The small residual with zero friction came from the wheel collision meshes. MuJoCo collides
meshes via their convex hull, so each wheel was a ~70-sided polygon. That made rolling bumpy and
asymmetric: falling backward was ~1.6× faster than falling forward. The wheels now collide as
exact cylinders (`size="0.0375 0.0125"`) in `robot_dc.xml`, and the frictionless residual
dropped from 0.0138 to 0.0018 rad θ peak-to-peak (observer loop).

### Why not just integral control?

Integral action cancels **constant** disturbances. Coulomb friction flips sign every time the
wheel reverses, so an integrator chases it and tends to cause stick-slip hunting instead.
Integral action on wheel position (augment the state with ∫phi) is still useful on hardware
for real constant offsets: a CG not over the axle, IMU mounting or bias offset, and floor slope.

## State estimation: observer, disturbance state and integral action

### Sensors and observer

The observer uses the raw sensor outputs, `y = [psi, theta, dtheta]`:

| Output | Sensor | Notes |
|---|---|---|
| `psi = phi - theta` | wheel encoders | quantized to 1976 ticks per wheel rev (real encoder) |
| `theta` | accelerometer + gyro, complementary filter | `alpha = 0.995` (~0.4 s time constant) |
| `dtheta` | gyro | |

```matlab
C = [1 -1 0 0;
     0  1 0 0;
     0  0 0 1];
```

This is a continuous-time Luenberger observer, integrated with forward Euler at the MuJoCo
timestep, with poles at `[-80 -85 -120 -125]`:
`xhat_dot = A*xhat + B*u + L*(y - C*xhat)`.

Findings so far:
- **Raw accelerometer pitch makes the loop unstable.** It's biased whenever the base accelerates,
  and the observer trusts it heavily. The complementary filter fixes this.
- **The observer oscillates more than the complementary filter alone** (0.36 vs 0.02 rad θ
  peak-to-peak), and this isn't a gain problem: no observer pole speed fixed it. The cause is
  that the observer's model has no friction. While the wheel is stuck, the model predicts the
  wheel is moving, so `xhat` (mainly `dphi`) is wrong.
- **Adding the known friction to the observer model removes it.** With
  `xhat_dot = A*xhat + B*(u - V_f*tanh(dpsi_hat/eps)) + L*(y - C*xhat)`, where `V_f = 0.67 V` is
  0.2 N·m total friction divided by 0.3 N·m/V and `eps = 0.5`, the swing drops to 0.003 rad
  peak-to-peak. `eps = 0.1` chatters. This needs τ_c to be known, which motivates the
  disturbance state below.
- **Finite-difference encoder velocity is the main noise source without an observer.** One tick
  per 2 ms step is ±3.07 rad/s, which becomes ±5.6 V through `K`. The observer avoids this
  because it builds `dphi` from the model instead of differencing.

### Disturbance state (planned next)

Estimate the friction torque online instead of assuming τ_c. Friction acts between the wheel
and the body, the same place as the motor torque. That makes it a **matched** disturbance, so
model it as a voltage-equivalent input `d` with `d_dot = 0`:

```
x_o = [phi, theta, dphi, dtheta, d]

A_o = [ A   B ]      B_o = [ B ]      C_o = [ C  0 ]
      [ 0   0 ]            [ 0 ]

u = -K*xhat - dhat          % cancel the estimated disturbance
```

Place 5 observer poles on `(A_o', C_o')`, and check `rank(obsv(A_o, C_o)) == 5`. The controller
`K` is unchanged. The disturbance estimate reacts as fast as the observer poles, so it can follow
much of friction's sign switching, and it also fixes the state estimate.

### Integral action on wheel position (planned)

Integrate the **position** error. Do not integrate θ, because the robot needs a small nonzero
lean to balance a CG offset or slope. Integrating θ̇ adds nothing (∫θ̇ = θ) and makes the
augmented system uncontrollable.

```
x_aug = [phi, theta, dphi, dtheta, z],   z_dot = phi - phi_ref

A_aug = [ A          0 ]      B_aug = [ B ]      B_r = [0 0 0 0 -1]'
        [ 1  0  0  0  0 ]              [ 0 ]

u = -K*(xhat - x_ref) - Ki*z,   x_ref = [phi_ref, 0, dphi_ref, 0]
```

- Redesign `[K Ki]` together with 5 poles. Make the integrator pole the slowest, around −1 to
  −3.
- `z` is computed in software from `phihat`, so the observer doesn't change.
- **Anti-windup:** freeze `z` while `u` is saturated.
- **References:** use smooth ramps or profiles, not steps. The robot is non-minimum-phase: it
  rolls backward first to lean forward.
- For a velocity reference, add a steady-state voltage feedforward
  `V_ff ≈ (Ng*Kb + b*Rm/(2*Ng*Kt))*dphi_ref` instead of waiting for the integrator.

### How the two differ

| | Integral action | Disturbance state |
|---|---|---|
| Lives in | controller | observer |
| Driven by | accumulated position error | model prediction error, `y - C*xhat` |
| Reacts | after the robot has drifted | as soon as the motion deviates from the model |
| Speed | slow (integrator pole ≈ −1 to −3) | fast (observer poles) |
| Handles | φ → φ_ref, unmatched offsets (CG, slope), reference tracking | matched disturbances (friction, motor torque errors) |

Order: add the disturbance state first, since it fixes the friction oscillation. Then add the
slow integrator on φ for position holding and references. They work at different speeds, so
they don't fight each other much.

## Plan for the physical robot

1. **Cancel Coulomb friction with feedforward**, outside the linear model:
   ```python
   u = -K @ x + tau_c * np.tanh(dpsi / eps)   # eps ~ 0.5–1 rad/s
   ```
   Use about 70–80% of the identified `tau_c`. Overcompensating, or using a hard `sign()`,
   causes chatter near zero speed. The disturbance state above may replace this.
2. **Identify parameters on the real hardware:**
   - Breakaway (Coulomb) friction: with the wheel off the ground, slowly ramp the PWM and note
     where it starts to turn.
   - Viscous friction and back-EMF: steady-state speed at several voltages, plus a coast-down test.
     The speed-vs-voltage fit also pins down the placeholder motor constants (Kt, Kb, Rm).
   - Reflected rotor inertia (armature): motor datasheet J_rotor × gear ratio².
   - Encoder resolution: is the encoder on the motor shaft (×30 counts per wheel rev), and is
     it ×4 quadrature decoded? Update `TICKS_PER_REV` to match.
3. **Be less aggressive.** Gearbox backlash usually causes more limit-cycling than friction.
   Poles at −25 rad/s are aggressive once encoder quantization, IMU filtering and loop delay
   are involved. LQR, or slower poles around −10 to −15, tends to transfer better.
4. **Stress-test in MuJoCo before hardware:** a one-sample control delay and ±20% parameter
   errors.

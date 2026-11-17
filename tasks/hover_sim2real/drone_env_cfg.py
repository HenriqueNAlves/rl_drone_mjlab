"""A-to-B flight to a point, on the ARX landing environment.

This is ``tasks/tilted_landing_arx/drone_env_cfg.py`` with the tower and the
platform removed:

* there is no tower, no landing platform and no tilt-qualified success. The
  goal is a point in free space, ``(2.0, 2.0, 0.42)`` -- the x/y of the old pad
  centre and the height of the old stack top, so the point sits exactly where
  the landing task used to put its target;
* success is distance and speed only, held for ``_SUCCESS_HOLD_S``: the aircraft
  must stay within ``_SUCCESS_POS_TOL`` and slower than ``_SUCCESS_VEL_TOL``
  for five consecutive seconds. Nothing asks it to match a surface angle, and
  no contact is required. The hold is what makes "arrive" mean "can hover":
  touching the point and drifting through it does not count.

Everything that makes the plant the plant is unchanged: the ARX action model,
the sensor corruption, the domain randomization, the random spawn annulus and
the 50 Hz timing. The observation is still 15 values in the landing policy's
order, with one deliberate difference in frame: ``rel_pos`` is rotated into the
body frame (FRD) instead of being left in world coordinates. A world-frame
offset carries no heading information -- with a point goal, ``target_up`` is
world +Z, i.e. exactly ``-gravity`` -- so the policy could not tell which way
it was facing and steered by yawing. Body-frame ``rel_pos`` makes the heading
observable and the approach yaw-invariant. ``target_up`` stays in the vector
(world +Z in the body frame) so the width and term order are unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mujoco
import torch
from mjlab.actuator.actuator import TransmissionType
from mjlab.actuator.xml_actuator import XmlActuatorCfg
from mjlab.entity import (
  Entity,
  EntityArticulationInfoCfg,
  EntityCfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import (
  dr,
  projected_gravity,
  time_out,
)
from mjlab.envs.mdp.actions import SiteEffortAction, SiteEffortActionCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import (
  ObservationGroupCfg,
  ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensor, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_from_euler_xyz,
)
from mjlab.utils.noise import (
  GaussianNoiseCfg,
  NoiseModelWithAdditiveBiasCfg,
  UniformNoiseCfg,
)
from mjlab.viewer import ViewerConfig

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DRONE_XML: Path = Path(__file__).parent / "drone.xml"
_DRONE_CFG = SceneEntityCfg("drone")

# Nominal spawn point and the goal point. The spawn annulus is the ARX one; the
# goal is the old platform centre projected onto free space.
_SPAWN_HEIGHT = 0.5                                 # m, mean spawn altitude
_SPAWN = (0.0, 0.0, _SPAWN_HEIGHT)
_TARGET_XY = (2.0, 2.0)
_TARGET = (_TARGET_XY[0], _TARGET_XY[1], 0.42)


_SITE_NAMES = ("rotor_fl", "rotor_fr", "rotor_rl", "rotor_rr")

_MIN_HEIGHT = 0.05
_MAX_POS_XY = 10.0
_MAX_VEL = 20.0

# Episode duration in seconds. Longer than the landing task's 10 s on purpose:
# a success now requires a 5 s hold *after* the approach, so the episode has to
# fit travel from the spawn annulus (up to 4 m out) plus the hold plus some
# settling. 12 s leaves 7 s for the approach. Finishing is made to pay by the
# success bonus (below), not by a short clock.
_EPISODE_LENGTH_S = 12.0

# Safety net: terminate once the drone tilts past this angle from upright,
# so an inverted, unrecoverable drone doesn't spin out of control.
_MAX_TILT_RAD = math.radians(90.0)

# --- Reward weights -------------------------------------------------------
# Negative shaping (closer / slower is better) plus a positive alive bonus.
# The alive term is what makes surviving better than terminating; keep it
# >= the spawn distance (2.83 m) or a surviving step goes net-negative.
_REWARD_DISTANCE = 1.0
_REWARD_SPEED = 0.02
_REWARD_CLOSING = 0.5
_REWARD_RATE = 0.01
_REWARD_ALIVE = 3.0
# Yaw rate, separately weighted. `rate` (above) treats all three axes alike and
# is almost free (0.01 * 7 rad/s * 0.02 = 0.0014 per step), which let the
# policy park the yaw channel at a constant spin -- a frisbee that still flies
# to the goal, because the body-frame observation is yaw-invariant. A constant
# spin is also perfectly smooth, so the action-difference penalty never sees
# it. This is the term that prices it: 1.5 * 1 rad/s * 0.02 = 0.03 per step,
# against +0.06 from `alive`; a 7 rad/s spin costs 0.21 per step.
_REWARD_YAW_RATE = 1.5

# Approach speed envelope. The aircraft may carry only as much speed as it can
# still shed in the distance that remains:
#
#   v_max(d) = sqrt(2 * a * d)
#
# Below that it is free; above it the penalty grows with the overspeed. This is
# what makes the approach *anticipatory*. Without it, the policy cruised at
# ~4.8 m/s and crossed 1 m from the goal at 4.5 m/s -- which needs 2.5 m to
# stop, so it physically could not avoid overshooting (measured: 0.22 m past
# the goal plane in play, 0.29 m under DR, then turning round and coming back;
# 1.4x the straight-line path). `a` is set below the ~6.5 m/s^2 the airframe
# actually achieves in a 14 deg tilt, so the envelope stays feasible even at
# the weak end of the thrust-to-weight spread.
_APPROACH_DECEL = 4.0      # m/s^2
_REWARD_APPROACH = 3.0

# `closing_speed` stops paying inside this radius. It is a speed reward in
# disguise: 0.5 * 5 m/s * 0.02 = 0.05 per step, as much as `alive`, which is
# what drove the 4.8 m/s cruise. It also pays *again* on the way back from an
# overshoot, so it rewarded swooping. Outside the radius it still does its job:
# telling the policy which way the goal is, from far away.
_CLOSING_GATE_RADIUS = 1.5  # m

_PENALTY_CRASH = 150.0
_PENALTY_TILT = 150.0
_PENALTY_RUNAWAY = 150.0
_PENALTY_TIMEOUT = 60.0
# Terminal bonus for reaching the goal. One-shot value = weight * dt, so this
# pays 400. At 5000 it paid only 100, while surviving just outside the
# tolerance for a 12 s episode collects ~36 alive plus at most ~60 path; 400 is
# deliberately much larger than that so finishing beats loitering.
_REWARD_SUCCESS = 20000.0

# Route efficiency. No per-step term measures the path flown: the distance term
# is "how close am I *now*" and `closing_speed` refunds the return leg. This
# pays once, at success, for how close the flown arc length was to the straight
# line from the spawn (see `_PathTracker`):
#
#   eff = spawn_distance / path_flown
#   q   = clamp((eff - LOW) / (HIGH - LOW), 0, 1)
_PATH_EFF_LOW = 0.70     # at or below: no bonus
_PATH_EFF_HIGH = 0.90    # at or above: full bonus
_REWARD_PATH = 3000.0

# Success tolerances: distance and speed only. There is no platform and no
# target attitude, so no tilt or contact condition.
_SUCCESS_POS_TOL = 0.20     # m
_SUCCESS_VEL_TOL = 0.15     # m/s

# How long those tolerances must be met without interruption. This is the whole
# difference between "flew past the point" and "can hold it": a fixed-wing-style
# fly-through is easy, a hover is not. Counted in control steps, not seconds,
# because the counter runs once per policy step.
_SUCCESS_HOLD_S = 5.0
_HOLD_STEPS = round(_SUCCESS_HOLD_S / 0.02)   # 250 at 50 Hz


# ---------------------------------------------------------------------------
# Domain randomization
# ---------------------------------------------------------------------------
# One block, one half-width per parameter. `_PCT` knobs are relative (0.10 =
# +-10 % of the nominal), `_ABS` knobs are in the parameter's own unit. The
# values below are the FULL spread; `_DR_SCALE` multiplies all of them at once.
# Nothing else about the aircraft is randomized. Sensor error is a separate
# story: see `_OBS_*` below, which is on by default and not scaled by
# `_DR_SCALE`.
#
# Randomization curriculum (manual, like the tilt ladder):
#   0.0 -- deterministic aircraft. Nominal mass / inertia / thrust / COM. The
#          spawn annulus is still on: it belongs to the task, not the aircraft.
#          The real 35 ms motor lag and 15 ms transport delay stay on, because
#          those are physics, not uncertainty.
#   0.5 -- half the spread below.
#   1.0 -- the spread below.
_DR_SCALE = 1.0

# --- Stage A: propulsion / body -------------------------------------------
_DR_MASS_PCT = 0.10        # 0.160 kg  -> 0.144 .. 0.176
_DR_INERTIA_PCT = 0.30     # extra shape spread on top of the mass scaling
_DR_COM_ABS = 0.003        # m, COM shift per axis (+-3 mm)
# Thrust-to-weight. This is the payload / battery term: mass alone cannot
# change the ratio here, because the plant writes c * m * g, so a heavier
# airframe is automatically stronger. ±30 % is a sagging 6S pack, which really
# does lose that much (thrust goes as RPM^2, and voltage sags ~20 %).
_DR_THRUST_PCT = 0.30      # c -> c * (1 +- 0.30)
_DR_TAU_PCT = 0.30         # 35 ms -> 24 .. 46
_DR_DELAY_ABS = 0.010      # s,   15 ms -> 5 .. 25 ms

# --- Stage A: contact ------------------------------------------------------
# Ground friction, absolute mu. Every geom currently sits at MuJoCo's default
# 1.0, so this only ever makes the contact surface slicker. With no platform,
# the ground plane is the only surface the drone can touch.
_DR_FRICTION = (0.60, 1.00)

# --- Nominals -------------------------------------------------------------
# The airframe nominals (mass, inertia, thrust per motor, yaw torque) live in
# `drone.xml` only; duplicating them here would let the two drift apart. The
# actuation nominals have no XML representation, so they live here.
_NOM_TAU_S = 0.035                      # s, thrust lag from the log
_NOM_DELAY_S = 0.015                    # s, transport delay from the log


# ---------------------------------------------------------------------------
# Observation corruption
# ---------------------------------------------------------------------------
# This is what the aircraft's estimator gets wrong, not how the aircraft
# responds. It is deliberately not part of `_DR_SCALE`: the plant can be
# deterministic while the sensors are still imperfect, and the real drone
# always has imperfect sensors.
#
# Three sources, three stories, and the errors are shared inside a group
# because that is how the real signals are produced:
#
#   MoCap     rel_pos, lin_vel        one camera stream: one lag, and velocity
#                                     consistent with the position it derives
#                                     from. Position noise is the accuracy of
#                                     the tracker (a few mm on a real rig).
#   gyro      ang_vel                 fast and precise, but it drifts: white
#                                     noise on top of a per-episode bias.
#   estimator gravity, target_up      both are the *same* estimated rotation
#                                     applied to different world vectors, so
#                                     they are wrong together. See
#                                     `_SharedTiltBias`.
#
# The numbers are hardware, not taste: gyro noise on these flight controllers
# is ~0.1 %, MoCap position ~2-5 mm, and the attitude estimate is good to
# 1-3 deg in steady flight. Inflating them does not make the sim more real --
# it makes the policy defend against an error that does not exist.
_OBS_NOISE_POS = 0.004                  # m,     MoCap position, 1 sigma
_OBS_NOISE_VEL = 0.03                   # m/s,   MoCap velocity, 1 sigma
_OBS_NOISE_RATE = 0.01                  # rad/s, gyro white noise, 1 sigma
_OBS_RATE_BIAS = 0.02                   # rad/s, per-episode gyro bias, +-
_OBS_NOISE_ATT = 0.01                   # unit vector, ~0.6 deg of estimator jitter
_OBS_TILT_BIAS_DEG = 1.5                # deg, per-episode attitude estimate error
_OBS_LAG_MOCAP = 1                      # control steps, 20 ms at 50 Hz
_OBS_LAG_ATT = 1                        # control steps


# ---------------------------------------------------------------------------
# Spawn area
# ---------------------------------------------------------------------------
# The drone starts anywhere in a flat annulus around the goal point, at a
# random altitude, and has to reach it from whatever bearing it drew. This is a
# property of the *task*, not of the aircraft, so it is deliberately not
# scaled by `_DR_SCALE`: it must stay randomized even when the aircraft is
# deterministic.
#
# The bounds are chosen against two hard limits:
#   near -- far enough that the drone does not start on top of the goal.
#   far  -- `runaway` fires at 10 m from the world origin and the goal sits
#           2.83 m out, so 4 m still leaves >= 3.1 m of margin. It also keeps
#           every spawn well inside the +-5 m `rel_pos` observation clamp.
#   high -- one 12 s episode has to cover the whole descent from the top of
#           this band, reach the point and still hold it for 5 s.
_SPAWN_DISTANCE_NEAR = 1.20                          # m, keep-out radius
_SPAWN_DISTANCE_FAR = 4.00                           # m
_SPAWN_HEIGHT_ABS = 0.35                             # +- m  (0.15 .. 0.85)
_SPAWN_SPEED_ABS = 0.10                              # +- m/s, per axis
_SPAWN_LEAN_ABS = math.radians(5.0)                  # +- rad, roll and pitch
# Full circle, unlike the landing template's +-15 deg. Relative bearing was
# already fully covered (heading and bearing to the goal were drawn
# independently), so this is not a task change; it removes an out-of-
# distribution axis for deployment. A real aircraft is placed at an arbitrary
# yaw, and body-frame `rel_pos` is what makes that harmless: the observation
# and the action are both in the body frame, so one policy covers every
# heading.
_SPAWN_HEADING_ABS = math.pi                         # +- rad, yaw (full circle)
_SPAWN_SPIN_ABS = 0.20                               # +- rad/s, per axis


# ---------------------------------------------------------------------------
# Aerodynamics (rotor drag)
# ---------------------------------------------------------------------------
# Motors only: the ARX filter prescribes the rate, so there is no rotor torque
# to cancel. (`_MAX_BODY_RATE` is reused as the ARX command scale.)
#
# The drone must not be able to spin faster than `_MAX_BODY_RATE`. Clamping the
# rate would hand that limit to the policy for free, so instead the airframe
# gets the drag that makes the limit an *equilibrium*: the drag torque cancels
# the peak rotor torque exactly at `_MAX_BODY_RATE`.
#
#   w_max = Q_peak / c   ->   c = Q_peak / w_max
#
# The rate is then only reachable with the rotors saturated, and it cannot be
# exceeded: above it the drag torque exceeds anything the rotors can produce.
#
# Q_peak is the same on roll and pitch (square frame, 0.065 m arm on both); yaw
# uses the rotor reaction torque instead of the arm.
_MAX_BODY_RATE = math.radians(500.0)    # rad/s, ceiling on every body rate
_ARM = 0.065                            # m,     mirrors drone.xml site pos
_THRUST_MAX = 1.04                      # N,     mirrors drone.xml ctrlrange
_YAW_COEFF = 0.017                      # N*m/N, mirrors drone.xml gear z

_DAMP_ROLL = 2.0 * _ARM * _THRUST_MAX / _MAX_BODY_RATE
_DAMP_PITCH = _DAMP_ROLL
_DAMP_YAW = 2.0 * _YAW_COEFF * _THRUST_MAX / _MAX_BODY_RATE


# ---------------------------------------------------------------------------
# Plant selection: four motors vs CTBR + ARX
# ---------------------------------------------------------------------------
# "motors" -- the policy drives the four rotors directly; the geometry turns
#             the forces into torque (delay, gain, lag per motor).
# "arx"    -- the policy drives [thrust, p, q, r]. A per-channel first-order
#             filter models the flight controller's *closed-loop* rate
#             response, and a rate servo turns that reference into body
#             torque, so contacts can still fight it.
_PLANT = "arx"

# Action scaling. `c = 1 + u[0]` is thrust in g, so hover is zero action.
_ARX_RATE_MAX_PQ = _MAX_BODY_RATE      # 8.73 rad/s, measured roll ceiling
_ARX_RATE_MAX_R = math.radians(505.0)  # 8.82 rad/s, measured yaw ceiling

# First-order lag per channel [p, q, r, c], seconds, identified from
# documents/btfl_001(in).csv by tools/identify_arx.py. The rates come from the
# Welch cross-spectrum of gyroSp -> gyroADC; a one-step least-squares fit does
# not work there because a smooth stick makes it fit the next sample well while
# getting the lag wrong. Thrust is a genuine one-pole, so OLS is fine:
# throttle -> mean(omega^2), R2 0.9997.
#
# The fitted values are command -> body rate, so they already include the
# flight controller's own rate loop. The servo below adds ~7 ms on top, which
# is why these sit slightly under the fit.
#   p/q  roll 38 ms, pitch 51 ms. One shared value puts the total at ~42 ms.
#   r    131 ms fitted -> 124 here plus servo.
#   c    40-43 ms fitted -> 37 here plus servo.
_ARX_TAU_PQ_S = 0.035
_ARX_TAU_R_S = 0.124
_ARX_TAU_C_S = 0.037
_ARX_DELAY_S = 0.015                   # transport delay, measured

# Rate servo: fraction of the rate error cancelled per physics substep. This
# is the discrete form of tau_servo = dt / alpha = 8 ms, comfortably inside
# the explicit-feedback stability limit (alpha must stay below 1).
_ARX_SERVO_ALPHA = 0.25
_ARX_GRAVITY = 9.81                    # m/s^2, thrust = c * m * g


# ---------------------------------------------------------------------------
# Sensors
# ---------------------------------------------------------------------------

# NOTE: the ground geom is created by MJLab's TerrainEntityCfg and is
# named "terrain" (see terrains/terrain_entity.py). Keep this pattern in
# sync if the terrain type changes. This is the only contact sensor the task
# needs: there is no platform and no tower left to watch.
_DRONE_GROUND_CONTACT_CFG = ContactSensorCfg(
  name="drone_ground_contact",
  primary=ContactMatch(mode="geom", pattern="drone_geom", entity="drone"),
  secondary=ContactMatch(mode="geom", pattern="terrain", entity=None),
  fields=("found", "force"),
  reduce="maxforce",
  num_slots=1,
  track_air_time=False,
)


# ---------------------------------------------------------------------------
# Entity
# ---------------------------------------------------------------------------

def _get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(_DRONE_XML))
  marker = spec.body("target_marker")
  marker.pos = list(_TARGET)
  # Shrink the target marker so it stays a point, not a surface: the default
  # 0.15 sphere would read as an object to land on.
  marker.geoms[0].size[:] = [0.04, 0.04, 0.04]
  return spec


_DRONE_ARTICULATION = EntityArticulationInfoCfg(
  # Motors only: the ARX term applies thrust and torque as one wrench, so these
  # actuators stay at ctrl = 0. They are kept so `_PLANT = "motors"` still runs.
  actuators=(
    XmlActuatorCfg(
      target_names_expr=_SITE_NAMES,
      transmission_type=TransmissionType.SITE,
    ),
  ),
)


_DRONE_INIT = EntityCfg.InitialStateCfg(
  pos=_SPAWN,
  joint_pos={".*": 0.0},
  joint_vel={".*": 0.0},
)


def _get_drone_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=_get_spec,
    articulation=_DRONE_ARTICULATION,
    init_state=_DRONE_INIT,
  )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _target_tensor(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Fixed goal position, world frame, z-up, one row per env."""
  asset: Entity = env.scene[_DRONE_CFG.name]
  return torch.tensor(
    _TARGET,
    device=asset.data.root_link_pos_w.device,
    dtype=asset.data.root_link_pos_w.dtype,
  ).expand(env.num_envs, 3)


def _target_up_tensor(env: ManagerBasedRlEnv) -> torch.Tensor:
  """World +Z, one row per env.

  A point has no normal. This keeps the 15-value interface of the landing
  policy (and therefore the bridge) unchanged; with a world-up target it is
  exactly ``-gravity`` in the body frame.
  """
  asset: Entity = env.scene[_DRONE_CFG.name]
  return torch.tensor(
    (0.0, 0.0, 1.0),
    device=asset.data.root_link_pos_w.device,
    dtype=asset.data.root_link_pos_w.dtype,
  ).expand(env.num_envs, 3)


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


def _log_half_width(pct: float) -> float:
  """Log-space half-width for a +-`pct` multiplicative randomization.

  `dr.pseudo_inertia` scales mass by ``exp(2*alpha)`` and each principal moment
  by ``exp(2*d)``, so a +-10 % change needs a +-0.5*ln(1.1) half-width.
  """
  return 0.5 * math.log1p(pct)


# Motors only: `ArxAction` below replaces this whole chain (delay, gain, lag,
# site forces, rotor drag) with one filter plus a rate servo.
@dataclass(kw_only=True)
class DrThrustActionCfg(SiteEffortActionCfg):
  """Site effort control with per-env thrust gain, motor lag and delay.

  `SiteEffortAction` writes the policy output straight to the actuator. The
  real chain has three extra pieces: the thrust coefficient is not known
  exactly, the motors spool up with a first-order lag (~35 ms), and the
  command arrives with a transport delay (~15 ms). All three need per-env
  state, which a stateless term cannot express, so they live in this term.
  """

  dr_scale: float = _DR_SCALE
  gain_pct: float = _DR_THRUST_PCT
  tau_nominal_s: float = _NOM_TAU_S
  tau_pct: float = _DR_TAU_PCT
  delay_nominal_s: float = _NOM_DELAY_S
  delay_abs_s: float = _DR_DELAY_ABS

  def build(self, env: ManagerBasedRlEnv) -> DrThrustAction:
    return DrThrustAction(self, env)


class DrThrustAction(SiteEffortAction):
  """`SiteEffortAction` plus gain, first-order lag and transport delay.

  ``apply_actions`` runs once per physics substep (2 ms), which is where the
  lag is integrated and the delay line is clocked; one policy step spans
  ``decimation`` substeps, so the filter is resolved at 500 Hz.
  """

  cfg: DrThrustActionCfg

  def __init__(self, cfg: DrThrustActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._dt = float(env.physics_dt)
    n = self.num_envs

    # Per-env actuation parameters, resampled on every episode reset.
    self._gain = torch.ones(n, 1, device=self.device)
    self._tau = torch.zeros(n, 1, device=self.device)
    self._delay_steps = torch.zeros(n, 1, dtype=torch.long, device=self.device)

    # Delay line. Length comes from the knob, not from the sample, so the
    # buffer never has to be reallocated mid-episode.
    max_delay_s = cfg.delay_nominal_s + cfg.delay_abs_s
    self._delay_len = max(1, round(max_delay_s / self._dt) + 1)
    self._history = torch.zeros(
      n, self._delay_len, self.action_dim, device=self.device
    )
    self._cursor = 0

    self._filtered = torch.zeros(n, self.action_dim, device=self.device)
    self._damp = torch.tensor(
      [_DAMP_ROLL, _DAMP_PITCH, _DAMP_YAW], device=self.device
    )
    self._sample(torch.arange(n, device=self.device))

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids=env_ids)
    if isinstance(env_ids, torch.Tensor):
      ids = env_ids.to(self.device)
    else:
      ids = torch.arange(self.num_envs, device=self.device)
    self._history[ids] = 0.0
    self._filtered[ids] = 0.0
    self._sample(ids)

  def _sample(self, ids: torch.Tensor) -> None:
    """Draw this episode's gain, time constant and delay.

    `dr_scale` scales the spread only: at 0 the aircraft is deterministic but
    still has the nominal motor lag and transport delay.
    """
    s = self.cfg.dr_scale
    k = ids.numel()

    u = torch.rand((k, 1), device=self.device)
    self._gain[ids] = 1.0 + s * self.cfg.gain_pct * (2.0 * u - 1.0)

    u = torch.rand((k, 1), device=self.device)
    tau = self.cfg.tau_nominal_s * (
      1.0 + s * self.cfg.tau_pct * (2.0 * u - 1.0)
    )
    self._tau[ids] = tau.clamp_min(0.0)

    u = torch.rand((k, 1), device=self.device)
    delay = self.cfg.delay_nominal_s + s * self.cfg.delay_abs_s * (2.0 * u - 1.0)
    steps = torch.round(delay.clamp_min(0.0) / self._dt)
    self._delay_steps[ids] = steps.clamp(max=self._delay_len - 1).long()

  def apply_actions(self) -> None:
    # Transport delay: push the command, read back the one from `delay_steps`
    # ago. Delay 0 reads the sample written on this very call.
    self._history[:, self._cursor] = self._processed_actions
    idx = torch.remainder(
      self._cursor - self._delay_steps[:, 0], self._delay_len
    )
    cmd = self._history[torch.arange(self.num_envs, device=self.device), idx]
    self._cursor = (self._cursor + 1) % self._delay_len

    # Thrust-coefficient uncertainty.
    cmd = cmd * self._gain

    # First-order motor lag. tau = 0 collapses to the identity (alpha = 1).
    alpha = 1.0 - torch.exp(-self._dt / self._tau.clamp_min(1e-6))
    self._filtered.add_(alpha * (cmd - self._filtered))

    self._entity.set_site_effort_target(
      self._filtered, site_ids=self._target_ids
    )
    self._apply_rotor_drag()

  def _apply_rotor_drag(self) -> None:
    """Aerodynamic torque opposing body rotation.

    This is a real torque on the body (``xfrc_applied``), not a clamp: it grows
    linearly with the body rate, so `_MAX_BODY_RATE` is the rate at which it
    exactly cancels the maximum rotor torque. Holding 500 deg/s therefore costs
    full saturation, and exceeding it is impossible.

    ``apply_actions`` is the only hook that runs once per physics *substep*,
    which is what the roll/pitch time constants (~34 ms) need -- a 50 Hz event
    would badly distort them.
    """
    entity = self._entity
    quat = entity.data.root_link_quat_w
    rate_b = quat_apply_inverse(quat, entity.data.root_link_ang_vel_w)
    torque_w = quat_apply(quat, -rate_b * self._damp)
    entity.write_external_wrench_to_sim(
      forces=None,
      torques=torque_w.unsqueeze(1),
      body_ids=[0],
    )


# ---------------------------------------------------------------------------
# CTBR + ARX action term
# ---------------------------------------------------------------------------
@dataclass(kw_only=True)
class ArxActionCfg(ActionTermCfg):
  """Collective-thrust + body-rate command through a first-order ARX filter.

  Elijah's model: four decoupled channels [p, q, r, c], each a one-pole lag
  ``x <- a*x + (1-a)*u`` with ``a = exp(-dt/tau)``. That is the *closed-loop*
  response of the flight controller, which is why it transfers to hardware:
  on a real drone the FC closes this loop for you.

  The last step differs. Elijah writes the filtered rate straight onto the
  body, which discards contact torque. Here the filter produces a *reference*
  and a rate servo produces the torque to track it, clipped at what four
  rotors can deliver. Free flight then matches his model; a hard impact can
  still overpower the aircraft and tip it over.
  """

  rate_max_pq: float = _ARX_RATE_MAX_PQ
  rate_max_r: float = _ARX_RATE_MAX_R
  tau_pq_s: float = _ARX_TAU_PQ_S
  tau_r_s: float = _ARX_TAU_R_S
  tau_c_s: float = _ARX_TAU_C_S
  delay_s: float = _ARX_DELAY_S
  servo_alpha: float = _ARX_SERVO_ALPHA
  dr_scale: float = _DR_SCALE
  tau_pct: float = _DR_TAU_PCT
  thrust_pct: float = _DR_THRUST_PCT
  delay_abs_s: float = _DR_DELAY_ABS

  def build(self, env: ManagerBasedRlEnv) -> ArxAction:
    return ArxAction(self, env)


class ArxAction(ActionTerm):
  """``[thrust, p, q, r]`` -> delay -> ARX lag -> rate reference -> torque.

  The action is FRD, matching the flight controller's axes: +p is
  right-wing-down, +q is nose-up, +r is nose-right (right-hand rule about
  front/right/down), and thrust is a scalar along the body's up axis (-z in
  FRD). The plant below runs in the simulator's FLU frame; ``process_actions``
  converts at the boundary.
  """

  cfg: ArxActionCfg

  def __init__(self, cfg: ArxActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._dt = float(env.physics_dt)
    n = self.num_envs

    # Raw action, physical command [p, q, r, c], filter state [p, q, r, c].
    self._raw = torch.zeros(n, 4, device=self.device)
    self._cmd = torch.zeros(n, 4, device=self.device)
    self._state = torch.zeros(n, 4, device=self.device)

    self._tau = torch.zeros(n, 4, device=self.device)
    self._thrust = torch.ones(n, device=self.device)
    self._delay_steps = torch.zeros(n, 4, dtype=torch.long, device=self.device)

    max_delay_s = cfg.delay_s + cfg.delay_abs_s
    self._delay_len = max(1, round(max_delay_s / self._dt) + 1)
    self._history = torch.zeros(n, self._delay_len, 4, device=self.device)
    self._cursor = 0

    # Peak torque available from four rotors at full differential thrust.
    self._torque_max = torch.tensor(
      [
        2.0 * _ARM * _THRUST_MAX,
        2.0 * _ARM * _THRUST_MAX,
        2.0 * _YAW_COEFF * _THRUST_MAX,
      ],
      device=self.device,
    )
    self._body_id = int(self._entity.indexing.root_body_id)

    all_ids = torch.arange(n, device=self.device)
    self._sample(all_ids)
    self._prime_hover(all_ids)

  @property
  def action_dim(self) -> int:
    return 4

  @property
  def channel_names(self) -> tuple[str, ...]:
    """Action-channel names, in Elijah's order: ``[thrust, p, q, r]``."""
    return ("thrust", "p", "q", "r")

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw[:] = actions.clamp(-1.0, 1.0)
    # The policy speaks FRD (x forward, y right, z down), the servo compares
    # against FLU body rates, so pitch and yaw flip sign. Roll and thrust do
    # not: +p is right-wing-down in both, and thrust is a scalar along the
    # body's up axis (-z in FRD).
    self._cmd[:, 0] = self._raw[:, 1] * self.cfg.rate_max_pq    # p
    self._cmd[:, 1] = -self._raw[:, 2] * self.cfg.rate_max_pq   # q: + is nose-up
    self._cmd[:, 2] = -self._raw[:, 3] * self.cfg.rate_max_r    # r: + is nose-right
    self._cmd[:, 3] = (1.0 + self._raw[:, 0]) * self._thrust    # c, in g

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if isinstance(env_ids, torch.Tensor):
      ids = env_ids.to(self.device)
    else:
      ids = torch.arange(self.num_envs, device=self.device)
    self._sample(ids)
    self._prime_hover(ids)

  def _prime_hover(self, ids: torch.Tensor) -> None:
    """Start at rest with the collective already holding hover.

    Without this every episode begins in free fall for one thrust time
    constant, which is not what the aircraft does when it is already airborne.
    """
    self._state[ids] = 0.0
    self._state[ids, 3] = 1.0
    self._history[ids] = 0.0
    # The filter runs on the *command*, so the command that produces a hover
    # output is 1/thrust_scale on a weak aircraft.
    self._history[ids, :, 3] = (1.0 / self._thrust[ids]).unsqueeze(-1)

  def _sample(self, ids: torch.Tensor) -> None:
    s = self.cfg.dr_scale
    k = ids.numel()
    nominal = torch.tensor(
      [
        self.cfg.tau_pq_s,
        self.cfg.tau_pq_s,
        self.cfg.tau_r_s,
        self.cfg.tau_c_s,
      ],
      device=self.device,
    )

    u = torch.rand((k, 4), device=self.device)
    tau = nominal * (1.0 + s * self.cfg.tau_pct * (2.0 * u - 1.0))
    self._tau[ids] = tau.clamp_min(1e-4)

    u = torch.rand((k, 4), device=self.device)
    delay = self.cfg.delay_s + s * self.cfg.delay_abs_s * (2.0 * u - 1.0)
    steps = torch.round(delay.clamp_min(0.0) / self._dt)
    self._delay_steps[ids] = steps.clamp(max=self._delay_len - 1).long()

    # Thrust-to-weight: the payload / battery draw. Per episode, not per step.
    u = torch.rand((k,), device=self.device)
    self._thrust[ids] = 1.0 + s * self.cfg.thrust_pct * (2.0 * u - 1.0)

  def apply_actions(self) -> None:
    # Transport delay, per channel and per env. Delay 0 reads the sample
    # written on this very call.
    self._history[:, self._cursor] = self._cmd
    idx = torch.remainder(
      self._cursor - self._delay_steps, self._delay_len
    ).unsqueeze(1)
    delayed = self._history.gather(1, idx).squeeze(1)
    self._cursor = (self._cursor + 1) % self._delay_len

    # One-pole ARX per channel: x <- a*x + (1-a)*u, unit DC gain.
    a = torch.exp(-self._dt / self._tau)
    self._state = a * self._state + (1.0 - a) * delayed

    quat = self._entity.data.root_link_quat_w
    omega_b = quat_apply_inverse(quat, self._entity.data.root_link_ang_vel_w)

    # Rate servo. The gain is I / tau_servo, so the closed-loop rate error
    # decays by `servo_alpha` per substep. Clipped at the airframe's peak
    # differential torque, which is what lets a propeller strike win.
    inertia = self._entity.data.model.body_inertia[:, self._body_id]
    torque_b = (self.cfg.servo_alpha / self._dt) * inertia * (
      self._state[:, :3] - omega_b
    )
    torque_b = torch.clamp(torque_b, -self._torque_max, self._torque_max)
    torque_w = quat_apply(quat, torque_b)

    # Thrust along body +z, in g, at the body origin (which is the COM here).
    mass = self._entity.data.model.body_mass[:, self._body_id]
    force_b = torch.zeros(self.num_envs, 3, device=self.device)
    force_b[:, 2] = self._state[:, 3] * mass * _ARX_GRAVITY
    force_w = quat_apply(quat, force_b)

    self._entity.write_external_wrench_to_sim(
      forces=force_w.unsqueeze(1),
      torques=torque_w.unsqueeze(1),
      body_ids=[0],
    )


# ---------------------------------------------------------------------------
# Domain randomization events
# ---------------------------------------------------------------------------


def _reset_drone_around_target(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  distance_near: float = _SPAWN_DISTANCE_NEAR,
  distance_far: float = _SPAWN_DISTANCE_FAR,
  height_abs: float = _SPAWN_HEIGHT_ABS,
  speed_abs: float = _SPAWN_SPEED_ABS,
  lean_abs: float = _SPAWN_LEAN_ABS,
  heading_abs: float = _SPAWN_HEADING_ABS,
  spin_abs: float = _SPAWN_SPIN_ABS,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
) -> None:
  """Drop the drone at a random point in the spawn annulus."""
  asset: Entity = env.scene[asset_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  n = len(env_ids)
  device = env.device

  def symmetric(count: int, half: float) -> torch.Tensor:
    """Uniform in [-half, half]; exactly 0.0 when `half` is 0.0."""
    return half * (2.0 * torch.rand(count, device=device) - 1.0)

  # Uniform over *area*, not over radius: taking sqrt keeps the density
  # constant per square metre, so a far spawn is as likely as a near one. A
  # plain uniform radius would pile the samples onto the near edge.
  u = torch.rand(n, device=device)
  dist = torch.sqrt(
    distance_near**2 + u * (distance_far**2 - distance_near**2)
  )
  angle = 2.0 * math.pi * torch.rand(n, device=device)
  target_xy = torch.tensor(_TARGET[:2], device=device, dtype=torch.float32)
  xy = target_xy + dist.unsqueeze(-1) * torch.stack(
    (torch.cos(angle), torch.sin(angle)), dim=-1
  )
  pos = torch.cat(
    (xy, (_SPAWN[2] + symmetric(n, height_abs)).unsqueeze(-1)), dim=-1
  )
  # Deliberately NOT offset by env_origins. Every world has its own copy of the
  # scene at the same local coordinates, and every term (reward, observation,
  # success) reads those coordinates. Adding the grid origin would move the
  # spawn away from the fixed goal.
  # `env_origins` is a grid bookkeeping offset that nothing else in this scene
  # applies.

  quat = quat_from_euler_xyz(
    symmetric(n, lean_abs), symmetric(n, lean_abs), symmetric(n, heading_abs)
  )

  asset.write_root_link_pose_to_sim(torch.cat((pos, quat), dim=-1), env_ids=env_ids)
  vel = speed_abs * (2.0 * torch.rand(n, 3, device=device) - 1.0)
  spin = spin_abs * (2.0 * torch.rand(n, 3, device=device) - 1.0)
  asset.write_root_link_velocity_to_sim(
    torch.cat((vel, spin), dim=-1), env_ids=env_ids
  )


def _dr_events() -> dict[str, EventTermCfg]:
  """Startup / reset randomization.

  `reset_base` is always present: the spawn ring belongs to the task, not to
  the aircraft, so it does not scale with `_DR_SCALE`. Everything below it is
  empty when `_DR_SCALE` is 0.
  """
  events: dict[str, EventTermCfg] = {
    "reset_base": EventTermCfg(
      func=_reset_drone_around_target,
      mode="reset",
      params={
        "distance_near": _SPAWN_DISTANCE_NEAR,
        "distance_far": _SPAWN_DISTANCE_FAR,
        "height_abs": _SPAWN_HEIGHT_ABS,
        "speed_abs": _SPAWN_SPEED_ABS,
        "lean_abs": _SPAWN_LEAN_ABS,
        "heading_abs": _SPAWN_HEADING_ABS,
        "spin_abs": _SPAWN_SPIN_ABS,
        "asset_cfg": _DRONE_CFG,
      },
    ),
    # Sensor error is per episode, not per step, so it is drawn here rather
    # than by the noise pipeline (which has no reset hook of its own).
    "reset_obs_bias": EventTermCfg(func=_reset_obs_corruption, mode="reset"),
  }
  if _DR_SCALE <= 0.0:
    return events

  half_mass = _log_half_width(_DR_SCALE * _DR_MASS_PCT)
  half_inertia = _log_half_width(_DR_SCALE * _DR_INERTIA_PCT)

  # Mass, inertia and COM in one physically consistent draw: `alpha` is a
  # density change (mass and inertia move together), `d` is a shape change
  # that leaves mass alone, `t` shifts the COM.
  events["dr_body"] = EventTermCfg(
    func=dr.pseudo_inertia,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("drone", body_names=("drone",)),
      "alpha_range": (-half_mass, half_mass),
      "d_range": (-half_inertia, half_inertia),
      "t_range": (-_DR_SCALE * _DR_COM_ABS, _DR_SCALE * _DR_COM_ABS),
    },
  )
  # Ground friction. With no platform, the only contact surface left is the
  # terrain, so the spread is applied there.
  lo, hi = _DR_FRICTION
  mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
  events["dr_friction"] = EventTermCfg(
    func=dr.geom_friction,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("terrain", geom_names=(".*",)),
      "ranges": (mid - _DR_SCALE * half, mid + _DR_SCALE * half),
      "operation": "abs",
    },
  )
  return events


# ---------------------------------------------------------------------------
# Frame convention
# ---------------------------------------------------------------------------
# The simulator is authored FLU: x forward, y left, z up, because MuJoCo's
# gravity and the drone model are z-up. The real aircraft is FRD: x forward,
# y right, z down -- that is the frame every flight controller uses, and it is
# the frame the log this plant was identified from is logged in (`gyroADC`).
#
# So the *policy interface* is FRD and the *physics* stays FLU. The boundary
# converts. FLU -> FRD is the fixed rotation diag(1, -1, -1): 180 degrees about
# the body x axis, which leaves the forward axis and every roll quantity alone
# and flips the lateral and vertical ones.
#
# Converting here rather than in the deployment bridge means an identified tau
# transfers to the real aircraft without a sign table, and that a sign bug is
# a bug in one place instead of two.


def _flu_to_frd(v: torch.Tensor) -> torch.Tensor:
  """Express a body-frame vector (FLU) in FRD. Forward/roll are unchanged."""
  return torch.stack((v[..., 0], -v[..., 1], -v[..., 2]), dim=-1)


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------

class _SharedTiltBias:
  """Per-episode attitude error, worn by `gravity` and `target_up` alike.

  Both are the same estimated rotation applied to different world vectors, so
  on a real aircraft they are wrong *together*. Sampling them separately would
  let the two disagree about which way is up, which no estimator can do, and
  the policy would spend capacity on a distinction that does not exist.

  Applied as a small rotation (``v + delta x v``), not an additive offset: a
  component along ``v`` would change the length of a unit vector, and no
  attitude filter outputs a 1.03-long "unit" vector.
  """

  def __init__(self, std_deg: float = _OBS_TILT_BIAS_DEG) -> None:
    self._std = math.radians(std_deg)
    self._delta: torch.Tensor | None = None

  def resample(
    self,
    env_ids: torch.Tensor | slice | None,
    num_envs: int,
    device: torch.device | str,
  ) -> None:
    if self._delta is None or self._delta.shape[0] != num_envs:
      self._delta = torch.zeros((num_envs, 3), device=device)
    ids = slice(None) if env_ids is None else env_ids
    n = self._delta[ids].shape[0]
    self._delta[ids] = torch.randn((n, 3), device=device) * self._std

  def apply(self, v: torch.Tensor) -> torch.Tensor:
    if self._delta is None:  # first frame, before any reset event ran
      return v
    return v + torch.linalg.cross(self._delta[: v.shape[0]], v, dim=-1)


_tilt_bias = _SharedTiltBias()


def _reset_obs_corruption(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice | None
) -> None:
  """Give every new episode a fresh set of per-episode sensor errors."""
  _tilt_bias.resample(env_ids, env.num_envs, env.device)


def drone_rel_pos(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
  enable_tilt_bias: bool = True,
) -> torch.Tensor:
  """Goal position in the body frame, FRD: (forward, right, down), metres.

  Body frame, not world. A world-frame offset is a direction in *world*
  coordinates, and the rest of the observation carries no rotation between
  world and body -- with a world-up target, `target_up` is exactly `-gravity`,
  so heading was unobservable and the policy had to steer by yawing until the
  error happened to line up (a limit cycle, measured: 10-29 m flown for a
  1-4 m goal, 360-2500 deg of yaw per episode).

  Rotated into the body frame, "where the goal is" arrives in the same axes
  the action is expressed in, so the mapping from observation to command is
  yaw-invariant and one policy covers every heading.

  The rotation uses the attitude estimate, so it wears the same per-episode
  estimator error as `gravity` and `target_up`: on the aircraft all three are
  the *same* wrong rotation applied to world vectors, not three independent
  corruptions. A +-1.5 deg frame error moves a 4 m offset by ~0.1 m, which is
  why it must be shared rather than added on top.
  """
  asset: Entity = env.scene[asset_cfg.name]
  offset_w = asset.data.root_link_pos_w - _target_tensor(env)
  v = _flu_to_frd(quat_apply_inverse(asset.data.root_link_quat_w, offset_w))
  v = torch.clamp(v, -5.0, 5.0)
  return _tilt_bias.apply(v) if enable_tilt_bias else v


def drone_lin_vel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
) -> torch.Tensor:
  """Linear velocity in the body frame, FRD: (forward, right, down)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.clamp(_flu_to_frd(asset.data.root_link_lin_vel_b), -5.0, 5.0)


def drone_ang_vel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
) -> torch.Tensor:
  """Body rates in FRD: (p, q, r) = right-wing-down, nose-up, nose-right."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.clamp(_flu_to_frd(asset.data.root_link_ang_vel_b), -5.0, 5.0)


def target_up_body(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
  enable_tilt_bias: bool = True,
) -> torch.Tensor:
  """World +Z expressed in the body frame, FRD (3,).

  With a level goal there is no surface normal to match, so this is the same
  information as `gravity` with the sign flipped (a level drone reads
  ``(0, 0, -1)``). It is kept because it is part of the 15-value interface the
  landing policy and the deployment bridge already share.
  """
  asset: Entity = env.scene[asset_cfg.name]
  n = _target_up_tensor(env)
  v = _flu_to_frd(quat_apply_inverse(asset.data.root_link_quat_w, n))
  return _tilt_bias.apply(v) if enable_tilt_bias else v


def projected_gravity_frd(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
  enable_tilt_bias: bool = True,
) -> torch.Tensor:
  """Gravity direction in the body frame, FRD. Level flight reads (0, 0, 1)."""
  v = _flu_to_frd(projected_gravity(env, asset_cfg))
  return _tilt_bias.apply(v) if enable_tilt_bias else v


# ---------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------

def distance_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
) -> torch.Tensor:
  """-distance to the goal: a straight line, closer is better.

  Clamped at ``_REWARD_ALIVE`` so that ``alive + distance`` is never
  negative: there is no reachable state where ending the episode beats
  surviving.
  """
  asset: Entity = env.scene[asset_cfg.name]
  dist = torch.norm(
    asset.data.root_link_pos_w - _target_tensor(env), dim=-1
  )
  return -torch.clamp(dist, max=_REWARD_ALIVE)


def speed_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  speed = torch.norm(asset.data.root_link_lin_vel_w, dim=-1)
  return -torch.clamp(speed, max=20.0)


class _PathTracker:
  """Accumulates the arc length flown since the episode started.

  The first sample after a reset records the origin distance and contributes
  no movement, so this reads the pose in `update` rather than in `reset`: the
  reset hook can run before the spawn event has written the new pose.
  """

  def __init__(self, env: ManagerBasedRlEnv) -> None:
    self._prev = torch.zeros(env.num_envs, 3, device=env.device)
    self._start = torch.zeros(env.num_envs, device=env.device)
    self._path = torch.zeros(env.num_envs, device=env.device)
    self._fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._fresh[ids] = True

  def update(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    pos = env.scene[_DRONE_CFG.name].data.root_link_pos_w
    first = self._fresh
    step = torch.norm(pos - self._prev, dim=-1)
    self._path = torch.where(
      first, torch.zeros_like(self._path), self._path + step
    )
    self._start = torch.where(
      first, torch.norm(pos - _target_tensor(env), dim=-1), self._start
    )
    # Clone: `pos` may be a view into a buffer that the next physics step
    # overwrites in place.
    self._prev = pos.clone()
    self._fresh = torch.zeros_like(first)
    eff = self._start / self._path.clamp_min(1e-6)
    return eff.clamp(max=1.0)


class _HoldTracker:
  """Counts how many consecutive steps the aircraft has parked at the goal.

  Success is no longer instantaneous. The tolerances in `_at_goal` have to be
  met for `_HOLD_STEPS` steps in a row, which is what separates "passed the
  point" from "can hover there". The count is a plain counter, not a decaying
  timer: one step outside the ball zeroes it, so 5 s means 5 s.

  One instance per term that needs it (reward, termination, metric). They
  cannot disagree, because each is recomputed from the same physics state
  exactly once per control step. The managers also call `reset(env_ids)` on
  class terms for every environment they reset, which is the only per-episode
  state here.
  """

  def __init__(self, env: ManagerBasedRlEnv) -> None:
    self._count = torch.zeros(
      env.num_envs, dtype=torch.long, device=env.device
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._count[ids] = 0

  def update(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """Advance the counter; True where the hold has just completed."""
    holding = _at_goal(env)
    self._count = torch.where(
      holding, self._count + 1, torch.zeros_like(self._count)
    )
    return self._count >= _HOLD_STEPS


class PathEfficiencyBonus:
  """One-shot bonus at success for flying the direct line.

  Terminal on purpose: it never enters the per-step sum, so it cannot touch
  the ``alive >= distance`` floor, make dying attractive, or create a hover
  basin. It also cannot be collected without completing the hold.

  It pays on the *completing* step only. Keying it on the instantaneous
  tolerance test would pay on every step of the hold -- 60 per step, which
  would dwarf the success bonus itself.
  """

  def __init__(self, cfg: Any, env: ManagerBasedRlEnv) -> None:
    del cfg  # thresholds are module constants
    self._tracker = _PathTracker(env)
    self._hold = _HoldTracker(env)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._tracker.reset(env_ids)
    self._hold.reset(env_ids)

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    eff = self._tracker.update(env)
    done = self._hold.update(env)
    span = _PATH_EFF_HIGH - _PATH_EFF_LOW
    quality = ((eff - _PATH_EFF_LOW) / span).clamp(0.0, 1.0)
    return torch.where(done, quality, torch.zeros_like(quality))


class PathEfficiencyMetric:
  """Logs route efficiency on the step the hold completes (0 otherwise)."""

  def __init__(self, cfg: Any, env: ManagerBasedRlEnv) -> None:
    del cfg
    self._tracker = _PathTracker(env)
    self._hold = _HoldTracker(env)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._tracker.reset(env_ids)
    self._hold.reset(env_ids)

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    eff = self._tracker.update(env)
    done = self._hold.update(env)
    return torch.where(done, eff, torch.zeros_like(eff))


def closing_speed(
  env: ManagerBasedRlEnv,
  gate_radius: float = _CLOSING_GATE_RADIUS,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
) -> torch.Tensor:
  """Velocity component pointing at the goal, outside ``gate_radius``.

  Far away this is a useful "which way is the goal" signal. Inside the gate it
  is switched off: there it is a pure speed reward, worth as much per step as
  the alive bonus, and it pays again on the way back from an overshoot. The
  near-field version of "approach well" is `approach_speed_penalty`, which
  measures the speed against what can still be stopped.
  """
  asset: Entity = env.scene[asset_cfg.name]
  to_goal = _target_tensor(env) - asset.data.root_link_pos_w
  dist = torch.norm(to_goal, dim=-1)
  direction = to_goal / dist.unsqueeze(-1).clamp_min(1e-6)
  closing = (asset.data.root_link_lin_vel_w * direction).sum(dim=-1)
  far = (dist > gate_radius).float()
  return torch.clamp(closing, -10.0, 10.0) * far


def approach_speed_penalty(
  env: ManagerBasedRlEnv,
  decel: float = _APPROACH_DECEL,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
) -> torch.Tensor:
  """-overspeed against the speed that can still be stopped in time.

  ``v_max = sqrt(2 * decel * d)`` is the fastest the aircraft may be while
  still able to come to rest at the goal. The term is exactly zero whenever the
  aircraft is slow enough (or far enough out), so it does not tax a good
  trajectory and cannot create a hover basin; it bites only in the last couple
  of metres, where the old policy was still doing 4.5 m/s and therefore had to
  overshoot.
  """
  asset: Entity = env.scene[asset_cfg.name]
  dist = torch.norm(
    asset.data.root_link_pos_w - _target_tensor(env), dim=-1
  )
  speed = torch.norm(asset.data.root_link_lin_vel_w, dim=-1)
  v_max = torch.sqrt(2.0 * decel * dist.clamp_min(0.0))
  return -torch.relu(speed - v_max)


def alive_bonus(
  env: ManagerBasedRlEnv,
  minimum_height: float = _MIN_HEIGHT,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
) -> torch.Tensor:
  """+1 while the drone stays above the minimum height."""
  asset: Entity = env.scene[asset_cfg.name]
  return (asset.data.root_link_pos_w[:, 2] > minimum_height).float()


def crash_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str = "drone_ground_contact",
) -> torch.Tensor:
  """-1 on the step the drone contacts the ground.

  Reads the same contact sensor as the ``ground_collision`` termination,
  so the penalty and the reset fire on the same event.
  """
  sensor: ContactSensor = env.scene.sensors[sensor_name]
  data = sensor.data
  if data.force is None:
    return torch.zeros(env.num_envs, device=env.device)
  force_mag = torch.norm(data.force, dim=-1)
  return -(force_mag > 1.0).any(dim=-1).float()


def tilt_penalty(
  env: ManagerBasedRlEnv,
  max_tilt: float = _MAX_TILT_RAD,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
) -> torch.Tensor:
  """-1 on the step the drone tips past the tilt limit.

  Mirrors the ``tilted_over`` termination so the penalty and the reset
  fire on the same event.
  """
  return -tilted_over(env, max_tilt=max_tilt, asset_cfg=asset_cfg).float()


def runaway_penalty(
  env: ManagerBasedRlEnv,
  max_xy: float = _MAX_POS_XY,
  max_vel: float = _MAX_VEL,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
) -> torch.Tensor:
  """-1 on the step the drone flies out of bounds.

  Mirrors the ``runaway`` termination so the penalty and the reset fire
  on the same event.
  """
  return -runaway(env, max_xy=max_xy, max_vel=max_vel, asset_cfg=asset_cfg).float()


def timeout_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
  """-1 on the final step of an episode that reached the time limit.

  Mirrors the ``time_out`` termination. This is the mildest penalty:
  every other early exit (crash / tilt / runaway) costs more, so it only
  nudges the policy toward reaching the goal rather than merely surviving.
  """
  return -(env.episode_length_buf >= env.max_episode_length).float()


def rate_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  rate = torch.norm(asset.data.root_link_ang_vel_w, dim=-1)
  return -torch.clamp(rate, max=20.0)


def yaw_rate_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
) -> torch.Tensor:
  """-|yaw rate|: the price of spinning on the spot.

  Body-z rate, so the magnitude is the same in FLU and FRD and there is no
  sign to get wrong. Yaw is the one rotational axis the task never needs:
  with body-frame `rel_pos`, translation is yaw-invariant, so an unpenalized
  yaw channel is a free degree of freedom that PPO parks at a constant spin.
  """
  asset: Entity = env.scene[asset_cfg.name]
  return -torch.clamp(asset.data.root_link_ang_vel_b[:, 2].abs(), max=10.0)


def _at_goal(
  env: ManagerBasedRlEnv,
  pos_tol: float = _SUCCESS_POS_TOL,
  vel_tol: float = _SUCCESS_VEL_TOL,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
) -> torch.Tensor:
  """True where the drone is within ``pos_tol`` and slower than ``vel_tol``.

  Instantaneous, not the success test: this is the condition a hold has to
  sustain. There is no platform and no target attitude, so distance and speed
  are the whole test.
  """
  asset: Entity = env.scene[asset_cfg.name]
  pos_err = torch.norm(
    asset.data.root_link_pos_w - _target_tensor(env), dim=-1
  )
  speed = torch.norm(asset.data.root_link_lin_vel_w, dim=-1)
  return (pos_err < pos_tol) & (speed < vel_tol)


class SuccessHoldBonus:
  """+1 on the step the 5 s hold completes.

  Terminal bonus: the matching ``success`` termination ends the episode on
  the same step, so this pays exactly once.
  """

  def __init__(self, cfg: Any, env: ManagerBasedRlEnv) -> None:
    del cfg  # tolerances and hold length are module constants
    self._hold = _HoldTracker(env)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._hold.reset(env_ids)

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    return self._hold.update(env).float()


# ---------------------------------------------------------------------------
# Terminations
# ---------------------------------------------------------------------------

def drone_ground_collision(
  env: ManagerBasedRlEnv,
  sensor_name: str = "drone_ground_contact",
) -> torch.Tensor:
  """Terminate when the drone contacts the ground with significant force."""
  sensor: ContactSensor = env.scene.sensors[sensor_name]
  data = sensor.data
  if data.force is None:
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
  force_mag = torch.norm(data.force, dim=-1)
  return (force_mag > 1.0).any(dim=-1)


def runaway(
  env: ManagerBasedRlEnv,
  max_xy: float = _MAX_POS_XY,
  max_vel: float = _MAX_VEL,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  pos = asset.data.root_link_pos_w
  vel = asset.data.root_link_lin_vel_w
  far = torch.norm(pos[:, :2], dim=-1) > max_xy
  fast = torch.norm(vel, dim=-1) > max_vel
  return far | fast


def tilted_over(
  env: ManagerBasedRlEnv,
  max_tilt: float = _MAX_TILT_RAD,
  asset_cfg: SceneEntityCfg = _DRONE_CFG,
) -> torch.Tensor:
  """Safety net: terminate once the drone tilts past `max_tilt` from
  upright, so an inverted, unrecoverable drone doesn't spin out of
  control."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.root_link_quat_w                      # (N, 4) (w, x, y, z)
  x, y = q[:, 1], q[:, 2]

  # World-frame z component of the body's local +Z axis:
  # R[2, 2] = 1 - 2*(x*x + y*y), which equals cos(tilt from upright).
  up_z = 1.0 - 2.0 * (x * x + y * y)
  return up_z < math.cos(max_tilt)


class SuccessHold:
  """Terminate once the drone has held the tolerances for `_HOLD_STEPS`.

  Goal reached — a true terminal state (not a time-out), so the value is not
  bootstrapped past it.
  """

  def __init__(self, cfg: Any, env: ManagerBasedRlEnv) -> None:
    del cfg
    self._hold = _HoldTracker(env)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._hold.reset(env_ids)

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    return self._hold.update(env)


# ---------------------------------------------------------------------------
# Env config
# ---------------------------------------------------------------------------

def _make_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  actor_terms = {
    "rel_pos": ObservationTermCfg(
      func=drone_rel_pos,
      params={"asset_cfg": _DRONE_CFG, "enable_tilt_bias": not play},
      noise=GaussianNoiseCfg(std=_OBS_NOISE_POS),
      delay_min_lag=_OBS_LAG_MOCAP,
      delay_max_lag=_OBS_LAG_MOCAP,
    ),
    "lin_vel": ObservationTermCfg(
      func=drone_lin_vel,
      params={"asset_cfg": _DRONE_CFG},
      noise=GaussianNoiseCfg(std=_OBS_NOISE_VEL),
      delay_min_lag=_OBS_LAG_MOCAP,
      delay_max_lag=_OBS_LAG_MOCAP,
    ),
    "ang_vel": ObservationTermCfg(
      func=drone_ang_vel,
      params={"asset_cfg": _DRONE_CFG},
      # White noise plus a bias that holds for the whole episode: a real gyro
      # is precise but never perfectly zeroed, and the bias is what a
      # calibration step is for.
      noise=NoiseModelWithAdditiveBiasCfg(
        noise_cfg=GaussianNoiseCfg(std=_OBS_NOISE_RATE),
        bias_noise_cfg=UniformNoiseCfg(
          n_min=-_OBS_RATE_BIAS, n_max=_OBS_RATE_BIAS
        ),
      ),
    ),
    "gravity": ObservationTermCfg(
      func=projected_gravity_frd,
      params={"asset_cfg": _DRONE_CFG, "enable_tilt_bias": not play},
      noise=GaussianNoiseCfg(std=_OBS_NOISE_ATT),
      delay_min_lag=_OBS_LAG_ATT,
      delay_max_lag=_OBS_LAG_ATT,
    ),
    "target_up": ObservationTermCfg(
      func=target_up_body,
      params={"asset_cfg": _DRONE_CFG, "enable_tilt_bias": not play},
      noise=GaussianNoiseCfg(std=_OBS_NOISE_ATT),
      delay_min_lag=_OBS_LAG_ATT,
      delay_max_lag=_OBS_LAG_ATT,
    ),
  }

  observations = {
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=True),
    "critic": ObservationGroupCfg({**actor_terms}),
  }

  actions: dict[str, ActionTermCfg] = (
    {"arx": ArxActionCfg(entity_name="drone")}
    if _PLANT == "arx"
    else {
      "rotor_thrusts": DrThrustActionCfg(
        entity_name="drone",
        actuator_names=_SITE_NAMES,
        scale=1.0,
      )
    }
  )

  rewards = {
    "distance": RewardTermCfg(
      func=distance_penalty, weight=_REWARD_DISTANCE
    ),
    "speed": RewardTermCfg(func=speed_penalty, weight=_REWARD_SPEED),
    "path_efficiency": RewardTermCfg(
      func=PathEfficiencyBonus, weight=_REWARD_PATH
    ),
    "closing": RewardTermCfg(func=closing_speed, weight=_REWARD_CLOSING),
    "approach": RewardTermCfg(
      func=approach_speed_penalty, weight=_REWARD_APPROACH
    ),
    "rate": RewardTermCfg(func=rate_penalty, weight=_REWARD_RATE),
    "yaw_rate": RewardTermCfg(func=yaw_rate_penalty, weight=_REWARD_YAW_RATE),
    "alive": RewardTermCfg(func=alive_bonus, weight=_REWARD_ALIVE),
    "crash": RewardTermCfg(func=crash_penalty, weight=_PENALTY_CRASH),
    "tilt": RewardTermCfg(func=tilt_penalty, weight=_PENALTY_TILT),
    "runaway": RewardTermCfg(func=runaway_penalty, weight=_PENALTY_RUNAWAY),
    "timeout": RewardTermCfg(func=timeout_penalty, weight=_PENALTY_TIMEOUT),
    "success": RewardTermCfg(func=SuccessHoldBonus, weight=_REWARD_SUCCESS),
  }

  metrics = {
    "path_efficiency": MetricsTermCfg(
      func=PathEfficiencyMetric, reduce="max"
    ),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=time_out, time_out=True),
    "ground_collision": TerminationTermCfg(func=drone_ground_collision),
    "runaway": TerminationTermCfg(func=runaway),
    "tilted_over": TerminationTermCfg(func=tilted_over),
    "success": TerminationTermCfg(func=SuccessHold),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"drone": _get_drone_cfg()},
      sensors=(_DRONE_GROUND_CONTACT_CFG,),
      num_envs=1,
      env_spacing=3.0,
    ),
    observations=observations,
    actions=actions,
    events=_dr_events(),
    rewards=rewards,
    metrics=metrics,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="drone",
      body_name="drone",
      distance=3.0,
      elevation=-15.0,
      azimuth=0.0,
    ),
    sim=SimulationCfg(
      mujoco=MujocoCfg(timestep=0.002),
    ),
    decimation=10,
    episode_length_s=_EPISODE_LENGTH_S,
  )


def drone_hover_sim2real_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = _make_env_cfg(play=play)
  if play:
    cfg.observations["actor"].enable_corruption = False
    # Domain randomization must never leak into an evaluation: no randomized
    # body and no randomized actuation. The nominal motor lag and transport
    # delay stay on -- the policy is trained with them. The spawn stays
    # randomized, because an evaluation should show the policy on fresh
    # bearings. The episode keeps its training length (12 s), so a hold can
    # play out exactly as it must in training.
    cfg.events = {"reset_base": cfg.events["reset_base"]}
    if _PLANT == "arx":
      arx_cfg = cfg.actions["arx"]
      assert isinstance(arx_cfg, ArxActionCfg)
      arx_cfg.dr_scale = 0.0
    else:
      action_cfg = cfg.actions["rotor_thrusts"]
      assert isinstance(action_cfg, DrThrustActionCfg)
      action_cfg.dr_scale = 0.0
  return cfg


def drone_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(64, 64),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(64, 64),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      # PPO plus a penalty on the change in the mean action between two
      # consecutive control steps -- the jitter is addressed in the loss, not
      # in the reward. See `smooth_ppo.py`; tune with ARX_SMOOTH_COEF.
      class_name="mjlab.tasks.hover_sim2real.smooth_ppo:SmoothPPO",
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.002,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=5.0e-4,
      schedule="adaptive",
      gamma=0.995,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="drone_hover_sim2real",
    save_interval=50,
    num_steps_per_env=64,
    max_iterations=500,
    logger="tensorboard",
  )

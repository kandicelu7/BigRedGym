"""Custom implementation for go2_deploy: three-legged Go2 (front-right leg locked
and tucked) with decentralized phase oscillators (Zhang et al., ICRA 2024).

One CustomConfig subclass per deployable task (go2_deploy picks the one whose
task_name matches the run or bundle). Everything is written out here; nothing
is imported from the training env or config. The values match
gym/envs/go2/go2osc_config.py for these tasks (checked by
gym/envs/go2/test_go2osc.py::test_deploy_config_matches_training).

What differs from go2trot (all handled in this file, no other deploy changes):
- Locked leg: in training the front-right leg is held at [0, 1.36, -2.65] rad
  by its own PD controller and the policy's three outputs for it are ignored.
  Here those three outputs are replaced by the constants that put the leg at
  that pose (the policy is wrapped on the first control step), so the action
  space is unchanged (12 targets).
- Observation: 8 oscillator phase values and the oscillator frequency, from
  one oscillator per leg driven by the measured foot forces (Tegotae
  feedback), stepped as often per control step as in training (5 at 500 Hz
  physics, 1 at 100 Hz). The dof_pos_target observation has the locked leg's
  entries zeroed, as in training.
- Commands: forward only (0-2 m/s); below 0.5 m/s means stop and stand; the
  forward command ramps at 2 m/s^2; no sideways command; turning (up to
  1 rad/s, full right stick) only while walking. Remote R1 / L1 raise / lower
  a held forward speed by 0.5 m/s; pushing the left stick takes over and
  clears it, so releasing the stick stops the robot. Each press is printed.
- Walking frequency: 3 Hz; remote Y / B raise / lower it by 0.75 Hz
  (1.5-6 Hz), applied the next time the robot is standing.
- Gains kp 20, kd 0.5 (as trained); action smoothing (exp_moving_avg) off
  (training had none; every simulated robot fell with it on). Both are set on
  the first control step, before any command is sent.
- Body weight in foot-sensor units is calibrated while the robot stands on
  four legs before the policy starts (INTERMEDIATE, or the first 0.2 s of
  CUSTOM_CTRL if switched straight from RECOVERY).
"""

import math

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig

DT = 0.01  # control period [s] (100 Hz, DeployConfig.ctrl_freq)
CALIBRATION_STEPS = 20  # control steps of four-leg standing averaged (0.2 s)
FREQUENCY_STEP = 0.75  # [Hz] per Y / B press
FREQUENCY_RANGE = (1.5, 6.0)  # [Hz] (trained 1.25-6.25)
MAX_ACCEL = 2.0  # [m/s^2] forward-command ramp
SPEED_STEP = 0.5  # [m/s] per R1 / L1 press (held forward speed)
STICK_DEADZONE = 0.1  # [m/s] left-stick speed below this leaves the held speed

# Oscillators and observations use QGym's foot order FL, FR, RL, RR; the
# front-right (index 1) is locked and its oscillator is masked out.
ACTIVE = torch.tensor([1.0, 0.0, 1.0, 1.0])
# lowstate_msg.foot_force is in Unitree order FR, FL, RR, RL.
UNITREE_FOOT_TO_QGYM = [1, 0, 3, 2]
# QGym joint indices of the locked leg (FR hip, thigh, calf).
LOCKED_DOFS = [3, 4, 5]


class _LockedLegPolicy:
    """The policy with the locked leg's outputs replaced by constants."""

    def __init__(self, policy, lock_raw):
        self.policy = policy
        self.lock_raw = lock_raw

    def __call__(self, obs):
        action = self.policy(obs).clone()
        action[..., LOCKED_DOFS] = self.lock_raw
        return action


class TripedalPronk(CustomConfig):
    """exports/tripedal_pronk: even-load rewards, fine-tuned under 95% motor
    limits at 500 Hz physics. Pronk at 0.5-1 m/s, irregular three-leg stepping
    at 1.5-2 m/s (3 Hz); bound at 5.25-6 Hz."""

    task_name = "go2osc_wide_even2.5_deploy_track_clip_ft2"

    # Observation that goes into the network, in order (54 values)
    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "commands",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
        "phase_obs",
        "osc_omega",
    ]

    custom_obs_sizes = {
        "phase_obs": 8,  # cos(phase) x 4 legs, then sin(phase) x 4 legs
        "osc_omega": 1,  # oscillator frequency [Hz]
    }

    # Default joint angles (rad): FL, FR, RL, RR; hip, thigh, calf in each leg
    default_dof_pos = 4 * [0.0, 0.66, -1.36]

    # Observation = value / scale; action offset = output x dof_pos_target
    class DeployScaling:
        base_ang_vel = 0.3
        projected_gravity = 1.0
        commands = [3.0, 1.0, 3.0]
        dof_pos_obs = 4 * [1.0472, 2.53075, 0.94247]
        dof_vel = 4 * [2.0, 2.0, 4.0]
        dof_pos_target = 4 * [0.5236, 1.265375, 0.471235]
        phase_obs = 1.0
        osc_omega = 4.0

    # --- Deployment settings (beyond the interface; applied on the first
    # control step) ---
    kp = 20.0
    kd = 0.5
    # Remote full stick: forward 2 m/s, no sideways, turn 1 rad/s
    command_limits = {"lin_vel_x": 2.0, "lin_vel_y": 0.0, "yaw_vel": 1.0}
    lock_pos = [0.0, 1.36, -2.65]  # front-right hip, thigh, calf [rad]

    # Oscillators (go2osc_config: osc and the deploy settings' osc)
    frequency = 3.0  # [Hz] walking frequency
    stand_frequency = 1.0  # [Hz] while stopped (holds the loaded legs' phases)
    frequency_rate = 4.0  # [Hz/s] frequency ramp
    stop_threshold = 0.5  # [m/s] forward commands below this mean stop
    coupling = 1.0  # Tegotae feedback while moving
    offset = 0.0
    coupling_stop = 4.0  # ... while stopped
    offset_stop = 1.0
    substeps = 5  # oscillator steps per control step (500 Hz physics)

    def get_custom_buffers_dict(self):
        return {
            "osc_setup_done": False,
            "osc_phase": torch.rand(4) * 2 * math.pi,  # [rad] per leg
            "osc_omega": self.stand_frequency,  # current frequency [Hz]
            "osc_walk_frequency": self.frequency,  # in use while walking [Hz]
            "osc_next_frequency": self.frequency,  # set by Y / B
            "osc_fresh": True,  # first custom-control step: frequency jumps
            "osc_command": torch.zeros(3),  # command after threshold and ramp
            "osc_weight": None,  # foot-sensor reading equal to the body weight
            "osc_weight_samples": [],
            "osc_buttons": (0, 0),  # last (Y, B) state, for press detection
            "held_speed": 0.0,  # [m/s] set by R1 / L1
            "speed_buttons": (0, 0),  # last (R1, L1) state
        }

    def get_custom_obs_pieces(self):
        return {
            "commands": self._get_obs_commands,
            "dof_pos_target": self._get_obs_dof_pos_target,
            "phase_obs": self._get_obs_phase_obs,
            "osc_omega": self._get_obs_osc_omega,
        }

    def lock_raw(self):
        """Policy outputs that put the locked leg at lock_pos."""
        default = torch.tensor(self.default_dof_pos)[LOCKED_DOFS]
        scale = torch.tensor(self.DeployScaling.dof_pos_target)[LOCKED_DOFS]
        return (torch.tensor(self.lock_pos) - default) / scale

    def update_custom_buffers(self, main_controller, t):
        mc = main_controller
        if not mc.osc_setup_done:
            self._setup(mc)
        msg = mc.last_lowstate_msg
        if msg is None:
            return
        if mc._state.name != "CUSTOM_CTRL":
            # Standing on four legs before the policy starts: calibrate, and
            # start the next run from rest.
            if mc.osc_weight is None:
                self._calibrate(mc, msg)
            mc.osc_command = torch.zeros(3)
            mc.osc_fresh = True
            mc.held_speed = 0.0  # never start walking on an earlier run's speed
            return
        if mc.osc_weight is None:  # switched straight from RECOVERY: standing
            self._calibrate(mc, msg)

        # Commands (Go2Osc._resample_commands / _ramp_commands): forward only,
        # below the threshold means stop, and no turning while stopped.
        rc = mc.remote_controller
        max_speed = self.command_limits["lin_vel_x"]
        self._speed_buttons(mc, max_speed)
        stick = rc.lin_vel_x
        if abs(stick) > STICK_DEADZONE:
            # The stick takes over and clears the held speed, so releasing it
            # stops the robot.
            vx = stick
            if mc.held_speed:
                mc.held_speed = 0.0
                print("[tripedal] held speed -> 0 m/s (stick)", flush=True)
        else:
            vx = mc.held_speed
        vx = min(max(vx, 0.0), max_speed)
        stop_target = vx < self.stop_threshold
        target = 0.0 if stop_target else vx
        cmd = mc.osc_command.clone()
        dv = MAX_ACCEL * DT
        cmd[0] += max(-dv, min(dv, target - cmd[0].item()))
        cmd[1] = 0.0
        max_yaw = self.command_limits["yaw_vel"]
        cmd[2] = 0.0 if stop_target else max(-max_yaw, min(max_yaw, rc.yaw_vel))
        mc.osc_command = cmd

        # Oscillator parameters (Go2Osc._update_osc_params).
        stop = abs(cmd[0].item()) < self.stop_threshold
        self._frequency_buttons(mc, stop)
        goal = self.stand_frequency if stop else mc.osc_walk_frequency
        if mc.osc_fresh:
            mc.osc_omega = goal
            mc.osc_fresh = False
        else:
            df = self.frequency_rate * DT
            mc.osc_omega += max(-df, min(df, goal - mc.osc_omega))
        coupling = self.coupling_stop if stop else self.coupling
        offset = self.offset_stop if stop else self.offset

        # Oscillator steps (Go2Osc._step_oscillators, without the training
        # noise), `substeps` per control step with the latest foot loads.
        load = self._foot_load(mc, msg)
        h = DT / self.substeps
        phase = mc.osc_phase
        for _ in range(self.substeps):
            feedback = coupling * load * (torch.cos(phase) + offset)
            phase = torch.remainder(
                phase + 2 * math.pi * (mc.osc_omega - feedback) * h, 2 * math.pi
            )
        mc.osc_phase = phase

    # --- Helpers ---

    def _setup(self, mc):
        """Gains, command limits, no smoothing and the locked leg, once,
        before the first command is computed."""
        mc.osc_setup_done = True
        mc.cfg.kp, mc.cfg.kd = self.kp, self.kd
        mc.cfg.command_limits = dict(self.command_limits)
        mc.cfg.exp_moving_avg = False
        rl = mc.rl_controller
        if not isinstance(rl.policy, _LockedLegPolicy):
            rl.policy = _LockedLegPolicy(rl.policy, self.lock_raw())
        print(
            f"[tripedal] {type(self).__name__} ({self.task_name}): kp {self.kp:g}, "
            f"kd {self.kd:g}, no action smoothing, front-right held at "
            f"{self.lock_pos} rad; walking frequency {self.frequency:g} Hz "
            f"(Y/B: +/-{FREQUENCY_STEP:g} Hz, applied when standing); "
            f"R1/L1: held speed +/-{SPEED_STEP:g} m/s; "
            f"oscillator substeps {self.substeps}",
            flush=True,
        )

    @staticmethod
    def _calibrate(mc, msg):
        """Average the four foot forces while the robot stands on four legs."""
        total = float(sum(msg.foot_force))
        if total <= 0:
            return
        mc.osc_weight_samples.append(total)
        if len(mc.osc_weight_samples) >= CALIBRATION_STEPS:
            mc.osc_weight = sum(mc.osc_weight_samples) / len(mc.osc_weight_samples)
            print(
                f"[tripedal] body weight = {mc.osc_weight:.1f} foot-sensor units",
                flush=True,
            )

    @staticmethod
    def _frequency_buttons(mc, standing):
        """Y / B presses change the walking frequency (applied when standing)."""
        rc = mc.remote_controller
        now = (int(rc.Y[0]), int(rc.B[0]))
        step = (now[0] and not mc.osc_buttons[0]) - (now[1] and not mc.osc_buttons[1])
        mc.osc_buttons = now
        if step:
            lo, hi = FREQUENCY_RANGE
            mc.osc_next_frequency = min(
                hi, max(lo, mc.osc_next_frequency + step * FREQUENCY_STEP)
            )
            when = "now" if standing else "at the next stop"
            print(
                f"[tripedal] walking frequency -> {mc.osc_next_frequency:g} Hz "
                f"({when})",
                flush=True,
            )
        if standing:
            mc.osc_walk_frequency = mc.osc_next_frequency

    def _speed_buttons(self, mc, max_speed):
        """R1 / L1 presses raise / lower the held forward speed."""
        rc = mc.remote_controller
        now = (int(rc.R1[0]), int(rc.L1[0]))
        step = (now[0] and not mc.speed_buttons[0]) - (now[1] and not mc.speed_buttons[1])
        mc.speed_buttons = now
        if step:
            mc.held_speed = min(max_speed, max(0.0, mc.held_speed + step * SPEED_STEP))
            note = "  (stand)" if mc.held_speed < self.stop_threshold else ""
            print(f"[tripedal] held speed -> {mc.held_speed:g} m/s{note}", flush=True)

    @staticmethod
    def _foot_load(mc, msg):
        """Foot force / body weight in QGym foot order, clamped to [0, 1] as in
        training (Go2Osc._foot_load); zero until the weight is calibrated."""
        if not mc.osc_weight:
            return torch.zeros(4)
        force = torch.tensor([float(f) for f in msg.foot_force])[UNITREE_FOOT_TO_QGYM]
        return (force / mc.osc_weight).clamp(0.0, 1.0)

    # --- Observation pieces ---

    @staticmethod
    def _get_obs_commands(main_controller, lowstate_msg):
        """Commands after the stop threshold and ramp (not the raw remote)."""
        return main_controller.osc_command.clone()

    @staticmethod
    def _get_obs_dof_pos_target(main_controller, lowstate_msg):
        """Previous action, with the locked leg's entries zeroed as in training."""
        target = main_controller.last_action[0].clone()
        target[LOCKED_DOFS] = 0.0
        return target

    @staticmethod
    def _get_obs_phase_obs(main_controller, lowstate_msg):
        """cos and sin of each leg's phase; the locked leg's entries are 0."""
        phase = main_controller.osc_phase
        return torch.cat((torch.cos(phase), torch.sin(phase))) * ACTIVE.repeat(2)

    @staticmethod
    def _get_obs_osc_omega(main_controller, lowstate_msg):
        """Oscillator frequency [Hz]."""
        return torch.tensor([float(main_controller.osc_omega)])


class TripedalTrot(TripedalPronk):
    """exports/tripedal_trot: baseline rewards, fine-tuned under the same
    limits. Pronk at 0.5-1 m/s, diagonal two-leg gait with a light third leg
    at 1.5-2 m/s (3 Hz)."""

    task_name = "go2osc_wide_deploy_robust_clip_ft2"


class TripedalPronkOneStage(TripedalPronk):
    """tripedal_pronk's settings trained in one stage (500 Hz)."""

    task_name = "go2osc_wide_tripedal_pronk"


class TripedalBaseline(TripedalPronk):
    task_name = "go2osc_baseline"


class TripedalBaselineCurriculum(TripedalPronk):
    task_name = "go2osc_baseline_curriculum"


# 100 Hz physics: one oscillator step per control step


class TripedalBaselineCurriculum100Hz(TripedalPronk):
    task_name = "go2osc_baseline_curriculum_100hz"
    substeps = 1


class TripedalTrackCurriculum100Hz(TripedalPronk):
    """Recommended task for training from scratch."""

    task_name = "go2osc_track_curriculum_100hz"
    substeps = 1


class TripedalEvenCurriculum100Hz(TripedalPronk):
    task_name = "go2osc_even_curriculum_100hz"
    substeps = 1

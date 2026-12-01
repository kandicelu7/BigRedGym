import importlib

from gym.utils.task_registry import task_registry

# * To add a new env:
# * 1. add the base env and env class name and location to the class dict
# * 2. add the config name and location to the config dict
# * 3. add the runner confg name and location to the runner config dict
# * 3. register the task experiment name to the env/config/ppo classes

class_dict = {
    "LeggedRobot": ".base.legged_robot",
    "FixedRobot": ".base.fixed_robot",
    "Cartpole": ".cartpole.cartpole",
    "MiniCheetah": ".mini_cheetah.mini_cheetah",
    "MiniCheetahRef": ".mini_cheetah.mini_cheetah_ref",
    "MiniCheetahOsc": ".mini_cheetah.mini_cheetah_osc",
    "MIT_Humanoid": ".mit_humanoid.mit_humanoid",
    "HumanoidRunning": ".mit_humanoid.humanoid_running",
    "Pendulum": ".pendulum.pendulum",
    "Go2": ".go2.go2",
    "Go2Trot": ".go2.go2trot",
    "Go2Osc": ".go2.go2osc",
}

config_dict = {
    "CartpoleCfg": ".cartpole.cartpole_config",
    "MiniCheetahCfg": ".mini_cheetah.mini_cheetah_config",
    "MiniCheetahRefCfg": ".mini_cheetah.mini_cheetah_ref_config",
    "MiniCheetahRefVSimCfg": ".mini_cheetah.mini_cheetah_ref_vsim_config",
    "MiniCheetahOscCfg": ".mini_cheetah.mini_cheetah_osc_config",
    "MiniCheetahSACCfg": ".mini_cheetah.mini_cheetah_SAC_config",
    "MITHumanoidCfg": ".mit_humanoid.mit_humanoid_config",
    "HumanoidRunningCfg": ".mit_humanoid.humanoid_running_config",
    "PendulumCfg": ".pendulum.pendulum_config",
    "PendulumSACCfg": ".pendulum.pendulum_SAC_config",
    "PendulumPSDCfg": ".pendulum.pendulum_PSD_config",
    "Go2Cfg": ".go2.go2_config",
    "Go2TrotCfg": ".go2.go2trot_config",
    "Go2OscCfg": ".go2.go2osc_config",
    "Go2OscFrontLockedCfg": ".go2.go2osc_config",
    "Go2OscHindLockedCfg": ".go2.go2osc_config",
    "Go2OscFrontLockedOmegaCfg": ".go2.go2osc_config",
    "Go2OscOmegaCfg": ".go2.go2osc_config",
    "Go2OscHindLockedOmegaCfg": ".go2.go2osc_config",
    "Go2OscFrontLockedOmegaStraightCfg": ".go2.go2osc_config",
    "Go2OscFrontLockedOmegaRobustCfg": ".go2.go2osc_config",
    # Deployable tasks (go2osc_config.py names them; go2_deploy needs them here)
    "Go2OscBaselineCfg": ".go2.go2osc_config",
    "Go2OscBaselineCurriculumCfg": ".go2.go2osc_config",
    "Go2OscBaselineCurriculum100HzCfg": ".go2.go2osc_config",
    "Go2OscTrackCfg": ".go2.go2osc_config",
    "Go2OscEvenCfg": ".go2.go2osc_config",
    "Go2OscTripedalPronkCfg": ".go2.go2osc_config",
    "Go2OscTripedalPronkFtCfg": ".go2.go2osc_config",
    "Go2OscTripedalTrotFtCfg": ".go2.go2osc_config",
}

runner_config_dict = {
    "CartpoleRunnerCfg": ".cartpole.cartpole_config",
    "MiniCheetahRunnerCfg": ".mini_cheetah.mini_cheetah_config",
    "MiniCheetahRefRunnerCfg": ".mini_cheetah.mini_cheetah_ref_config",
    "MiniCheetahRefVSimRunnerCfg": ".mini_cheetah.mini_cheetah_ref_vsim_config",
    "MiniCheetahOscRunnerCfg": ".mini_cheetah.mini_cheetah_osc_config",
    "MiniCheetahSACRunnerCfg": ".mini_cheetah.mini_cheetah_SAC_config",
    "MITHumanoidRunnerCfg": ".mit_humanoid.mit_humanoid_config",
    "HumanoidRunningRunnerCfg": ".mit_humanoid.humanoid_running_config",
    "PendulumRunnerCfg": ".pendulum.pendulum_config",
    "PendulumSACRunnerCfg": ".pendulum.pendulum_SAC_config",
    "PendulumPSDRunnerCfg": ".pendulum.pendulum_PSD_config",
    "Go2RunnerCfg": ".go2.go2_config",
    "Go2TrotRunnerCfg": ".go2.go2trot_config",
    "Go2OscRunnerCfg": ".go2.go2osc_config",
    "Go2OscFrontLockedRunnerCfg": ".go2.go2osc_config",
    "Go2OscHindLockedRunnerCfg": ".go2.go2osc_config",
    "Go2OscFrontLockedOmegaRunnerCfg": ".go2.go2osc_config",
    "Go2OscOmegaRunnerCfg": ".go2.go2osc_config",
    "Go2OscHindLockedOmegaRunnerCfg": ".go2.go2osc_config",
    "Go2OscFrontLockedOmegaGait2RunnerCfg": ".go2.go2osc_config",
    "Go2OscFrontLockedOmegaStraightRunnerCfg": ".go2.go2osc_config",
    "Go2OscFrontLockedOmegaRobustRunnerCfg": ".go2.go2osc_config",
    # Legacy 53-value observations: old fixed-frequency runs only
    "Go2OscLegacyRunnerCfg": ".go2.go2osc_config",
    "Go2OscFrontLockedLegacyRunnerCfg": ".go2.go2osc_config",
    "Go2OscHindLockedLegacyRunnerCfg": ".go2.go2osc_config",
    "Go2OscBaselineRunnerCfg": ".go2.go2osc_config",
    "Go2OscBaselineCurriculumRunnerCfg": ".go2.go2osc_config",
    "Go2OscBaselineCurriculum100HzRunnerCfg": ".go2.go2osc_config",
    "Go2OscTrackRunnerCfg": ".go2.go2osc_config",
    "Go2OscEvenRunnerCfg": ".go2.go2osc_config",
    "Go2OscTripedalPronkRunnerCfg": ".go2.go2osc_config",
    "Go2OscTripedalPronkFtRunnerCfg": ".go2.go2osc_config",
    "Go2OscTripedalTrotFtRunnerCfg": ".go2.go2osc_config",
}

task_dict = {
    "cartpole": ["Cartpole", "CartpoleCfg", "CartpoleRunnerCfg"],
    "mini_cheetah": ["MiniCheetah", "MiniCheetahCfg", "MiniCheetahRunnerCfg"],
    "mini_cheetah_ref": [
        "MiniCheetahRef",
        "MiniCheetahRefCfg",
        "MiniCheetahRefRunnerCfg",
    ],
    "mini_cheetah_ref_vsim": [
        "MiniCheetahRef",
        "MiniCheetahRefVSimCfg",
        "MiniCheetahRefVSimRunnerCfg",
    ],
    "mini_cheetah_osc": [
        "MiniCheetahOsc",
        "MiniCheetahOscCfg",
        "MiniCheetahOscRunnerCfg",
    ],
    "sac_mini_cheetah": [
        "MiniCheetahRef",
        "MiniCheetahSACCfg",
        "MiniCheetahSACRunnerCfg",
    ],
    "humanoid": ["MIT_Humanoid", "MITHumanoidCfg", "MITHumanoidRunnerCfg"],
    "humanoid_running": [
        "HumanoidRunning",
        "HumanoidRunningCfg",
        "HumanoidRunningRunnerCfg",
    ],
    "pendulum": ["Pendulum", "PendulumCfg", "PendulumRunnerCfg"],
    "sac_pendulum": ["Pendulum", "PendulumSACCfg", "PendulumSACRunnerCfg"],
    "psd_pendulum": ["Pendulum", "PendulumPSDCfg", "PendulumPSDRunnerCfg"],
    "go2": ["Go2", "Go2Cfg", "Go2RunnerCfg"],
    "go2trot": ["Go2Trot", "Go2TrotCfg", "Go2TrotRunnerCfg"],
    "go2osc": ["Go2Osc", "Go2OscCfg", "Go2OscLegacyRunnerCfg"],
    "go2osc_front_locked": [
        "Go2Osc",
        "Go2OscFrontLockedCfg",
        "Go2OscFrontLockedLegacyRunnerCfg",
    ],
    "go2osc_hind_locked": [
        "Go2Osc",
        "Go2OscHindLockedCfg",
        "Go2OscHindLockedLegacyRunnerCfg",
    ],
    "go2osc_front_locked_omega": [
        "Go2Osc",
        "Go2OscFrontLockedOmegaCfg",
        "Go2OscFrontLockedOmegaRunnerCfg",
    ],
    "go2osc_omega": [
        "Go2Osc",
        "Go2OscOmegaCfg",
        "Go2OscOmegaRunnerCfg",
    ],
    "go2osc_hind_locked_omega": [
        "Go2Osc",
        "Go2OscHindLockedOmegaCfg",
        "Go2OscHindLockedOmegaRunnerCfg",
    ],
    "go2osc_front_locked_omega_gait2": [
        "Go2Osc",
        "Go2OscFrontLockedOmegaCfg",
        "Go2OscFrontLockedOmegaGait2RunnerCfg",
    ],
    "go2osc_front_locked_omega_straight": [
        "Go2Osc",
        "Go2OscFrontLockedOmegaStraightCfg",
        "Go2OscFrontLockedOmegaStraightRunnerCfg",
    ],
    "go2osc_front_locked_omega_robust": [
        "Go2Osc",
        "Go2OscFrontLockedOmegaRobustCfg",
        "Go2OscFrontLockedOmegaRobustRunnerCfg",
    ],
    # Deployable tasks: literal, so a run's saved gym/envs declares them
    "go2osc_baseline": ["Go2Osc", "Go2OscBaselineCfg", "Go2OscBaselineRunnerCfg"],
    "go2osc_baseline_curriculum": ["Go2Osc", "Go2OscBaselineCurriculumCfg", "Go2OscBaselineCurriculumRunnerCfg"],
    "go2osc_baseline_curriculum_100hz": ["Go2Osc", "Go2OscBaselineCurriculum100HzCfg", "Go2OscBaselineCurriculum100HzRunnerCfg"],
    "go2osc_track": ["Go2Osc", "Go2OscTrackCfg", "Go2OscTrackRunnerCfg"],
    "go2osc_even": ["Go2Osc", "Go2OscEvenCfg", "Go2OscEvenRunnerCfg"],
    "go2osc_wide_tripedal_pronk": ["Go2Osc", "Go2OscTripedalPronkCfg", "Go2OscTripedalPronkRunnerCfg"],
    "go2osc_wide_even2.5_deploy_track_clip_ft2": ["Go2Osc", "Go2OscTripedalPronkFtCfg", "Go2OscTripedalPronkFtRunnerCfg"],
    "go2osc_wide_deploy_robust_clip_ft2": ["Go2Osc", "Go2OscTripedalTrotFtCfg", "Go2OscTripedalTrotFtRunnerCfg"],
}


def _load_declared_symbols(symbol_locations):
    loaded = {}
    for symbol, module in symbol_locations.items():
        loaded[symbol] = getattr(importlib.import_module(module, __name__), symbol)
        globals()[symbol] = loaded[symbol]
    return loaded


# Every declaration is required. Import and attribute failures intentionally
# abort registration instead of making a broken task disappear from the CLI.
_loaded = {}
for declarations in (class_dict, config_dict, runner_config_dict):
    _loaded.update(_load_declared_symbols(declarations))

for task_name, (class_name, config_name, runner_config_name) in task_dict.items():
    task_registry.register(
        task_name,
        _loaded[class_name],
        _loaded[config_name](),
        _loaded[runner_config_name](),
    )

# Coarse (speed, frequency) sweep of front-locked policies, one task per cell.
# Generated, so not in the literal dicts above: --original_cfg cannot rebuild
# these tasks from a run's snapshot, but their configs are fixed per name.
from .go2.go2osc_config import STUDY_TASKS, SWEEP_TASKS  # noqa: E402

# Reward study (go2osc_config.STUDY_SETTINGS), generated the same way.
for task_name, (config_class, runner_config_class) in {
    **SWEEP_TASKS,
    **STUDY_TASKS,
}.items():
    if task_name in task_dict:  # declared literally above
        continue
    task_registry.register(
        task_name,
        _loaded["Go2Osc"],
        config_class(),
        runner_config_class(),
    )

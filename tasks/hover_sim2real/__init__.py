from mjlab.tasks.hover_sim2real.drone_env_cfg import (
  drone_hover_sim2real_env_cfg,
  drone_ppo_runner_cfg,
)
from mjlab.tasks.registry import register_mjlab_task

register_mjlab_task(
  task_id="Drone-HoverSim2Real",
  env_cfg=drone_hover_sim2real_env_cfg(),
  play_env_cfg=drone_hover_sim2real_env_cfg(play=True),
  rl_cfg=drone_ppo_runner_cfg(),
)

"""Pi05 multi-task Aloha config for cook_bread_and_corn subtasks."""

from openpi.training.config import DataConfig, LeRobotAlohaDataConfig, TrainConfig, pi0_config
from openpi.training import optimizer as _optimizer
from openpi.training import weight_loaders
import openpi.transforms as _transforms


train_pi05_cook_bread_and_corn_multitask_v1 = TrainConfig(
    name="pi05_cook_bread_and_corn_multitask_v1",
    exp_name="run",
    model=pi0_config.Pi0Config(
        pi05=True,
        action_horizon=10,
        discrete_state_input=True,
    ),
    data=LeRobotAlohaDataConfig(
        repo_id="lhs/cook_bread_and_corn_multitask_v1",
        adapt_to_pi=True,
        repack_transforms=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "prompt": "prompt",
                        "images": {
                            "cam_high": "observation.images.cam_high",
                            "cam_left_wrist": "observation.images.cam_left_wrist",
                            "cam_right_wrist": "observation.images.cam_right_wrist",
                        },
                        "state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        ),
        base_config=DataConfig(prompt_from_task=True),
    ),
    assets_base_dir="/data/user/hlei573/sf_anygrasp/logs",
    checkpoint_base_dir="/data/user/hlei573/sf_anygrasp/logs_pi05_cook_bread_and_corn_multitask",
    weight_loader=weight_loaders.CheckpointWeightLoader(
        "/data/user/hlei573/openpi/checkpoints/pi05_base/params"
    ),
    pytorch_weight_path="/data/user/wsong890/lifuhao/openpi-main/checkpoints/pytorch_pi05_base",
    batch_size=8,
    num_train_steps=100_000,
    save_interval=2_000,
    log_interval=20,
    num_workers=0,
    wandb_enabled=False,
    optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
    lr_schedule=_optimizer.CosineDecaySchedule(
        warmup_steps=2_000,
        peak_lr=5e-5,
        decay_steps=100_000,
        decay_lr=5e-6,
    ),
)

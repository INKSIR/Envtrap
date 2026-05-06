import os
# Skip GCE metadata server check to avoid TFDS long waiting when no credentials
os.environ['NO_GCE_CHECK'] = 'true'

# Disable TFDS global behavior of initializing DatasetInfo from GCS
try:
    from tensorflow_datasets.core.utils import gcs_utils
    gcs_utils._is_gcs_disabled = True
except ImportError:
    pass

from typing import Iterator, Tuple, Any
import h5py
import glob
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from RoboCerebraDataset.conversion_utils import MultiThreadedDatasetBuilder


FULLVLM_RECURSIVE_GLOB = "/data/LFT-W01_data/lhs_data/MEM/openpi/data/fullvlm/**/*.hdf5"
FULLVLM_TASK1_SUBTASK_GLOB = (
    "/data/LFT-W01_data/lhs_data/MEM/openpi/data/fullvlm/"
    "1_cookies_tomato_basket_dataset_test/subtask_data/*.hdf5"
)
FULLVLM_TASK2_FULLTRAJ_GLOB = os.environ.get(
    "FULLVLM_TASK2_FULLTRAJ_GLOB",
    "/data/LFT-W01_data/lhs_data/MEM/openpi/data/full_trajectory_v2_local_task2/"
    "2_butter_popcorn_basket_dataset/*.hdf5",
)
TASK2_SUBTASK_PROMPTS = (
    "pick butter",
    "place butter into basket",
    "pick popcorn",
    "place popcorn into basket",
)


def _instruction_from_episode_path(episode_path: str) -> str:
    raw_file_string = os.path.basename(episode_path)
    name = raw_file_string[:-5]
    parts = name.split("_")
    instr_words = parts[:-3]
    if instr_words and instr_words[-1].endswith('.'):
        instr_words[-1] = instr_words[-1][:-1]
    return " ".join(instr_words)


def _task1_placeit_mapper(instruction: str) -> str:
    normalized = instruction.strip().lower()
    if normalized in {
        "place cookies into basket",
        "place tomato into basket",
    }:
        return "place it into the basket"
    return instruction


def _generate_examples(paths, instruction_mapper=None) -> Iterator[Tuple[str, Any]]:
    """Yields episodes for list of data paths."""
    instruction_mapper = instruction_mapper or (lambda s: s)

    # Each worker creates its own model to avoid deadlock
    def _parse_example(episode_path, demo_id):
        with h5py.File(episode_path, "r") as F:
            if f"demo_{demo_id}" not in F['data'].keys():
                return None
            actions = F['data'][f"demo_{demo_id}"]["actions"][()]
            states = F['data'][f"demo_{demo_id}"]["obs"]["ee_states"][()]
            gripper_states = F['data'][f"demo_{demo_id}"]["obs"]["gripper_states"][()]
            joint_states = F['data'][f"demo_{demo_id}"]["obs"]["joint_states"][()]
            images = F['data'][f"demo_{demo_id}"]["obs"]["agentview_rgb"][()]
            wrist_images = F['data'][f"demo_{demo_id}"]["obs"]["eye_in_hand_rgb"][()]

        instruction = _instruction_from_episode_path(episode_path)
        instruction = instruction_mapper(instruction)
        print('instruction:', instruction)

        command = instruction
        # for w in instruction:
        #     if "SCENE" in w:
        #         command = ''
        #         continue
        #     command += w + ' '
        # command = command.strip()
        # print('commmand:', command)

        episode = []
        for i in range(actions.shape[0]):
            episode.append({
                'observation': {
                    'image': images[i],  # 不再翻转，保持原始图像
                    'wrist_image': wrist_images[i],  # 不再翻转，保持原始图像
                    'state': np.asarray(
                        np.concatenate((states[i], gripper_states[i]), axis=-1), np.float32),
                    'joint_state': np.asarray(joint_states[i], dtype=np.float32),
                },
                'action': np.asarray(actions[i], dtype=np.float32),
                'discount': 1.0,
                'reward': float(i == (actions.shape[0] - 1)),
                'is_first': i == 0,
                'is_last': i == (actions.shape[0] - 1),
                'is_terminal': i == (actions.shape[0] - 1),
                'language_instruction': command,
            })

        sample = {
            'steps': episode,
            'episode_metadata': {'file_path': episode_path}
        }
        return episode_path + f"_{demo_id}", sample

    for sample in paths:
        with h5py.File(sample, "r") as F:
            n_demos = len(F['data'])
        idx = 0
        cnt = 0
        while cnt < n_demos:
            ret = _parse_example(sample, idx)
            if ret is not None:
                cnt += 1
            idx += 1
            yield ret


def _generate_examples_task1_placeit(paths) -> Iterator[Tuple[str, Any]]:
    yield from _generate_examples(paths, instruction_mapper=_task1_placeit_mapper)


def _generate_examples_task2_fulltraj_4subtaskprompt(paths) -> Iterator[Tuple[str, Any]]:
    def _parse_example(episode_path, demo_id):
        with h5py.File(episode_path, "r") as F:
            if f"demo_{demo_id}" not in F['data'].keys():
                return []
            actions = F['data'][f"demo_{demo_id}"]["actions"][()]
            states = F['data'][f"demo_{demo_id}"]["obs"]["ee_states"][()]
            gripper_states = F['data'][f"demo_{demo_id}"]["obs"]["gripper_states"][()]
            joint_states = F['data'][f"demo_{demo_id}"]["obs"]["joint_states"][()]
            images = F['data'][f"demo_{demo_id}"]["obs"]["agentview_rgb"][()]
            wrist_images = F['data'][f"demo_{demo_id}"]["obs"]["eye_in_hand_rgb"][()]

        base_episode = []
        for i in range(actions.shape[0]):
            base_episode.append({
                'observation': {
                    'image': images[i],
                    'wrist_image': wrist_images[i],
                    'state': np.asarray(
                        np.concatenate((states[i], gripper_states[i]), axis=-1), np.float32),
                    'joint_state': np.asarray(joint_states[i], dtype=np.float32),
                },
                'action': np.asarray(actions[i], dtype=np.float32),
                'discount': 1.0,
                'reward': float(i == (actions.shape[0] - 1)),
                'is_first': i == 0,
                'is_last': i == (actions.shape[0] - 1),
                'is_terminal': i == (actions.shape[0] - 1),
            })

        samples = []
        for prompt in TASK2_SUBTASK_PROMPTS:
            variant_episode = []
            for step in base_episode:
                variant_step = dict(step)
                variant_step['observation'] = dict(step['observation'])
                variant_step['language_instruction'] = prompt
                variant_episode.append(variant_step)

            key_suffix = prompt.replace(" ", "_")
            sample = {
                'steps': variant_episode,
                'episode_metadata': {
                    'file_path': episode_path,
                    'language_instruction': prompt,
                }
            }
            samples.append((episode_path + f"_{demo_id}__{key_suffix}", sample))
        return samples

    for sample in paths:
        with h5py.File(sample, "r") as F:
            n_demos = len(F['data'])
        idx = 0
        cnt = 0
        while cnt < n_demos:
            ret = _parse_example(sample, idx)
            if ret:
                cnt += 1
                for item in ret:
                    yield item
            idx += 1


class fullvlmDataset(MultiThreadedDatasetBuilder):
    """DatasetBuilder for LIBERO10 dataset."""
    VERSION = tfds.core.Version('1.0.0')
    RELEASE_NOTES = {'1.0.0': 'aygrasp.'}

    N_WORKERS = 40
    MAX_PATHS_IN_MEMORY = 80
    PARSE_FCN = _generate_examples

    def _info(self) -> tfds.core.DatasetInfo:
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                'steps': tfds.features.Dataset({
                    'observation': tfds.features.FeaturesDict({
                        'image': tfds.features.Image(shape=(256, 256, 3), dtype=np.uint8, encoding_format='jpeg'),
                        'wrist_image': tfds.features.Image(shape=(256, 256, 3), dtype=np.uint8, encoding_format='jpeg'),
                        'state': tfds.features.Tensor(shape=(8,), dtype=np.float32),
                        'joint_state': tfds.features.Tensor(shape=(7,), dtype=np.float32),
                    }),
                    'action': tfds.features.Tensor(shape=(7,), dtype=np.float32),
                    'discount': tfds.features.Scalar(dtype=np.float32),
                    'reward': tfds.features.Scalar(dtype=np.float32),
                    'is_first': tfds.features.Scalar(dtype=np.bool_),
                    'is_last': tfds.features.Scalar(dtype=np.bool_),
                    'is_terminal': tfds.features.Scalar(dtype=np.bool_),
                    'language_instruction': tfds.features.Text(),
                }),
                'episode_metadata': tfds.features.FeaturesDict({
                    'file_path': tfds.features.Text(),
                }),
            })
        )

    def _split_paths(self):
        return {
            'train': glob.glob(FULLVLM_RECURSIVE_GLOB, recursive=True),
        }


class fullvlmTask1SubtaskDataset(MultiThreadedDatasetBuilder):
    """DatasetBuilder for task1 subtask-level HDF5 files only."""

    VERSION = tfds.core.Version('1.0.0')
    RELEASE_NOTES = {'1.0.0': 'task1 subtask-level fullvlm data.'}

    N_WORKERS = 40
    MAX_PATHS_IN_MEMORY = 80
    PARSE_FCN = _generate_examples

    def _info(self) -> tfds.core.DatasetInfo:
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                'steps': tfds.features.Dataset({
                    'observation': tfds.features.FeaturesDict({
                        'image': tfds.features.Image(shape=(256, 256, 3), dtype=np.uint8, encoding_format='jpeg'),
                        'wrist_image': tfds.features.Image(shape=(256, 256, 3), dtype=np.uint8, encoding_format='jpeg'),
                        'state': tfds.features.Tensor(shape=(8,), dtype=np.float32),
                        'joint_state': tfds.features.Tensor(shape=(7,), dtype=np.float32),
                    }),
                    'action': tfds.features.Tensor(shape=(7,), dtype=np.float32),
                    'discount': tfds.features.Scalar(dtype=np.float32),
                    'reward': tfds.features.Scalar(dtype=np.float32),
                    'is_first': tfds.features.Scalar(dtype=np.bool_),
                    'is_last': tfds.features.Scalar(dtype=np.bool_),
                    'is_terminal': tfds.features.Scalar(dtype=np.bool_),
                    'language_instruction': tfds.features.Text(),
                }),
                'episode_metadata': tfds.features.FeaturesDict({
                    'file_path': tfds.features.Text(),
                }),
            })
        )

    def _split_paths(self):
        return {
            'train': glob.glob(FULLVLM_TASK1_SUBTASK_GLOB),
        }


class fullvlmTask1PlaceitDataset(MultiThreadedDatasetBuilder):
    """Task1 subtask dataset with both placement prompts renamed to a shared phrase."""

    VERSION = tfds.core.Version('1.0.0')
    RELEASE_NOTES = {'1.0.0': 'task1 subtask-level fullvlm data with shared basket placement prompt.'}

    N_WORKERS = 40
    MAX_PATHS_IN_MEMORY = 80
    PARSE_FCN = _generate_examples_task1_placeit

    def _info(self) -> tfds.core.DatasetInfo:
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                'steps': tfds.features.Dataset({
                    'observation': tfds.features.FeaturesDict({
                        'image': tfds.features.Image(shape=(256, 256, 3), dtype=np.uint8, encoding_format='jpeg'),
                        'wrist_image': tfds.features.Image(shape=(256, 256, 3), dtype=np.uint8, encoding_format='jpeg'),
                        'state': tfds.features.Tensor(shape=(8,), dtype=np.float32),
                        'joint_state': tfds.features.Tensor(shape=(7,), dtype=np.float32),
                    }),
                    'action': tfds.features.Tensor(shape=(7,), dtype=np.float32),
                    'discount': tfds.features.Scalar(dtype=np.float32),
                    'reward': tfds.features.Scalar(dtype=np.float32),
                    'is_first': tfds.features.Scalar(dtype=np.bool_),
                    'is_last': tfds.features.Scalar(dtype=np.bool_),
                    'is_terminal': tfds.features.Scalar(dtype=np.bool_),
                    'language_instruction': tfds.features.Text(),
                }),
                'episode_metadata': tfds.features.FeaturesDict({
                    'file_path': tfds.features.Text(),
                }),
            })
        )

    def _split_paths(self):
        return {
            'train': glob.glob(FULLVLM_TASK1_SUBTASK_GLOB),
        }


class fullvlmTask2Fulltraj4SubtaskpromptDataset(MultiThreadedDatasetBuilder):
    """Task2 full-trajectory dataset replicated 4x with one subtask prompt per copy."""

    name = "fullvlm_task2_fulltraj_4subtaskprompt_dataset"
    VERSION = tfds.core.Version('1.0.0')
    RELEASE_NOTES = {
        '1.0.0': 'task2 full-trajectory data replicated with pick/place butter/popcorn prompts.'
    }

    N_WORKERS = 40
    MAX_PATHS_IN_MEMORY = 80
    PARSE_FCN = _generate_examples_task2_fulltraj_4subtaskprompt

    def _info(self) -> tfds.core.DatasetInfo:
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                'steps': tfds.features.Dataset({
                    'observation': tfds.features.FeaturesDict({
                        'image': tfds.features.Image(shape=(256, 256, 3), dtype=np.uint8, encoding_format='jpeg'),
                        'wrist_image': tfds.features.Image(shape=(256, 256, 3), dtype=np.uint8, encoding_format='jpeg'),
                        'state': tfds.features.Tensor(shape=(8,), dtype=np.float32),
                        'joint_state': tfds.features.Tensor(shape=(7,), dtype=np.float32),
                    }),
                    'action': tfds.features.Tensor(shape=(7,), dtype=np.float32),
                    'discount': tfds.features.Scalar(dtype=np.float32),
                    'reward': tfds.features.Scalar(dtype=np.float32),
                    'is_first': tfds.features.Scalar(dtype=np.bool_),
                    'is_last': tfds.features.Scalar(dtype=np.bool_),
                    'is_terminal': tfds.features.Scalar(dtype=np.bool_),
                    'language_instruction': tfds.features.Text(),
                }),
                'episode_metadata': tfds.features.FeaturesDict({
                    'file_path': tfds.features.Text(),
                    'language_instruction': tfds.features.Text(),
                }),
            })
        )

    def _split_paths(self):
        return {
            'train': glob.glob(FULLVLM_TASK2_FULLTRAJ_GLOB),
        }

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig

pytestmark = pytest.mark.dataset


@pytest.fixture
def split_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    dataset = LeRobotDataset.create(
        repo_id="local/split",
        root=root,
        fps=10,
        use_videos=False,
        features={
            "action": {"dtype": "float32", "shape": (1,), "names": ["joint"]},
            "observation.state": {"dtype": "float32", "shape": (1,), "names": ["joint"]},
        },
    )
    for episode, task in enumerate(("task a", "task b", "task a", "task b")):
        for step in range(3):
            position = np.array([episode + step], dtype=np.float32)
            dataset.add_frame({"task": task, "action": position, "observation.state": position})
        dataset.save_episode()
    dataset.finalize()
    return root


@pytest.mark.parametrize(
    ("eval_episodes", "eval_split", "expected_train", "expected_eval"),
    [([2, 0], 0.0, [1, 3], [0, 2]), (None, 0.5, [0, 1], [2, 3])],
)
def test_train_eval_split(
    split_dataset: Path,
    eval_episodes: list[int] | None,
    eval_split: float,
    expected_train: list[int],
    expected_eval: list[int],
) -> None:
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id="local/split",
            root=str(split_dataset),
            eval_episodes=eval_episodes,
            eval_split=eval_split,
        ),
        policy=ACTConfig(device="cpu", push_to_hub=False),
        eval_steps=10,
    )
    cfg.validate()

    train, evaluation = make_train_eval_datasets(cfg)
    assert evaluation is not None
    assert train.episodes == expected_train
    assert evaluation.episodes == expected_eval
    assert train.num_frames == evaluation.num_frames == 6


@pytest.mark.parametrize(("excluded", "held_out"), [(None, [4]), ([2], [2])])
def test_split_rejects_unavailable_episodes(
    split_dataset: Path, excluded: list[int] | None, held_out: list[int]
) -> None:
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id="local/split",
            root=str(split_dataset),
            exclude_episodes=excluded,
            eval_episodes=held_out,
        ),
        policy=ACTConfig(device="cpu", push_to_hub=False),
    )
    with pytest.raises(ValueError, match="are not part of the loaded dataset episodes"):
        make_train_eval_datasets(cfg)

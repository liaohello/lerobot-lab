# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

import logging
import math
from collections.abc import Mapping

logger = logging.getLogger(__name__)


def ensure_within_calibrated_range(
    goals: Mapping[str, float],
    limits: Mapping[str, tuple[float, float]],
    margin: float | Mapping[str, float],
) -> dict[str, float]:
    """Clamp targets to the calibrated joint range in command units."""
    missing = goals.keys() - limits.keys()
    if missing:
        raise ValueError(f"Missing calibration limits for commanded joints: {sorted(missing)}")

    clamped: dict[str, float] = {}
    for name, target in goals.items():
        lower, upper = limits[name]
        pad = margin.get(name, 0.0) if isinstance(margin, Mapping) else margin
        if not math.isfinite(pad):
            raise ValueError(f"Calibration margin for {name} must be finite")
        lower += pad
        upper -= pad
        if lower > upper:
            lower = upper = (lower + upper) / 2
        clamped[name] = min(upper, max(lower, target))
        if abs(clamped[name] - target) > 1e-4:
            logger.warning("Clamped %s from %.4f to %.4f at calibrated joint limit", name, target, clamped[name])
    return clamped

#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

# MODIFIED BY akirakudo901 for the hybrid-motion-planner project
# see: https://github.com/akirakudo901/lerobot-act-segment

"""Evaluate a policy on an environment by running rollouts and computing metrics.

Requires: pip install 'lerobot[evaluation]' plus the policy extra (e.g. lerobot[pi])
          and the environment extra (e.g. lerobot[pusht]) if evaluating in simulation.

Usage examples:

You want to evaluate a model from the hub (eg: https://huggingface.co/lerobot/diffusion_pusht)
for 10 episodes.

```
lerobot-eval \
    --policy.path=lerobot/diffusion_pusht \
    --env.type=pusht \
    --eval.batch_size=10 \
    --eval.n_episodes=10 \
    --policy.use_amp=false \
    --policy.device=cuda
```

OR, you want to evaluate a model checkpoint from the LeRobot training script for 10 episodes.
```
lerobot-eval \
    --policy.path=outputs/train/diffusion_pusht/checkpoints/005000/pretrained_model \
    --env.type=pusht \
    --eval.batch_size=10 \
    --eval.n_episodes=10 \
    --policy.use_amp=false \
    --policy.device=cuda
```

Note that in both examples, the repo/folder should contain at least `config.json` and `model.safetensors` files.

You can learn about the CLI options for this script in the `EvalPipelineConfig` in lerobot/configs/eval.py
"""

# MODIFIED BY akirakudo901 for the hybrid-motion-planner project
# see: https://github.com/akirakudo901/lerobot-act-segment

import concurrent.futures as cf
import gc
import json
import logging
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from pathlib import Path
from pprint import pformat
from typing import Any, TypedDict

import einops
import gymnasium as gym
import numpy as np
import torch
from termcolor import colored
from torch import Tensor, nn
from tqdm import trange

from lerobot.configs import parser
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.envs import (
    check_env_attributes_and_types,
    close_envs,
    make_env,
    make_env_pre_post_processors,
    preprocess_observation,
)
from lerobot.policies import PreTrainedPolicy, make_policy, make_pre_post_processors
from lerobot.processor import PolicyProcessorPipeline
from lerobot.types import PolicyAction
from lerobot.utils.constants import ACTION, DONE, OBS_STR, REWARD
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.io_utils import write_video
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import (
    init_logging,
    inside_slurm,
)


# Hybrid-motion-planner extension (akirakudo901)
def _ik_obs_hook_class(env: gym.vector.VectorEnv) -> type | None:
    """Return the env class providing batched IK observation helpers, if any."""
    try:
        return env.call("ik_obs_hook_class")[0]
    except (AttributeError, NotImplementedError, IndexError, TypeError):
        return None


# Hybrid-motion-planner extension (akirakudo901)
def _configure_act_segment_rollout_processors(policy: PreTrainedPolicy, policy_cfg: Any, postprocessor) -> None:
    """Wire eval postprocessor into segment-policy ``select_action``."""
    from hybrid_eval.segment import is_segment_policy_config

    if not is_segment_policy_config(policy_cfg):
        return

    set_processors = getattr(policy, "set_rollout_action_processors", None)
    if callable(set_processors):
        set_processors(postprocessor)


def resolve_eval_video_dirs(
    policy: Any,
    *,
    videos_dir: Path | None = None,
    hybrid_videos_dir: Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Use hybrid-viz videos only for segment policies; otherwise plain MP4s.

    Matches in-training eval: ``is_segment_policy_config`` gates
    ``hybrid_videos_dir`` vs ``videos_dir``. Callers such as
    ``lerobot_eval_hybrid_viz`` / checkpoints may still pass a hybrid dir
    for vanilla ACT; remap it so the live recorder is never attached.
    """
    from hybrid_eval.segment import is_segment_policy_config

    cfg = getattr(policy, "config", policy)
    if hybrid_videos_dir is not None and not is_segment_policy_config(cfg):
        logging.info(
            "Policy is not a segment policy; using plain eval videos instead of hybrid-viz."
        )
        if videos_dir is None:
            videos_dir = hybrid_videos_dir
        hybrid_videos_dir = None
    return videos_dir, hybrid_videos_dir


def _l_spline_torque_enabled(cfg: Any) -> bool:
    return str(getattr(cfg, "l_executor_type", "policy")) == "timed_spline_torque"


def _uses_ompl_layer1_rpc(cfg: Any) -> bool:
    return (
        getattr(cfg, "mp_executor_type", None) == "ompl_waypoints"
        or _l_spline_torque_enabled(cfg)
    )


def _uses_spline_torque_eval(cfg: Any) -> bool:
    return _uses_ompl_layer1_rpc(cfg) and _ompl_tracking_mode(cfg) == "timed_spline_torque"


# Hybrid-motion-planner extension (akirakudo901)
def _configure_ompl_waypoints_rollout(policy: PreTrainedPolicy, env: gym.vector.VectorEnv) -> None:
    """Bind VectorEnv into act_segment for Layer-1 OMPL RPC and enable failure stills.

    Layer-2 tracking is ``policy.config.osc_tracker.tracking_mode``:
    ``waypoint`` (OSC toward geometric samples), ``timed_spline`` (cubic + OSC),
    or ``timed_spline_torque`` (same cubic, then 8-D ``JOINT_TORQUE``). Pair
    ``hybrid_connector=contiguous_mp_runs`` with the spline modes so hops share
    one cubic. Nested ``OmplPathPlannerConfig`` / ``OscTrackerConfig`` on the
    policy config are the source of truth (legacy flat ``ompl_*`` keys are
    lifted at load time). Also binds when ``l_executor_type='timed_spline_torque'``.
    """
    cfg = getattr(policy, "config", None)
    if cfg is None or not _uses_ompl_layer1_rpc(cfg):
        return

    bind = getattr(policy, "bind_eval_env", None)
    if callable(bind):
        bind(env)

    # Inject mocap ghost / goal-marker in each worker so soft plan failures can
    # attach picklable PNG stills (see hybrid_mp_planning.plan_ompl).
    try:
        env.call("enable_ompl_failure_viz")
    except (AttributeError, NotImplementedError, TypeError):
        pass


def _ompl_tracking_mode(cfg: Any) -> str:
    tracker = getattr(cfg, "osc_tracker", None)
    if tracker is not None:
        return str(getattr(tracker, "tracking_mode", "waypoint"))
    return str(getattr(cfg, "ompl_tracking_mode", "waypoint"))


# Hybrid-motion-planner extension (akirakudo901)
def _write_ompl_plan_failure_artifacts(failure: Any, video_path: Path) -> list[Path]:
    """Write OMPL failure JSON (+ PNG stills when present) next to a hybrid eval video."""
    from hybrid_eval.visualize.ompl_failure_render import (
        FAILURE_STILLS_KEY,
        write_ompl_failure_stills_from_mapping,
    )

    failure_path = video_path.with_name(f"{video_path.stem}_ompl_plan_failure.json")
    payload = (
        failure.to_mapping()
        if hasattr(failure, "to_mapping")
        else {
            "status": getattr(failure, "status", "failed"),
            "message": str(failure),
        }
    )
    if not isinstance(payload, dict):
        payload = {"payload": payload}

    # Prefer stills nested under detail (OmplSoftPlanFailure) or top-level.
    stills_src: dict[str, Any] = dict(payload)
    detail = payload.get("detail")
    if isinstance(detail, dict) and FAILURE_STILLS_KEY in detail:
        stills_src = detail

    written = write_ompl_failure_stills_from_mapping(
        stills_src,
        video_path.parent,
        stem_prefix=video_path.stem,
    )

    # Drop raw PNG bytes before JSON dump; record paths instead.
    cleaned = dict(payload)
    detail_clean = cleaned.get("detail")
    if isinstance(detail_clean, dict) and FAILURE_STILLS_KEY in detail_clean:
        detail_clean = dict(detail_clean)
        detail_clean.pop(FAILURE_STILLS_KEY, None)
        if written:
            detail_clean["failure_still_paths"] = {k: str(v) for k, v in written.items()}
        cleaned["detail"] = detail_clean
    elif FAILURE_STILLS_KEY in cleaned:
        cleaned = dict(cleaned)
        cleaned.pop(FAILURE_STILLS_KEY, None)
        if written:
            cleaned["failure_still_paths"] = {k: str(v) for k, v in written.items()}

    def _json_default(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        return str(obj)

    failure_path.write_text(json.dumps(cleaned, indent=2, default=_json_default) + "\n")
    return [failure_path, *written.values()]


def _snapshot_ompl_episode_failures(policy: PreTrainedPolicy, n_envs: int) -> list[Any | None]:
    """Per-env OMPL failure payloads for the episode that just finished (or Nones)."""
    snap = getattr(policy, "snapshot_ompl_episode_failures", None)
    if not callable(snap):
        return [None] * n_envs
    rows = list(snap() or [])
    if len(rows) < n_envs:
        rows.extend([None] * (n_envs - len(rows)))
    return rows[:n_envs]


def _ompl_plan_exhausted_mask(policy: PreTrainedPolicy, n_envs: int) -> np.ndarray:
    """Per-env OMPL ``terminate_hold`` flags; missing hook → all False."""
    mask = np.zeros(n_envs, dtype=bool)
    mask_fn = getattr(policy, "ompl_plan_exhausted_mask", None)
    if not callable(mask_fn):
        return mask
    rows = list(mask_fn() or [])
    for i, flag in enumerate(rows[:n_envs]):
        mask[i] = bool(flag)
    return mask


def _set_collect_tracker_traces(policy: PreTrainedPolicy, rows: Any) -> None:
    """Enable Layer-2 tracker traces for selected VectorEnv rows (or disable)."""
    setter = getattr(policy, "set_collect_tracker_traces", None)
    if callable(setter):
        setter(rows)


def _tracker_trace_row_count(
    *,
    write_tracker_trace_plots: bool,
    max_episodes_rendered: int,
    n_episodes_rendered: int,
    num_envs: int,
    uses_ompl: bool,
) -> int:
    """Number of leading VectorEnv rows whose tracker traces to collect (0 = none)."""
    if not (write_tracker_trace_plots and uses_ompl and max_episodes_rendered > 0):
        return 0
    return max(0, min(max_episodes_rendered - n_episodes_rendered, num_envs))


def _consume_ompl_tracker_traces(policy: PreTrainedPolicy) -> list[list[Any]]:
    consume = getattr(policy, "consume_ompl_tracker_traces", None)
    if not callable(consume):
        return []
    traces = consume()
    if not isinstance(traces, list):
        return []
    return traces


def _write_eval_tracker_trace_figures(traces: list[Any], out_dir: Path) -> list[Path]:
    """Write GT-free live-vs-spline/waypoint figures for one eval episode."""
    if not traces:
        return []
    from hybrid_eval.visualize.timed_spline_plots import render_live_tracker_trace_figures

    return render_live_tracker_trace_figures(traces, out_dir)



# Hybrid-motion-planner extension (akirakudo901)
def _attach_live_ee_poses_for_ompl(
    policy: PreTrainedPolicy,
    env: gym.vector.VectorEnv,
    observation: dict[str, Any],
) -> None:
    """Attach physical EE poses to the batch for closed-loop OSC (before policy normalize).

    Stored as complementary ``live_ee_pose`` ``(B, 6)`` so the policy preprocessor
    preserves it and does not treat it as normalized ``observation.state``.
    """
    cfg = getattr(policy, "config", None)
    if cfg is None or not _uses_ompl_layer1_rpc(cfg):
        return
    hook = _ik_obs_hook_class(env)
    if hook is None:
        return
    mask = [True] * int(env.num_envs)
    poses = hook.ee_poses_from_observation(observation, mask)
    observation["live_ee_pose"] = torch.as_tensor(np.stack(poses, axis=0), dtype=torch.float64)


# Hybrid-motion-planner extension (akirakudo901)
def _attach_live_arm_dynamics_for_ompl(
    policy: PreTrainedPolicy,
    env: gym.vector.VectorEnv,
    observation: dict[str, Any],
) -> None:
    """Attach physical arm q/qd/qdd/M for computed-torque *traces* (before normalize).

    The sim spline controller reads ``M(q)`` on its own inner loop. This RPC is
    only needed when Layer-2 tracker figures will be written for the batch.
    """
    cfg = getattr(policy, "config", None)
    if cfg is None or not _uses_spline_torque_eval(cfg):
        return
    collecting = getattr(policy, "collecting_tracker_traces", None)
    if callable(collecting) and not collecting():
        return
    try:
        snapshots = list(env.call("arm_dynamics_snapshot"))
    except (AttributeError, NotImplementedError, TypeError):
        return
    if not snapshots:
        return
    observation["live_arm_qpos"] = torch.as_tensor(
        np.stack([np.asarray(s["qpos"], dtype=np.float64) for s in snapshots], axis=0)
    )
    observation["live_arm_qvel"] = torch.as_tensor(
        np.stack([np.asarray(s["qvel"], dtype=np.float64) for s in snapshots], axis=0)
    )
    observation["live_arm_qacc"] = torch.as_tensor(
        np.stack([np.asarray(s["qacc"], dtype=np.float64) for s in snapshots], axis=0)
    )
    observation["live_arm_mass"] = torch.as_tensor(
        np.stack([np.asarray(s["mass"], dtype=np.float64) for s in snapshots], axis=0)
    )


# Hybrid-motion-planner extension (akirakudo901)
def _splice_ompl_torque_actions(policy: PreTrainedPolicy, action_numpy: np.ndarray) -> np.ndarray:
    """Pad OSC actions to 8-D and overwrite MP rows with computed-torque commands."""
    cfg = getattr(policy, "config", None)
    consume = getattr(policy, "consume_ompl_torque_actions", None)
    torque_rows = consume() if callable(consume) else []
    torque_mode = cfg is not None and _uses_spline_torque_eval(cfg)
    if not torque_mode:
        return action_numpy
    batch = int(action_numpy.shape[0])
    padded = np.zeros((batch, 8), dtype=action_numpy.dtype)
    src_dim = int(action_numpy.shape[1])
    padded[:, :src_dim] = action_numpy
    for row, tau in enumerate(torque_rows):
        if tau is None:
            continue
        padded[row] = np.asarray(tau, dtype=action_numpy.dtype).reshape(8)
    return padded

# Hybrid-motion-planner extension (akirakudo901)
def _policy_handles_rollout_postprocess(policy: PreTrainedPolicy) -> bool:
    return getattr(policy, "_rollout_postprocessor", None) is not None or getattr(
        policy, "_mp_rescaling_ctx", None
    ) is not None


class EpisodeStepCounter:
    """Per-env counts of policy chunks and predicted frame labels (hybrid-motion-planner extension).

    ``update`` is called once per rollout step for every env still running (before any rendering filter);
    ``summary`` closes an env's episode at its env-step length. Steps after done are never passed in.
    """

    def __init__(self, num_envs: int):
        self._starts: list[list[int]] = [[] for _ in range(num_envs)]
        self._labels: list[dict[str, int]] = [{} for _ in range(num_envs)]
        self._seen = [False] * num_envs

    def update(self, env_ix: int, step: int, is_new_chunk: bool, label: str | None) -> None:
        self._seen[env_ix] = True
        if is_new_chunk:
            self._starts[env_ix].append(int(step))
        if label is not None:
            self._labels[env_ix][str(label)] = self._labels[env_ix].get(str(label), 0) + 1

    def summary(self, env_ix: int, env_steps: int) -> dict[str, Any]:
        """Optional eval_info fields for one episode; empty if no telemetry was seen for this env."""
        if not self._seen[env_ix]:
            return {}
        starts = self._starts[env_ix]
        ends = starts[1:] + [int(env_steps)]
        return {
            "chunk_count": len(starts),
            "chunk_lengths": [e - b for b, e in zip(starts, ends, strict=True)],
            "label_counts": dict(self._labels[env_ix]),
        }


def rollout(
    env: gym.vector.VectorEnv,
    policy: PreTrainedPolicy,
    env_preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    env_postprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction],
    seeds: list[int] | None = None,
    return_observations: bool = False,
    render_callback: Callable[[gym.vector.VectorEnv], None] | None = None,
    # Hybrid-motion-planner extension (akirakudo901): utility for recording "hybrid" execution result for vis
    live_recorder: Any | None = None,
) -> dict:
    """Run a batched policy rollout once through a batch of environments.

    Note that all environments in the batch are run until the last environment is done. This means some
    data will probably need to be discarded (for environments that aren't the first one to be done).
    
    With Hybrid OMPL ``terminate_hold``, an environment holding due to planning failure is considered ``done``
    for rollout purposes (i.e. rollout goes to next batch when all envs are either done or holding from failure.)

    The return dictionary contains:
        (optional) "observation": A dictionary of (batch, sequence + 1, *) tensors mapped to observation
            keys. NOTE that this has an extra sequence element relative to the other keys in the
            dictionary. This is because an extra observation is included for after the environment is
            terminated or truncated.
        "action": A (batch, sequence, action_dim) tensor of actions applied based on the observations (not
            including the last observations).
        "reward": A (batch, sequence) tensor of rewards received for applying the actions.
        "success": A (batch, sequence) tensor of success conditions (the only time this can be True is upon
            environment termination/truncation).
        "done": A (batch, sequence) tensor of **cumulative** done conditions. For any given batch element,
            the first True is followed by True's all the way till the end. This can be used for masking
            extraneous elements from the sequences above.

    Args:
        env: The batch of environments.
        policy: The policy. Must be a PyTorch nn module.
        seeds: The environments are seeded once at the start of the rollout. If provided, this argument
            specifies the seeds for each of the environments.
        return_observations: Whether to include all observations in the returned rollout data. Observations
            are returned optionally because they typically take more memory to cache. Defaults to False.
        render_callback: Optional rendering callback to be used after the environments are reset, and after
            every step.
    Returns:
        The dictionary described above.
    """
    assert isinstance(policy, nn.Module), "Policy must be a PyTorch nn module."

    # Reset the policy and environments.
    policy.reset()
    # Hybrid-motion-planner extension (akirakudo901): OMPL waypoint mode wiring
    _configure_ompl_waypoints_rollout(policy, env)
    observation, info = env.reset(seed=seeds)
    if render_callback is not None:
        render_callback(env)

    all_observations = []
    all_actions = []
    all_rewards = []
    all_successes = []
    all_dones = []

    step = 0
    # Keep track of which environments are done.
    done = np.array([False] * env.num_envs)
    # Hybrid-motion-planner extension (akirakudo901): track which environment is done recording
    env_done_recorded = np.array([False] * env.num_envs)
    step_counter = EpisodeStepCounter(env.num_envs)
    max_steps = env.call("_max_episode_steps")[0]
    progbar = trange(
        max_steps,
        desc=f"Running rollout with at most {max_steps} steps",
        disable=inside_slurm(),  # we dont want progress bar when we use slurm, since it clutters the logs
        leave=False,
    )
    check_env_attributes_and_types(env)
    
    from hybrid_eval.segment.rollout_wrapper import merge_ompl_hold_into_done

    while not np.all(done) and step < max_steps:
        # Numpy array to tensor and changing dictionary keys to LeRobot policy format.
        observation = preprocess_observation(observation)
        if return_observations:
            all_observations.append(deepcopy(observation))

        # Infer "task" from sub-environments (prefer natural language description).
        # env.call() works with both SyncVectorEnv and AsyncVectorEnv.
        try:
            observation["task"] = list(env.call("task_description"))
        except (AttributeError, NotImplementedError):
            try:
                observation["task"] = list(env.call("task"))
            except (AttributeError, NotImplementedError):
                observation["task"] = [""] * env.num_envs
        
        # Hybrid-motion-planner extension (akirakudo901): populate mp-rescaling keys for hybrid rollouts
        # TODO In the future, make task_suite/stem the canonical key
        observation["mp_rescale_key"] = list(env.call("task"))

        # Apply environment-specific preprocessing (e.g., LiberoProcessorStep for LIBERO)
        observation = env_preprocessor(observation)
        env_preprocessed_obs = observation

        # Hybrid-motion-planner extension (akirakudo901): physical EE for closed-loop OSC
        # Attach before policy preprocessor so live_ee_pose stays in physical units.
        _attach_live_ee_poses_for_ompl(policy, env, observation)
        _attach_live_arm_dynamics_for_ompl(policy, env, observation)

        observation = preprocessor(observation)
        
        # Hybrid-motion-planner extension (akirakudo901)
        set_rollout_step = getattr(policy, "set_rollout_step", None)
        if live_recorder is not None and callable(set_rollout_step):
            set_rollout_step(step)
        
        with torch.inference_mode():
            action = policy.select_action(observation)

        if not _policy_handles_rollout_postprocess(policy):
            action = postprocessor(action)

        # Hybrid-motion-planner extension (akirakudo901): IK teleport only for ik_pose_setter
        consume_ik = getattr(policy, "consume_ik_pending", None)
        ik_pending = consume_ik() if callable(consume_ik) else None
        pre_step_poses: list[np.ndarray] | None = None
        ik_obs_hook = _ik_obs_hook_class(env) if ik_pending is not None else None
        if ik_pending is not None and ik_obs_hook is not None:
            pre_step_poses = ik_obs_hook.ee_poses_from_observation(env_preprocessed_obs, ik_pending.mask)

        action_transition = {ACTION: action}
        action_transition = env_postprocessor(action_transition)
        action = action_transition[ACTION]

        # Convert to CPU / numpy.
        action_numpy: np.ndarray = action.to("cpu").numpy()
        assert action_numpy.ndim == 2, "Action dimensions should be (batch, action_dim)"
        # Hybrid-motion-planner extension (akirakudo901): 8-D JOINT_TORQUE on MP rows
        action_numpy = _splice_ompl_torque_actions(policy, action_numpy)

        # Hybrid-motion-planner extension (akirakudo901): record hybrid step info
        if live_recorder is not None:
            records_env = getattr(live_recorder, "records_env", lambda _ix: True)
            pop_completed_chunks = getattr(policy, "pop_completed_chunks", None)
            if callable(pop_completed_chunks):
                for chunk in pop_completed_chunks():
                    if not records_env(chunk.row):
                        continue
                    live_recorder.register_completed_chunk(
                        chunk.row,
                        anchor_step=chunk.anchor_step,
                        orchestrator_output=chunk.orchestrator_output,
                    )
            consume_telemetry = getattr(policy, "consume_hybrid_step_telemetry", None)
            if callable(consume_telemetry):
                snapshot_chunk = getattr(policy, "_snapshot_chunk_output", None)
                for env_ix, telemetry in enumerate(consume_telemetry()):
                    if telemetry is None or env_done_recorded[env_ix]:
                        continue
                    # Counted for every env, before the rendering filter (T047).
                    step_counter.update(
                        env_ix, step, bool(telemetry.is_new_chunk), telemetry.frame_label_str
                    )
                    if not records_env(env_ix):
                        continue
                    chunk_output = None
                    if telemetry.is_new_chunk and callable(snapshot_chunk):
                        chunk_output = snapshot_chunk(env_ix)
                    live_recorder.record_pre_step(
                        env_ix,
                        episode_step=step,
                        observation=env_preprocessed_obs,
                        frame_label=telemetry.frame_label,
                        frame_label_str=telemetry.frame_label_str,
                        output_frame_index=telemetry.output_frame_index,
                        action_source=telemetry.action_source,
                        applied_action=action_numpy[env_ix],
                        is_new_chunk=telemetry.is_new_chunk,
                        chunk_anchor_step=telemetry.chunk_anchor_step,
                        chunk_output=chunk_output,
                        ompl_plan_exhausted=bool(getattr(telemetry, "ompl_plan_exhausted", False)),
                        ompl_failure_status=getattr(telemetry, "ompl_failure_status", None),
                        ompl_failure_message=getattr(telemetry, "ompl_failure_message", None),
                        ompl_failure_attempts=getattr(telemetry, "ompl_failure_attempts", None),
                        ompl_failure_detail=getattr(telemetry, "ompl_failure_detail", None),
                    )

        # Apply the next action.
        observation, reward, terminated, truncated, info = env.step(action_numpy)

        if ik_pending is not None and pre_step_poses is not None and ik_obs_hook is not None:
            env.call("execute_ik_indexed", ik_pending.targets, pre_step_poses, ik_pending.mask)
            observation = ik_obs_hook.patch_observation_after_ik(env, observation, ik_pending.mask)

        if render_callback is not None:
            render_callback(env)

        # VectorEnv stores is_success in `info["final_info"][env_index]["is_success"]`. "final_info" isn't
        # available if none of the envs finished.
        if "final_info" in info:
            final_info = info["final_info"]
            if not isinstance(final_info, dict):
                raise RuntimeError(
                    "Unsupported `final_info` format: expected dict (Gymnasium >= 1.0). "
                    "You're likely using an older version of gymnasium (< 1.0). Please upgrade."
                )
            successes = final_info["is_success"].tolist()
        elif "is_success" in info:
            is_success = info["is_success"]
            successes = (
                is_success.tolist() if hasattr(is_success, "tolist") else [bool(is_success)] * env.num_envs
            )
        else:
            successes = [False] * env.num_envs

        # Keep track of which environments are done so far.
        # Mark the episode as done if we reach the maximum step limit.
        # This ensures that the rollout always terminates cleanly at `max_steps`,
        # and allows logging/saving (e.g., videos) to be triggered consistently.
        done = terminated | truncated | done
        if step + 1 == max_steps:
            done = np.ones_like(done, dtype=bool)
        # Hybrid-motion-planner extension (akirakudo901): cut dummy OMPL holds
        # when no env is still asking for decisions (no gym terminated / autoreset).
        if merge_ompl_hold_into_done is not None:
            done = merge_ompl_hold_into_done(
                done, _ompl_plan_exhausted_mask(policy, env.num_envs)
            )
        # Hybrid-motion-planner extension (akirakudo901): update which environment are done
        env_done_recorded = env_done_recorded | done

        all_actions.append(torch.from_numpy(action_numpy))
        all_rewards.append(torch.from_numpy(reward))
        all_dones.append(torch.from_numpy(done))
        all_successes.append(torch.tensor(successes))

        step += 1
        running_success_rate = (
            einops.reduce(torch.stack(all_successes, dim=1), "b n -> b", "any").numpy().mean()
        )
        progbar.set_postfix({"running_success_rate": f"{running_success_rate.item() * 100:.1f}%"})
        progbar.update()

    # Hybrid-motion-planner extension (akirakudo901): finalize rollout result
    if live_recorder is not None:
        finalize_rollout_chunks = getattr(policy, "finalize_rollout_chunks", None)
        if callable(finalize_rollout_chunks):
            for chunk in finalize_rollout_chunks():
                live_recorder.register_completed_chunk(
                    chunk.row,
                    anchor_step=chunk.anchor_step,
                    orchestrator_output=chunk.orchestrator_output,
                )

    # Track the final observation.
    if return_observations:
        observation = preprocess_observation(observation)
        all_observations.append(deepcopy(observation))

    # Stack the sequence along the first dimension so that we have (batch, sequence, *) tensors.
    ret = {
        ACTION: torch.stack(all_actions, dim=1),
        "reward": torch.stack(all_rewards, dim=1),
        "success": torch.stack(all_successes, dim=1),
        "done": torch.stack(all_dones, dim=1),
        "step_counter": step_counter,
    }
    if return_observations:
        stacked_observations = {}
        for key in all_observations[0]:
            stacked_observations[key] = torch.stack([obs[key] for obs in all_observations], dim=1)
        ret[OBS_STR] = stacked_observations

    if hasattr(policy, "use_original_modules"):
        policy.use_original_modules()

    # Hybrid-motion-planner extension (akirakudo901): failure modes for every env row
    ret["ompl_plan_failures"] = _snapshot_ompl_episode_failures(policy, env.num_envs)

    return ret


def eval_policy(
    env: gym.vector.VectorEnv,
    policy: PreTrainedPolicy,
    env_preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    env_postprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction],
    n_episodes: int,
    max_episodes_rendered: int = 0,
    videos_dir: Path | None = None,
    return_episode_data: bool = False,
    start_seed: int | None = None,
    # Hybrid-motion-planner extension (akirakudo901): directory to store hybrid videos to (overwrites videos_dir when specified)
    hybrid_videos_dir: Path | None = None,
    # Hybrid-motion-planner extension (akirakudo901): False keeps videos but skips tracker trace plots
    write_tracker_trace_plots: bool = True,
) -> dict:
    """
    Args:
        env: The batch of environments.
        policy: The policy.
        n_episodes: The number of episodes to evaluate.
        max_episodes_rendered: Maximum number of episodes to render into videos.
        videos_dir: Where to save rendered videos.
        return_episode_data: Whether to return episode data for online training. Incorporates the data into
            the "episodes" key of the returned dictionary.
        start_seed: The first seed to use for the first individual rollout. For all subsequent rollouts the
            seed is incremented by 1. If not provided, the environments are not manually seeded.
    Returns:
        Dictionary with metrics and data regarding the rollouts.
    """
    # Hybrid-motion-planner extension (akirakudo901)
    videos_dir, hybrid_videos_dir = resolve_eval_video_dirs(
        policy, videos_dir=videos_dir, hybrid_videos_dir=hybrid_videos_dir
    )
    if max_episodes_rendered > 0 and not videos_dir and hybrid_videos_dir is None:
        raise ValueError("If max_episodes_rendered > 0, videos_dir or hybrid_videos_dir must be provided.")
    # Hybrid-motion-planner extension (akirakudo901)
    use_hybrid_videos = hybrid_videos_dir is not None and max_episodes_rendered > 0
    if use_hybrid_videos:
        from hybrid_eval.eval.live_rollout_recording import LiveRolloutRecorder
        from hybrid_eval.visualize.hybrid_rollout_render import render_segment_hybrid_rollout_video

    if not isinstance(policy, PreTrainedPolicy):
        exc = ValueError(
            f"Policy of type 'PreTrainedPolicy' is expected, but type '{type(policy)}' was provided."
        )
        try:
            from peft import PeftModel

            if not isinstance(policy, PeftModel):
                raise exc
        except ImportError:
            raise exc from None

    start = time.time()
    policy.eval()

    # Determine how many batched rollouts we need to get n_episodes. Note that if n_episodes is not evenly
    # divisible by env.num_envs we end up discarding some data in the last batch.
    n_batches = n_episodes // env.num_envs + int((n_episodes % env.num_envs) != 0)

    # Keep track of some metrics.
    sum_rewards = []
    max_rewards = []
    all_successes = []
    all_seeds = []
    all_planning_records: list[dict[str, Any]] = []
    all_step_fields: list[dict[str, Any]] = []
    threads = []  # for video saving threads
    n_episodes_rendered = 0  # for saving the correct number of videos

    # Callback for visualization.
    def render_frame(env: gym.vector.VectorEnv):
        # noqa: B023
        if n_episodes_rendered >= max_episodes_rendered:
            return
        n_to_render_now = min(max_episodes_rendered - n_episodes_rendered, env.num_envs)
        if isinstance(env, gym.vector.SyncVectorEnv):
            ep_frames.append(np.stack([env.envs[i].render() for i in range(n_to_render_now)]))  # noqa: B023
        elif hasattr(env, "call"):
            # Here we must render all frames and discard any we don't need.
            # Covers AsyncVectorEnv and _LazyAsyncVectorEnv (which wraps one).
            ep_frames.append(np.stack(env.call("render")[:n_to_render_now]))

    if max_episodes_rendered > 0:
        video_paths: list[str] = []

    if return_episode_data:
        episode_data: dict | None = None

    # we dont want progress bar when we use slurm, since it clutters the logs
    progbar = trange(n_batches, desc="Stepping through eval batches", disable=inside_slurm())
    for batch_ix in progbar:
        # Cache frames for rendering videos. Each item will be (b, h, w, c), and the list indexes the rollout
        # step.
        # Hybrid-motion-planner extension (akirakudo901)
        if max_episodes_rendered > 0 and not use_hybrid_videos:
            ep_frames: list[np.ndarray] = []

        # Hybrid-motion-planner extension (akirakudo901)
        n_hybrid_to_record = 0
        if use_hybrid_videos:
            n_hybrid_to_record = min(max_episodes_rendered - n_episodes_rendered, env.num_envs)
        live_recorder = (
            LiveRolloutRecorder(
                env.num_envs,
                record_env_indices=range(n_hybrid_to_record),
            )
            if n_hybrid_to_record > 0
            else None
        )

        cfg = getattr(policy, "config", None)
        n_tracker_trace_rows = _tracker_trace_row_count(
            write_tracker_trace_plots=write_tracker_trace_plots,
            max_episodes_rendered=max_episodes_rendered,
            n_episodes_rendered=n_episodes_rendered,
            num_envs=env.num_envs,
            uses_ompl=cfg is not None and _uses_ompl_layer1_rpc(cfg),
        )
        _set_collect_tracker_traces(
            policy,
            range(n_tracker_trace_rows) if n_tracker_trace_rows > 0 else None,
        )

        if start_seed is None:
            seeds = None
        else:
            seeds = range(
                start_seed + (batch_ix * env.num_envs), start_seed + ((batch_ix + 1) * env.num_envs)
            )
        rollout_data = rollout(
            env=env,
            policy=policy,
            env_preprocessor=env_preprocessor,
            env_postprocessor=env_postprocessor,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            seeds=list(seeds) if seeds else None,
            return_observations=return_episode_data,
            render_callback=render_frame if max_episodes_rendered > 0 and not use_hybrid_videos else None,
            live_recorder=live_recorder,
        )

        # Figure out where in each rollout sequence the first done condition was encountered (results after
        # this won't be included).
        n_steps = rollout_data["done"].shape[1]
        # Note: this relies on a property of argmax: that it returns the first occurrence as a tiebreaker.
        done_indices = torch.argmax(rollout_data["done"].to(int), dim=1)

        # Make a mask with shape (batch, n_steps) to mask out rollout data after the first done
        # (batch-element-wise). Note the `done_indices + 1` to make sure to keep the data from the done step.
        mask = (torch.arange(n_steps) <= einops.repeat(done_indices + 1, "b -> b s", s=n_steps)).int()
        # T047: per-episode length (the step cap sets done, so truncated episodes end at the cap).
        all_step_fields.extend(
            {"env_steps": int(d) + 1, **rollout_data["step_counter"].summary(i, int(d) + 1)}
            for i, d in enumerate(done_indices.flatten().tolist())
        )
        # Extend metrics.
        batch_sum_rewards = einops.reduce((rollout_data["reward"] * mask), "b n -> b", "sum")
        sum_rewards.extend(batch_sum_rewards.tolist())
        batch_max_rewards = einops.reduce((rollout_data["reward"] * mask), "b n -> b", "max")
        max_rewards.extend(batch_max_rewards.tolist())
        batch_successes = einops.reduce((rollout_data["success"] * mask), "b n -> b", "any")
        all_successes.extend(batch_successes.tolist())
        if seeds:
            all_seeds.extend(seeds)
        # Hybrid-motion-planner extension (akirakudo901)
        from hybrid_eval.planning.ompl_failure_modes import planning_records_for_batch

        batch_success_list = batch_successes.tolist()
        all_planning_records.extend(
            planning_records_for_batch(
                rollout_data.get("ompl_plan_failures") or [None] * len(batch_success_list),
                batch_success_list,
            )
        )

        # FIXME: episode_data is either None or it doesn't exist
        if return_episode_data:
            this_episode_data = _compile_episode_data(
                rollout_data,
                done_indices,
                start_episode_index=batch_ix * env.num_envs,
                start_data_index=(0 if episode_data is None else (episode_data["index"][-1].item() + 1)),
                fps=env.unwrapped.metadata["render_fps"],
            )
            if episode_data is None:
                episode_data = this_episode_data
            else:
                # Some sanity checks to make sure we are correctly compiling the data.
                assert episode_data["episode_index"][-1] + 1 == this_episode_data["episode_index"][0]
                assert episode_data["index"][-1] + 1 == this_episode_data["index"][0]
                # Concatenate the episode data.
                episode_data = {k: torch.cat([episode_data[k], this_episode_data[k]]) for k in episode_data}

        traces_by_row = (
            _consume_ompl_tracker_traces(policy) if n_tracker_trace_rows > 0 else []
        )

        # Maybe render video for visualization.
        # Hybrid-motion-planner extension (akirakudo901)
        # Stay on this branch for the whole eval when hybrid videos are enabled.
        # After max_episodes_rendered, later batches set live_recorder=None, avoiding wrong fall through
        # to the normal path
        if use_hybrid_videos:
            if live_recorder is not None:
                hybrid_videos_dir.mkdir(parents=True, exist_ok=True)
                fps = int(env.unwrapped.metadata.get("render_fps", 10))
                n_to_render_now = min(max_episodes_rendered - n_episodes_rendered, env.num_envs)
                for env_ix, done_index in enumerate(done_indices.flatten().tolist()[:n_to_render_now]):
                    if n_episodes_rendered >= max_episodes_rendered:
                        break
                    segment_result = live_recorder.finalize_episode(
                        env_ix,
                        max_step=int(done_index) + 1,
                    )
                    video_path = hybrid_videos_dir / f"eval_episode_{n_episodes_rendered}.mp4"
                    render_segment_hybrid_rollout_video(
                        segment_result,
                        video_path,
                        video_fps=fps,
                        camera_scale=1,
                        show_ground_truth=False,
                        show_gt_segment_span=False,
                        show_predicted_span_overlays=False,
                        x_label="episode step",
                    )
                    if getattr(segment_result, "planning_failure", None) is not None:
                        _write_ompl_plan_failure_artifacts(
                            segment_result.planning_failure,
                            video_path,
                        )
                    _write_eval_tracker_trace_figures(
                        traces_by_row[env_ix] if env_ix < len(traces_by_row) else [],
                        hybrid_videos_dir / f"eval_episode_{n_episodes_rendered}",
                    )
                    video_paths.append(str(video_path))
                    live_recorder.reset_episode(env_ix)
                    del segment_result
                    gc.collect()
                    n_episodes_rendered += 1
                live_recorder = None
                gc.collect()
        # Normal video rendering
        elif max_episodes_rendered > 0 and len(ep_frames) > 0:
            batch_stacked_frames = np.stack(ep_frames, axis=1)  # (b, t, *)
            for env_ix, (stacked_frames, done_index) in enumerate(
                zip(
                    batch_stacked_frames, done_indices.flatten().tolist(), strict=False
                )
            ):
                if n_episodes_rendered >= max_episodes_rendered:
                    break

                videos_dir.mkdir(parents=True, exist_ok=True)
                video_path = videos_dir / f"eval_episode_{n_episodes_rendered}.mp4"
                video_paths.append(str(video_path))
                thread = threading.Thread(
                    target=write_video,
                    args=(
                        str(video_path),
                        stacked_frames[: done_index + 1],  # + 1 to capture the last observation
                        env.unwrapped.metadata["render_fps"],
                    ),
                )
                thread.start()
                threads.append(thread)
                _write_eval_tracker_trace_figures(
                    traces_by_row[env_ix] if env_ix < len(traces_by_row) else [],
                    videos_dir / f"eval_episode_{n_episodes_rendered}",
                )
                n_episodes_rendered += 1

        progbar.set_postfix(
            {"running_success_rate": f"{np.mean(all_successes[:n_episodes]).item() * 100:.1f}%"}
        )

    # Wait till all video rendering threads are done.
    for thread in threads:
        thread.join()

    # Compile eval info.
    planning_records = all_planning_records[:n_episodes]
    while len(planning_records) < n_episodes:
        idx = len(planning_records)
        planning_records.append(
            {
                "planning_failure": False,
                "planning_failure_status": None,
                "planning_failure_mode": None,
                "planning_failure_attempts": None,
                "failure_kind": "none" if all_successes[idx] else "non_ompl",
            }
        )
    seeds_for_info = all_seeds[:n_episodes] if all_seeds else [None] * n_episodes
    per_episode = []
    step_fields = list(all_step_fields[:n_episodes])
    step_fields += [{}] * (n_episodes - len(step_fields))
    for i, (sum_reward, max_reward, success, seed, plan_rec) in enumerate(
        zip(
            sum_rewards[:n_episodes],
            max_rewards[:n_episodes],
            all_successes[:n_episodes],
            seeds_for_info,
            planning_records,
            strict=True,
        )
    ):
        rec = {
            "episode_ix": i,
            "sum_reward": sum_reward,
            "max_reward": max_reward,
            "success": bool(success),
            "seed": seed,
            **plan_rec,
            **step_fields[i],
        }
        rec["success"] = bool(success)
        rec["episode_ix"] = i
        per_episode.append(rec)

    from hybrid_eval.planning.ompl_failure_modes import (
        aggregate_ompl_failure_stats,
        ompl_failure_episode_entries,
    )

    ompl_stats = aggregate_ompl_failure_stats(per_episode, n=n_episodes)

    info = {
        "per_episode": per_episode,
        "aggregated": {
            "avg_sum_reward": float(np.nanmean(sum_rewards[:n_episodes])),
            "avg_max_reward": float(np.nanmean(max_rewards[:n_episodes])),
            "pc_success": float(np.nanmean(all_successes[:n_episodes]) * 100),
            "eval_s": time.time() - start,
            "eval_ep_s": (time.time() - start) / n_episodes,
            **ompl_stats,
            "ompl_failure_episodes": ompl_failure_episode_entries(per_episode),
        },
    }

    if return_episode_data:
        info["episodes"] = episode_data

    if max_episodes_rendered > 0:
        info["video_paths"] = video_paths

    return info


def _compile_episode_data(
    rollout_data: dict, done_indices: Tensor, start_episode_index: int, start_data_index: int, fps: float
) -> dict:
    """Convenience function for `eval_policy(return_episode_data=True)`

    Compiles all the rollout data into a Hugging Face dataset.

    Similar logic is implemented when datasets are pushed to hub (see: `push_to_hub`).
    """
    ep_dicts = []
    total_frames = 0
    for ep_ix in range(rollout_data[ACTION].shape[0]):
        # + 2 to include the first done frame and the last observation frame.
        num_frames = done_indices[ep_ix].item() + 2
        total_frames += num_frames

        # Here we do `num_frames - 1` as we don't want to include the last observation frame just yet.
        ep_dict = {
            ACTION: rollout_data[ACTION][ep_ix, : num_frames - 1],
            "episode_index": torch.tensor([start_episode_index + ep_ix] * (num_frames - 1)),
            "frame_index": torch.arange(0, num_frames - 1, 1),
            "timestamp": torch.arange(0, num_frames - 1, 1) / fps,
            DONE: rollout_data["done"][ep_ix, : num_frames - 1],
            "next.success": rollout_data["success"][ep_ix, : num_frames - 1],
            REWARD: rollout_data["reward"][ep_ix, : num_frames - 1].type(torch.float32),
        }

        # For the last observation frame, all other keys will just be copy padded.
        for k in ep_dict:
            ep_dict[k] = torch.cat([ep_dict[k], ep_dict[k][-1:]])

        for key in rollout_data[OBS_STR]:
            ep_dict[key] = rollout_data[OBS_STR][key][ep_ix, :num_frames]

        ep_dicts.append(ep_dict)

    data_dict = {}
    for key in ep_dicts[0]:
        data_dict[key] = torch.cat([x[key] for x in ep_dicts])

    data_dict["index"] = torch.arange(start_data_index, start_data_index + total_frames, 1)

    return data_dict


@parser.wrap()
def eval_main(cfg: EvalPipelineConfig):
    logging.info(pformat(asdict(cfg)))

    # Check device is available
    device = get_safe_torch_device(cfg.policy.device, log=True)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(cfg.seed)

    logging.info(colored("Output dir:", "yellow", attrs=["bold"]) + f" {cfg.output_dir}")

    logging.info(f"Making environment (batch_size={cfg.eval.batch_size}, async={cfg.eval.use_async_envs}).")
    envs = make_env(
        cfg.env,
        n_envs=cfg.eval.batch_size,
        use_async_envs=cfg.eval.use_async_envs,
        trust_remote_code=cfg.trust_remote_code,
    )

    logging.info("Making policy.")

    policy = make_policy(
        cfg=cfg.policy,
        env_cfg=cfg.env,
        rename_map=cfg.rename_map,
    )

    policy.eval()

    # The inference device is automatically set to match the detected hardware, overriding any previous device settings from training to ensure compatibility.
    preprocessor_overrides = {
        "device_processor": {"device": str(policy.config.device)},
        "rename_observations_processor": {"rename_map": cfg.rename_map},
    }

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg.policy,
        pretrained_path=cfg.policy.pretrained_path,
        preprocessor_overrides=preprocessor_overrides,
    )

    # Create environment-specific preprocessor and postprocessor (e.g., for LIBERO environments)
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg=cfg.env, policy_cfg=cfg.policy)
    # Hybrid-motion-planner extension (akirakudo901): set up post processors for segment policies
    _configure_act_segment_rollout_processors(policy, cfg.policy, postprocessor)

    with torch.no_grad(), torch.autocast(device_type=device.type) if cfg.policy.use_amp else nullcontext():
        info = eval_policy_all(
            envs=envs,
            policy=policy,
            env_preprocessor=env_preprocessor,
            env_postprocessor=env_postprocessor,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            n_episodes=cfg.eval.n_episodes,
            max_episodes_rendered=cfg.eval.max_episodes_rendered,
            videos_dir=Path(cfg.output_dir) / "videos",
            write_tracker_trace_plots=cfg.eval.write_tracker_trace_plots,
            start_seed=cfg.seed,
            max_parallel_tasks=cfg.env.max_parallel_tasks,
        )
        print("Overall Aggregated Metrics:")
        print(info["overall"])

        # Print per-suite stats
        for task_group, task_group_info in info.items():
            print(f"\nAggregated Metrics for {task_group}:")
            print(task_group_info)
    # Close all vec envs
    close_envs(envs)

    # Save info
    with open(Path(cfg.output_dir) / "eval_info.json", "w") as f:
        json.dump(info, f, indent=2)

    logging.info("End of eval")


# ---- typed payload returned by one task eval ----
class TaskMetrics(TypedDict):
    sum_rewards: list[float]
    max_rewards: list[float]
    successes: list[bool]
    video_paths: list[str]
    planning_failures: list[bool]
    planning_failure_modes: list[str | None]
    planning_failure_statuses: list[str | None]
    planning_failure_attempts: list[int | None]
    failure_kinds: list[str]
    ompl_failure_episodes: list[dict]
    # T047, optional parallel lists (entries None where unknown; keys absent in old results)
    env_steps: list[int | None]
    chunk_counts: list[int | None]
    chunk_lengths: list[list[int] | None]
    label_counts: list[dict[str, int] | None]


ACC_KEYS = (
    "sum_rewards",
    "max_rewards",
    "successes",
    "video_paths",
    "planning_records",
)


def _planning_records_from_task_metrics(
    *,
    task_group: str,
    task_id: Any,
    metrics: dict,
) -> list[dict[str, Any]]:
    """Rebuild per-episode planning records from TaskMetrics parallel lists."""
    successes = list(metrics.get("successes") or [])
    n = len(successes)
    failures = list(metrics.get("planning_failures") or [False] * n)
    modes = list(metrics.get("planning_failure_modes") or [None] * n)
    statuses = list(metrics.get("planning_failure_statuses") or [None] * n)
    attempts = list(metrics.get("planning_failure_attempts") or [None] * n)
    kinds = list(metrics.get("failure_kinds") or ["none"] * n)
    records: list[dict[str, Any]] = []
    for i in range(n):
        success = bool(successes[i])
        planning_failure = bool(failures[i]) if i < len(failures) else False
        kind = str(kinds[i]) if i < len(kinds) else ("ompl" if planning_failure else ("none" if success else "non_ompl"))
        records.append(
            {
                "task_group": task_group,
                "task_id": task_id,
                "episode_ix": i,
                "success": success,
                "planning_failure": planning_failure,
                "planning_failure_mode": modes[i] if i < len(modes) else None,
                "planning_failure_status": statuses[i] if i < len(statuses) else None,
                "planning_failure_attempts": attempts[i] if i < len(attempts) else None,
                "failure_kind": kind,
            }
        )
    return records


def eval_one(
    env: gym.vector.VectorEnv,
    *,
    policy: PreTrainedPolicy,
    env_preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    env_postprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction],
    n_episodes: int,
    max_episodes_rendered: int,
    videos_dir: Path | None,
    return_episode_data: bool,
    start_seed: int | None,
    # Hybrid-motion-planner extension (akirakudo901): directory for storing hybrid execution videos
    hybrid_videos_dir: Path | None = None,
    write_tracker_trace_plots: bool = True,
) -> TaskMetrics:
    """Evaluates one task_id of one suite using the provided vec env."""

    task_result = eval_policy(
        env=env,
        policy=policy,
        env_preprocessor=env_preprocessor,
        env_postprocessor=env_postprocessor,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        n_episodes=n_episodes,
        max_episodes_rendered=max_episodes_rendered,
        videos_dir=videos_dir,
        return_episode_data=return_episode_data,
        start_seed=start_seed,
        # Hybrid-motion-planner extension (akirakudo901)
        hybrid_videos_dir=hybrid_videos_dir,
        write_tracker_trace_plots=write_tracker_trace_plots,
    )

    per_episode = task_result["per_episode"]
    from hybrid_eval.planning.ompl_failure_modes import (
        aggregate_ompl_failure_stats,
        ompl_failure_episode_entries,
    )

    metrics = TaskMetrics(
        sum_rewards=[ep["sum_reward"] for ep in per_episode],
        max_rewards=[ep["max_reward"] for ep in per_episode],
        successes=[ep["success"] for ep in per_episode],
        video_paths=task_result.get("video_paths", []),
        planning_failures=[bool(ep.get("planning_failure")) for ep in per_episode],
        planning_failure_modes=[ep.get("planning_failure_mode") for ep in per_episode],
        planning_failure_statuses=[ep.get("planning_failure_status") for ep in per_episode],
        planning_failure_attempts=[ep.get("planning_failure_attempts") for ep in per_episode],
        failure_kinds=[str(ep.get("failure_kind") or "none") for ep in per_episode],
        ompl_failure_episodes=ompl_failure_episode_entries(per_episode),
    )
    metrics.update(aggregate_ompl_failure_stats(per_episode, n=len(per_episode)))
    # T047: additive per-episode fields, parallel to `successes`
    for key, src in (
        ("env_steps", "env_steps"),
        ("chunk_counts", "chunk_count"),
        ("chunk_lengths", "chunk_lengths"),
        ("label_counts", "label_counts"),
    ):
        if any(src in ep for ep in per_episode):
            metrics[key] = [ep.get(src) for ep in per_episode]
    return metrics


def run_one(
    task_group: str,
    task_id: int,
    env,
    *,
    policy,
    env_preprocessor,
    env_postprocessor,
    preprocessor,
    postprocessor,
    n_episodes: int,
    max_episodes_rendered: int,
    videos_dir: Path | None,
    return_episode_data: bool,
    start_seed: int | None,
    # Hybrid-motion-planner extension (akirakudo901): directory for storing hybrid execution videos
    hybrid_videos_dir: Path | None = None,
    write_tracker_trace_plots: bool = True,
):
    """
    Run eval_one for a single (task_group, task_id, env).
    Returns (task_group, task_id, task_metrics_dict).
    This function is intentionally module-level to make it easy to test.
    """
    task_videos_dir = None
    if videos_dir is not None:
        task_videos_dir = videos_dir / f"{task_group}_{task_id}"
        task_videos_dir.mkdir(parents=True, exist_ok=True)
    # Hybrid-motion-planner extension (akirakudo901)
    task_hybrid_videos_dir = None
    if hybrid_videos_dir is not None:
        task_hybrid_videos_dir = hybrid_videos_dir / f"{task_group}_{task_id}"
        task_hybrid_videos_dir.mkdir(parents=True, exist_ok=True)

    # Call the existing eval_one (assumed to return TaskMetrics-like dict)
    metrics = eval_one(
        env,
        policy=policy,
        env_preprocessor=env_preprocessor,
        env_postprocessor=env_postprocessor,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        n_episodes=n_episodes,
        max_episodes_rendered=max_episodes_rendered,
        videos_dir=task_videos_dir,
        return_episode_data=return_episode_data,
        start_seed=start_seed,
        # Hybrid-motion-planner extension (akirakudo901)
        hybrid_videos_dir=task_hybrid_videos_dir,
        write_tracker_trace_plots=write_tracker_trace_plots,
    )
    # ensure we always provide video_paths key to simplify accumulation
    if max_episodes_rendered > 0:
        metrics.setdefault("video_paths", [])
    return task_group, task_id, metrics


def eval_policy_all(
    envs: dict[str, dict[int, gym.vector.VectorEnv]],
    policy,
    env_preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    env_postprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction],
    n_episodes: int,
    *,
    max_episodes_rendered: int = 0,
    videos_dir: Path | None = None,
    # Hybrid-motion-planner extension (akirakudo901)
    hybrid_videos_dir: Path | None = None,
    return_episode_data: bool = False,
    start_seed: int | None = None,
    max_parallel_tasks: int = 1,
    # Hybrid-motion-planner extension (akirakudo901)
    write_tracker_trace_plots: bool = True,
) -> dict:
    """
    Evaluate a nested `envs` dict: {task_group: {task_id: vec_env}}.
    This implementation flattens tasks, runs them sequentially or via ThreadPoolExecutor,
    accumulates per-group and overall statistics, and returns the same aggregate metrics
    schema as the single-env evaluator (avg_sum_reward / avg_max_reward / pc_success / timings)
    plus per-task infos.
    """
    start_t = time.time()

    # Flatten envs into list of (task_group, task_id, env)
    tasks = [(tg, tid, vec) for tg, group in envs.items() for tid, vec in group.items()]

    # accumulators: track metrics at both per-group level and across all groups
    group_acc: dict[str, dict[str, list]] = defaultdict(lambda: {k: [] for k in ACC_KEYS})
    overall: dict[str, list] = {k: [] for k in ACC_KEYS}
    per_task_infos: list[dict] = []

    # small inline helper to accumulate one task's metrics into accumulators
    def _accumulate_to(group: str, task_id: Any, metrics: dict):
        # metrics expected to contain 'sum_rewards', 'max_rewards', 'successes', optionally 'video_paths'
        # but eval_one may store per-episode lists; we assume metrics uses scalars averaged per task as before.
        # To be robust, accept scalars or lists.
        def _append(key, value):
            if value is None:
                return
            if isinstance(value, list):
                group_acc[group][key].extend(value)
                overall[key].extend(value)
            else:
                group_acc[group][key].append(value)
                overall[key].append(value)

        _append("sum_rewards", metrics.get("sum_rewards"))
        _append("max_rewards", metrics.get("max_rewards"))
        _append("successes", metrics.get("successes"))
        # video_paths is list-like
        paths = metrics.get("video_paths", [])
        if paths:
            group_acc[group]["video_paths"].extend(paths)
            overall["video_paths"].extend(paths)

        planning_records = _planning_records_from_task_metrics(
            task_group=group, task_id=task_id, metrics=metrics
        )
        if planning_records:
            group_acc[group]["planning_records"].extend(planning_records)
            overall["planning_records"].extend(planning_records)

    # Choose runner (sequential vs threaded)
    task_runner = partial(
        run_one,
        policy=policy,
        env_preprocessor=env_preprocessor,
        env_postprocessor=env_postprocessor,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        n_episodes=n_episodes,
        max_episodes_rendered=max_episodes_rendered,
        videos_dir=videos_dir,
        # Hybrid-motion-planner extension (akirakudo901)
        hybrid_videos_dir=hybrid_videos_dir,
        return_episode_data=return_episode_data,
        start_seed=start_seed,
        write_tracker_trace_plots=write_tracker_trace_plots,
    )

    if max_parallel_tasks <= 1:
        prefetch_thread: threading.Thread | None = None
        for i, (task_group, task_id, env) in enumerate(tasks):
            if prefetch_thread is not None:
                prefetch_thread.join()
                prefetch_thread = None

            try:
                tg, tid, metrics = task_runner(task_group, task_id, env)
                _accumulate_to(tg, tid, metrics)
                per_task_infos.append({"task_group": tg, "task_id": tid, "metrics": metrics})
            finally:
                env.close()
                # Prefetch next task's workers *after* closing current env to prevent
                # GPU memory overlap between consecutive tasks.
                if i + 1 < len(tasks):
                    next_env = tasks[i + 1][2]
                    if hasattr(next_env, "_ensure"):
                        prefetch_thread = threading.Thread(target=next_env._ensure, daemon=True)
                        prefetch_thread.start()
    else:
        with cf.ThreadPoolExecutor(max_workers=max_parallel_tasks) as executor:
            fut2meta = {}
            for task_group, task_id, env in tasks:
                fut = executor.submit(task_runner, task_group, task_id, env)
                fut2meta[fut] = (task_group, task_id, env)
            for fut in cf.as_completed(fut2meta):
                tg, tid, env = fut2meta[fut]
                try:
                    tg, tid, metrics = fut.result()
                    _accumulate_to(tg, tid, metrics)
                    per_task_infos.append({"task_group": tg, "task_id": tid, "metrics": metrics})
                finally:
                    env.close()

    # compute aggregated metrics helper (robust to lists/scalars)
    def _agg_from_list(xs):
        if not xs:
            return float("nan")
        arr = np.array(xs, dtype=float)
        return float(np.nanmean(arr))

    from hybrid_eval.planning.ompl_failure_modes import (
        aggregate_ompl_failure_stats,
        ompl_failure_episode_entries,
    )

    def _with_ompl_stats(base: dict, records: list[dict]) -> dict:
        stats = aggregate_ompl_failure_stats(records, n=len(records) if records else base.get("n_episodes"))
        out = {**base, **stats}
        out["ompl_failure_episodes"] = ompl_failure_episode_entries(records)
        return out

    # compute per-group aggregates
    groups_aggregated = {}
    for group, acc in group_acc.items():
        groups_aggregated[group] = _with_ompl_stats(
            {
                "avg_sum_reward": _agg_from_list(acc["sum_rewards"]),
                "avg_max_reward": _agg_from_list(acc["max_rewards"]),
                "pc_success": _agg_from_list(acc["successes"]) * 100 if acc["successes"] else float("nan"),
                "n_episodes": len(acc["sum_rewards"]),
                "video_paths": list(acc["video_paths"]),
            },
            list(acc.get("planning_records") or []),
        )

    # overall aggregates
    overall_agg = _with_ompl_stats(
        {
            "avg_sum_reward": _agg_from_list(overall["sum_rewards"]),
            "avg_max_reward": _agg_from_list(overall["max_rewards"]),
            "pc_success": _agg_from_list(overall["successes"]) * 100 if overall["successes"] else float("nan"),
            "n_episodes": len(overall["sum_rewards"]),
            "eval_s": time.time() - start_t,
            "eval_ep_s": (time.time() - start_t) / max(1, len(overall["sum_rewards"])),
            "video_paths": list(overall["video_paths"]),
        },
        list(overall.get("planning_records") or []),
    )

    return {
        "per_task": per_task_infos,
        "per_group": groups_aggregated,
        "overall": overall_agg,
    }


def main():
    init_logging()
    register_third_party_plugins()
    eval_main()


if __name__ == "__main__":
    main()

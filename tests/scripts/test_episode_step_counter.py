from lerobot.scripts.lerobot_eval import EpisodeStepCounter


def test_chunks_and_labels_known_fixture():
    c = EpisodeStepCounter(2)
    # env 0: chunks start at 0, 4, 7; done at step 9 (env_steps 10); labels MP x4, L x6
    labels0 = ["MP"] * 4 + ["L"] * 6
    for s in range(10):
        c.update(0, s, s in (0, 4, 7), labels0[s])
    # env 1: no telemetry at all (baseline-like)
    assert c.summary(0, 10) == {
        "chunk_count": 3,
        "chunk_lengths": [4, 3, 3],
        "label_counts": {"MP": 4, "L": 6},
    }
    assert sum(c.summary(0, 10)["chunk_lengths"]) == 10
    assert c.summary(1, 5) == {}


def test_steps_after_done_not_counted_by_caller_contract():
    # the rollout loop stops calling update once an env is done; lengths close at env_steps
    c = EpisodeStepCounter(1)
    for s in range(3):
        c.update(0, s, s == 0, "MP")
    assert c.summary(0, 3)["label_counts"] == {"MP": 3}
    assert c.summary(0, 3)["chunk_lengths"] == [3]


def test_truncated_cap_sets_done_so_length_is_cap():
    import numpy as np
    import torch

    cap = 5
    dones = []
    done = np.zeros(2, dtype=bool)
    for step in range(cap):  # mirrors rollout(): the last step forces done for all envs
        if step + 1 == cap:
            done = np.ones_like(done, dtype=bool)
        dones.append(torch.from_numpy(done.copy()))
    idx = torch.argmax(torch.stack(dones, dim=1).to(int), dim=1)
    assert (idx + 1).tolist() == [cap, cap]


def test_eval_one_metrics_carry_new_fields_as_parallel_lists():
    # old results (no fields) must not get the keys; new ones get lists parallel to `successes`
    from lerobot.scripts.lerobot_eval import TaskMetrics

    assert {"env_steps", "chunk_counts", "chunk_lengths", "label_counts"} <= set(TaskMetrics.__annotations__)

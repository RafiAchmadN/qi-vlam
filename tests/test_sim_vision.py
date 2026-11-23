"""Camera-based closed-loop pick-place (src/sim/vision_policy.py)."""

import json

import numpy as np
import pytest
import torch

from src.sim import vision_policy as vp


def _renderer_ok() -> bool:
    try:
        import mujoco
        m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>")
        r = mujoco.Renderer(m, 8, 8)
        r.render()
        r.close()
        return True
    except Exception:
        return False


needs_gl = pytest.mark.skipif(not _renderer_ok(), reason="no OpenGL context for MuJoCo offscreen rendering")


def test_task_vector_is_two_hot():
    v = vp.task_vector("red", "purple", "pad")
    assert v.shape == (vp.TASK_DIM,) and v.sum() == 2
    assert v[vp.GRASPABLE.index("red")] == 1
    w = vp.task_vector("red", "blue", "cube")
    assert not np.array_equal(v, w) and w[len(vp.GRASPABLE) + vp.GRASPABLE.index("blue")] == 1


def _fake_dataset(root, n_ep=6, n=12):
    rng = np.random.default_rng(0)
    N = n_ep * n
    img = np.lib.format.open_memmap(root / "img.npy", mode="w+", dtype=np.uint8, shape=(N, vp.SIZE, vp.SIZE, 3))
    img[:] = rng.integers(0, 255, img.shape, dtype=np.uint8)
    img.flush()
    del img
    np.savez(root / "arrays.npz", state=rng.normal(size=(N, 6)).astype(np.float32),
             action=rng.normal(size=(N, 6)).astype(np.float32), episode=np.repeat(np.arange(n_ep), n),
             task=np.repeat(vp.task_vector("red", "yellow", "pad")[None], N, 0), env=np.zeros(N, int))
    (root / "meta.json").write_text(json.dumps({"episodes": n_ep}), encoding="utf-8")


def test_sim_bundle_trains_with_real_pipeline(tmp_path):
    from src.real.models import Policy
    from src.real.train_real import train
    _fake_dataset(tmp_path)
    B = vp.SimBundle(str(tmp_path), seed=0)
    assert set(np.unique(B.split)) == {0, 1}
    assert B.act.shape[1:] == (vp.K, 6)
    img, st, tk, y = B.tensors(np.array([5, 1, 3]))
    assert img.shape == (3, 3, vp.SIZE, vp.SIZE) and tk.shape == (3, vp.TASK_DIM) and y.shape == (3, vp.K, 6)
    m = Policy("cnn_mlp", vp.TASK_DIM, vp.K)
    before = vp.val_loss(m, B)
    train(m, B, 3, 1e-3, seed=0)
    assert np.isfinite(vp.val_loss(m, B)) and np.isfinite(before)
    ck = vp.checkpoint(m, "cnn_mlp", B)
    assert ck["names"] == [vp.NAME] and ck["size"] == vp.SIZE


def test_eval_sets_match_privileged_protocol():
    jobs, tags = vp.eval_sets(4, 2, 4)
    assert len(jobs) == 10 and tags.count("hard_dynamics") == 4
    assert jobs[0][1] == 50_000 and jobs[4][1] == 51_000 and jobs[6][1] == 52_000
    assert jobs[6][2] is False and jobs[6][3] is not None    # hard set: no DR, fixed out-of-range dynamics


@needs_gl
def test_collect_and_closed_loop_episode(tmp_path):
    from src.real.models import Policy
    meta = vp.collect(str(tmp_path / "d"), episodes=1, workers=1, max_steps=40, keep_failed=True)
    assert meta["frames"] == 20 and (tmp_path / "d" / "img.npy").exists()
    B = vp.SimBundle(str(tmp_path / "d"), seed=0)
    torch.manual_seed(0)
    ck = vp.checkpoint(Policy("cnn_mlp", vp.TASK_DIM, vp.K).eval(), "cnn_mlp", B)
    r = vp.run_episode(ck, "lab_table", 50_000, True, max_steps=10)
    assert set(r) >= {"success", "t", "collision", "latency_ms"} and r["latency_ms"] > 0

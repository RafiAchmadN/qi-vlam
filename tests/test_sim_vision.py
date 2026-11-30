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


def _fake_dataset(root, n_ep=6, n=12, aux=False):
    rng = np.random.default_rng(0)
    N = n_ep * n
    img = np.lib.format.open_memmap(root / "img.npy", mode="w+", dtype=np.uint8, shape=(N, vp.SIZE, vp.SIZE, 3))
    img[:] = rng.integers(0, 255, img.shape, dtype=np.uint8)
    img.flush()
    del img
    extra = {"aux": rng.normal(size=(N, 4)).astype(np.float32)} if aux else {}
    np.savez(root / "arrays.npz", state=rng.normal(size=(N, 6)).astype(np.float32),
             action=rng.normal(size=(N, 6)).astype(np.float32), episode=np.repeat(np.arange(n_ep), n),
             task=np.repeat(vp.task_vector("red", "yellow", "pad")[None], N, 0), env=np.zeros(N, int), **extra)
    (root / "meta.json").write_text(json.dumps({"episodes": n_ep}), encoding="utf-8")


@pytest.fixture
def keep_torch_rng():
    """run()/model construction reseed the global torch RNG; restore it so test order cannot matter."""
    state = torch.get_rng_state()
    yield
    torch.set_rng_state(state)


def test_film_policy_shapes_and_identity_init():
    g = torch.Generator().manual_seed(0)
    m = vp.FiLMPolicy(vp.TASK_DIM).eval()
    img = torch.rand((2, 3, vp.SIZE, vp.SIZE), generator=g)
    st = torch.randn((2, 6), generator=g)
    t1 = torch.from_numpy(np.stack([vp.task_vector("red", "yellow", "pad")] * 2))
    t2 = torch.from_numpy(np.stack([vp.task_vector("blue", "green", "cube")] * 2))
    with torch.no_grad():
        pred, aux = m.forward_aux(img, st, t1)
        assert pred.shape == (2, vp.K, 6) and aux.shape == (2, 4)
        assert torch.allclose(m(img, st, t1), pred)
        # FiLM layers start as identity modulation: the image features do not depend on the task yet
        assert torch.allclose(m.enc(img, t1), m.enc(img, t2))


def test_photometric_stays_in_range_and_is_seeded():
    img = torch.rand((4, 3, 8, 8), generator=torch.Generator().manual_seed(1))
    a = vp.photometric(img, torch.Generator().manual_seed(2))
    b = vp.photometric(img, torch.Generator().manual_seed(2))
    assert a.shape == img.shape and float(a.min()) >= 0 and float(a.max()) <= 1
    assert torch.equal(a, b) and not torch.equal(a, img)


def test_train_aux_uses_aux_targets(tmp_path, keep_torch_rng):
    _fake_dataset(tmp_path, aux=True)
    B = vp.SimBundle(str(tmp_path), seed=0)
    assert B.aux.shape == (len(B.state), 4) and abs(float(B.aux.mean())) < 1e-4   # standardised
    torch.manual_seed(0)
    m = vp.FiLMPolicy(vp.TASK_DIM)
    loss = vp.train_aux(m, B, steps=2, lr=1e-3, seed=0, batch=8)
    assert np.isfinite(loss) and not m.training


def test_evaluate_closed_loop_aggregates(tmp_path, monkeypatch, keep_torch_rng):
    _fake_dataset(tmp_path)
    B = vp.SimBundle(str(tmp_path), seed=0)
    path = tmp_path / "ck.pt"
    torch.save(vp.checkpoint(vp.FiLMPolicy(vp.TASK_DIM).eval(), "cnn_film", B), path)

    def fake_episode(ck, env_id, seed, randomize, dynamics=None):
        assert ck["kind"] == "cnn_film"
        if seed == 50_001:
            raise RuntimeError("physics blew up")          # one failing episode is counted, not fatal
        return {"success": seed % 2 == 0, "t": 3.0, "collision": False, "latency_ms": 2.0}

    monkeypatch.setattr(vp, "run_episode", fake_episode)
    r = vp.evaluate_closed_loop(str(path), n_train=4, n_heldout=2, n_hard=2, workers=1)
    assert r["train_envs"]["n"] == 4 and r["train_envs"]["success_pct"] == 50.0
    assert r["heldout_env"]["success_pct"] == 50.0 and r["hard_dynamics"]["n"] == 2
    assert r["latency_ms"] == 2.0


def test_run_trains_derives_and_reports(tmp_path, monkeypatch, keep_torch_rng):
    (tmp_path / "d").mkdir()
    _fake_dataset(tmp_path / "d", aux=True)
    fake = {t: {"success_pct": 50.0, "collision_pct": 0.0, "mean_t_success": 3.0, "n": 2}
            for t in ("train_envs", "heldout_env", "hard_dynamics")}
    monkeypatch.setattr(vp, "evaluate_closed_loop", lambda *a, **k: {**fake, "latency_ms": 1.0})
    models = ("state_mlp", "cnn_film", "healing_ctrl", "cnn_ttns", "cnn_ttns_noheal", "cnn_int8")
    out = tmp_path / "res.json"
    r = vp.run(str(tmp_path / "d"), seeds=1, steps=2, heal_steps=1, chi=4, models=models,
               out_json=str(out), out_models=str(tmp_path / "m"))
    assert set(r["summary"]) == set(models)
    assert r["summary"]["cnn_ttns"]["params"] < r["summary"]["cnn_film"]["params"]
    assert r["summary"]["cnn_film"]["train_envs"]["success_mean"] == 50.0
    assert json.loads(out.read_text(encoding="utf-8"))["config"]["seeds"] == 1
    assert (tmp_path / "m" / "seed0_cnn_int8.pt").exists()


def test_cli_train_forwards_arguments(monkeypatch):
    seen = {}

    def fake_run(data, seeds, steps, heal_steps, **kw):
        seen.update(data=data, seeds=seeds, steps=steps, heal=heal_steps, **kw)
        return {"summary": {"cnn_film": {"train_envs": {"success_mean": 1.0}}}}

    monkeypatch.setattr(vp, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["vision_policy", "train", "--seeds", "2", "--steps", "5",
                                     "--models", "cnn_film,cnn_int8", "--out", "x.json"])
    vp.main()
    assert seen["seeds"] == 2 and seen["steps"] == 5 and seen["models"] == ["cnn_film", "cnn_int8"]
    assert seen["out_json"] == "x.json"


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

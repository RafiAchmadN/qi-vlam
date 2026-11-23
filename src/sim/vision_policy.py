"""Camera-based CLOSED-LOOP pick-place in MuJoCo.

Real-robot results in this repo are open-loop (action error on recorded
episodes). This module closes the loop: the SAME vision policies used on real
SO-100/101 and Koch data (`src/real/models.py`: camera + joints + task ->
10-step chunk of absolute joint targets) are trained on rendered camera images
of the scripted physics expert and then DRIVE the simulated arm through the
SAME `Controller` (`src/real/deploy.py`: action chunking + ACT temporal
ensembling + clamping to the training action range) that runs a physical arm.

What the policy sees — nothing privileged:
    image        64x64 RGB from the overhead camera ("top"), rendered every 0.1 s
    state        measured joints (encoder noise from the servo model)
    task         one-hot target object colour (5) + one-hot goal (5 cubes | 2 pads)
No object positions, no goal positions at test time. The feature-based policy of
`train_pickplace.py` gets exact (noisy) object/goal coordinates instead and is the
privileged reference; the evaluation seeds/sets here are identical to it.

Models: the real-data kinds (state_mlp, cnn_mlp, act_tf) unchanged, plus
`cnn_film`: the same conv encoder with FiLM task conditioning in every conv
block, photometric jitter, and an AUXILIARY training loss that predicts the target-object and goal
xy from the image features (training-time supervision only; the deployed policy
still gets image + joints + task). Healing control, TTNS, TTNS-no-heal and INT8
are derived from `cnn_film`. Plain `cnn_mlp` (task appended after the encoder)
is the ablation: with 3-5 coloured objects it cannot tell which one to pick.

Control: policy at 10 Hz (like the real datasets), each target held for 2
physics control periods (20 Hz servo loop), gripper command thresholded at 0.5.

    python -m src.sim.vision_policy collect --episodes 800            # -> data/qivla_vision
    python -m src.sim.vision_policy train --seeds 3                   # -> results/sim_vision.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from src.sim.envs import GRASPABLE, PADS

K = 10                 # action chunk (10 x 0.1 s = 1 s, as for the real datasets)
SUB = 2                # physics control periods (0.05 s) per policy step -> 10 Hz policy
SIZE = 64
CAMERA = "top"
NAME = "qivla_sim_vision"
TASK_DIM = len(GRASPABLE) * 2 + len(PADS)
MODELS = ("state_mlp", "cnn_mlp", "act_tf", "cnn_film", "healing_ctrl", "cnn_ttns", "cnn_ttns_noheal", "cnn_int8")
AUX_W = 1.0            # weight of the auxiliary object/goal localisation loss (cnn_film only)


def task_vector(obj: str, goal: str, goal_kind: str) -> np.ndarray:
    v = np.zeros(TASK_DIM, np.float32)
    v[GRASPABLE.index(obj)] = 1.0
    v[len(GRASPABLE) + (GRASPABLE.index(goal) if goal_kind == "cube" else len(GRASPABLE) + PADS.index(goal))] = 1.0
    return v


# ----------------------------------------------------------------- collection
def _collect_job(args) -> Optional[Dict]:
    try:
        return _collect_episode(*args)
    except Exception as e:  # one bad episode must not kill a long run
        print(f"episode {args[:2]} failed: {e!r}", flush=True)
        return None


def _collect_episode(env_id: str, seed: int, randomize: bool, dart: float, max_steps: int,
                     keep_failed: bool = False) -> Optional[Dict]:
    import mujoco

    from src.robot import arm
    from src.sim.envs import sample_episode
    from src.sim.expert import MAX_WINDUP, PickPlaceExpert
    from src.sim.physics import DT, ArmSim

    ep = sample_episode(env_id, seed, randomize=randomize)
    sim = ArmSim(ep)
    ex = PickPlaceExpert(travel_z=sim.spec["travel_z"], dart_noise=dart, rng=np.random.default_rng(seed + 7))
    r = mujoco.Renderer(sim.model, height=SIZE, width=SIZE)
    img, state, action, aux = [], [], [], []
    for k in range(max_steps):
        obs = sim.observe()
        prev = ex.q_cmd.copy()
        a = ex.act(obs, sim.cube_half)
        if k % SUB == 0:
            # label = the CLEAN expert target (DART perturbs only what is executed)
            lab = a["q_cmd"].copy()
            q = obs["q"]
            lab[:4] = np.clip(prev[:4] + a["qd"] * DT, q[:4] - MAX_WINDUP, q[:4] + MAX_WINDUP)
            r.update_scene(sim.data, camera=CAMERA)
            img.append(r.render().copy())
            state.append(q.astype(np.float32))
            action.append(arm.clamp_q(lab).astype(np.float32))
            aux.append(np.r_[sim.cube_pose(ep.obj)[:2], sim.goal_pos()[:2]].astype(np.float32))
        sim.step(a["q_cmd"])
        if ex.done:
            break
    r.close()
    ok = sim.success()
    if not ok and not keep_failed:
        return None
    return {"env_id": env_id, "seed": seed, "success": bool(ok), "img": np.asarray(img, np.uint8),
            "state": np.asarray(state), "action": np.asarray(action), "aux": np.asarray(aux),
            "task": task_vector(ep.obj, ep.goal, ep.goal_kind), "instruction": ep.instruction}


def collect(out: str = "data/qivla_vision", episodes: int = 800, envs: Sequence[str] = (
            "lab_table", "kitchen_counter", "warehouse_shelf", "classroom_desk"), randomize: bool = True,
            dart: float = 0.1, seed0: int = 0, workers: int = 0, max_steps: int = 500,
            keep_failed: bool = False) -> Dict:
    t0 = time.time()
    jobs = [(envs[k % len(envs)], seed0 + k, randomize, dart if k % 2 else 0.0, max_steps, keep_failed)
            for k in range(episodes)]
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(_collect_job, jobs, chunksize=4))
    else:
        res = [_collect_job(j) for j in jobs]
    kept = [r for r in res if r is not None]
    if not kept:
        raise RuntimeError("no successful expert episodes")
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    n = sum(len(r["state"]) for r in kept)
    img = np.lib.format.open_memmap(root / "img.npy", mode="w+", dtype=np.uint8, shape=(n, SIZE, SIZE, 3))
    i = 0
    for r in kept:
        img[i:i + len(r["img"])] = r["img"]
        i += len(r["img"])
    img.flush()
    del img
    np.savez(root / "arrays.npz",
             state=np.concatenate([r["state"] for r in kept]).astype(np.float32),
             action=np.concatenate([r["action"] for r in kept]).astype(np.float32),
             aux=np.concatenate([r["aux"] for r in kept]).astype(np.float32),
             episode=np.concatenate([np.full(len(r["state"]), e) for e, r in enumerate(kept)]).astype(np.int64),
             task=np.concatenate([np.repeat(r["task"][None], len(r["state"]), 0) for r in kept]).astype(np.float32),
             env=np.concatenate([np.full(len(r["state"]), list(envs).index(r["env_id"])) for r in kept]))
    meta = {"generator": "src/sim/vision_policy.py", "envs": list(envs), "randomized": randomize, "dart": dart,
            "attempted": episodes, "episodes": len(kept), "frames": n, "fps": 20 // SUB, "camera": CAMERA,
            "image": f"{SIZE}x{SIZE} RGB", "expert_success_rate": float(np.mean([r is not None and r["success"]
                                                                                for r in res])),
            "action": "absolute joint targets (clean expert labels), gripper 1=open 0=closed",
            "task_vector": f"one-hot object {GRASPABLE} + one-hot goal cube {GRASPABLE} | pad {PADS}",
            "wall_s": round(time.time() - t0, 1)}
    (root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ----------------------------------------------------------------- task-conditioned model
class FiLMEncoder(torch.nn.Module):
    """src.real.models.ConvEncoder with FiLM (per-channel scale/shift from the task) after every conv."""

    def __init__(self, task_dim: int, ch: int = 64) -> None:
        super().__init__()
        from src.real.models import SpatialSoftmax
        nn = torch.nn
        self.convs = nn.ModuleList([nn.Conv2d(3, 32, 5, 2, 2), nn.Conv2d(32, ch, 3, 2, 1),
                                    nn.Conv2d(ch, ch, 3, 1, 1), nn.Conv2d(ch, 128, 3, 2, 1)])
        self.films = nn.ModuleList([nn.Linear(task_dim, 2 * c.out_channels) for c in self.convs])
        for f in self.films:                       # start as identity modulation
            nn.init.zeros_(f.weight)
            nn.init.zeros_(f.bias)
        self.ss = SpatialSoftmax()

    def forward(self, img: torch.Tensor, task: torch.Tensor) -> torch.Tensor:
        x = img
        for conv, film in zip(self.convs, self.films):
            g, b = film(task).chunk(2, 1)
            x = torch.nn.functional.gelu(conv(x) * (1 + g[:, :, None, None]) + b[:, :, None, None])
        return torch.cat([self.ss(x), x.mean((2, 3))], 1)


class FiLMPolicy(torch.nn.Module):
    """cnn_mlp with a task-conditioned encoder + auxiliary localisation head (training only)."""

    def __init__(self, n_tasks: int, k: int = K, hidden: int = 256) -> None:
        super().__init__()
        from src.real.models import mlp
        self.kind, self.k, self.n_tasks = "cnn_film", k, n_tasks
        self.enc = FiLMEncoder(n_tasks)
        self.head = mlp(384 + 6 + n_tasks, k * 6, hidden)
        self.aux = torch.nn.Linear(384, 4)

    def features(self, img, state, task):
        return torch.cat([self.enc(img, task), state, task], 1)

    def forward(self, img, state, task):
        return self.head(self.features(img, state, task)).view(-1, self.k, 6)

    def forward_aux(self, img, state, task):
        f = self.enc(img, task)
        return self.head(torch.cat([f, state, task], 1)).view(-1, self.k, 6), self.aux(f)


def photometric(img: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Brightness/contrast jitter + small per-channel gain (hue kept: colour names the target)."""
    b = img.shape[0]
    u = lambda lo, hi, *shape: lo + (hi - lo) * torch.rand(shape, generator=g)  # noqa: E731
    mean = img.mean((1, 2, 3), keepdim=True)
    x = (img - mean) * u(0.8, 1.2, b, 1, 1, 1) + mean
    x = x * u(0.75, 1.25, b, 1, 1, 1) * u(0.95, 1.05, b, 3, 1, 1)
    return x.clamp(0, 1)


def train_aux(model: FiLMPolicy, B: "SimBundle", steps: int, lr: float, seed: int, batch: int = 128) -> float:
    """src.real.train_real.train + photometric jitter + auxiliary object/goal xy loss."""
    from src.real.models import augment
    g = torch.Generator().manual_seed(seed)
    tr = np.nonzero(B.split == 0)[0]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    rng = np.random.default_rng(seed)
    loss = torch.tensor(0.0)
    model.train()
    for _ in range(steps):
        idx = np.sort(rng.choice(tr, batch))
        img, st, tk, y = B.tensors(idx)
        img = photometric(augment(img, g), g)
        st = st + 0.01 * torch.randn(st.shape, generator=g)
        pred, aux = model.forward_aux(img, st, tk)
        loss = ((pred - y) ** 2).mean() + AUX_W * ((aux - torch.from_numpy(B.aux[idx])) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
    model.eval()
    return float(loss)


# ----------------------------------------------------------------- training data
class SimBundle:
    """Duck-types src.real.train_real.Bundle (train()/latency_ms() work unchanged).
    split: 0 = train episodes, 1 = validation episodes (loss only — the test is closed loop)."""

    def __init__(self, root: str, seed: int, val: float = 0.1) -> None:
        from src.real.data import chunk_actions, stats
        root = Path(root)
        a = np.load(root / "arrays.npz")
        self.img = np.load(root / "img.npy", mmap_mode="r")
        st, ac, self.episode = a["state"], a["action"], a["episode"]
        self.taskvec = a["task"]
        if "aux" in a.files:   # true target-object xy + goal xy, standardised (training-time supervision only)
            x = a["aux"]
            self.aux = ((x - x.mean(0)) / (x.std(0) + 1e-6)).astype(np.float32)
        else:
            self.aux = np.zeros((len(st), 4), np.float32)
        ns, na = stats(st), stats(ac)
        self.names = [NAME]
        self.norm = {NAME: {"state": ns, "action": na, "task": "pick-place (task vector)", "robot": "qi_vla_sim",
                            "task_index": 0, "fps": 20 // SUB}}
        sm, ss = np.asarray(ns["mean"], np.float32), np.asarray(ns["std"], np.float32)
        am, asd = np.asarray(na["mean"], np.float32), np.asarray(na["std"], np.float32)
        self.state = ((st - sm) / ss).astype(np.float32)
        self.act = ((chunk_actions(ac, self.episode, K) - am) / asd).astype(np.float32)
        eps = np.random.default_rng(seed).permutation(np.unique(self.episode))
        nv = max(1, int(round(len(eps) * val)))
        self.split = np.where(np.isin(self.episode, eps[:nv]), 1, 0)
        self.T = TASK_DIM

    def tensors(self, idx: np.ndarray):
        idx = np.sort(np.asarray(idx))                # sorted reads are kinder to the memory map
        img = torch.from_numpy(np.ascontiguousarray(self.img[idx])).permute(0, 3, 1, 2).float() / 255.0
        return img, torch.from_numpy(self.state[idx]), torch.from_numpy(self.taskvec[idx]), torch.from_numpy(self.act[idx])


@torch.no_grad()
def val_loss(model, B: SimBundle) -> float:
    idx = np.nonzero(B.split == 1)[0]
    tot, n = 0.0, 0
    for s in range(0, len(idx), 512):
        img, st, tk, y = B.tensors(idx[s:s + 512])
        tot += float(((model(img, st, tk) - y) ** 2).sum())
        n += y.numel()
    return tot / max(n, 1)


def checkpoint(model, kind: str, B: SimBundle) -> Dict:
    return {"kind": kind, "k": K, "names": B.names, "norm": B.norm, "size": SIZE, "model": model}


# ----------------------------------------------------------------- closed loop
_CKPT: Optional[Dict] = None


def _init_worker(ckpt_path: str) -> None:
    global _CKPT
    torch.set_num_threads(1)
    _CKPT = torch.load(ckpt_path, weights_only=False)


def _eval_job(args) -> Dict:
    try:
        return run_episode(_CKPT, *args)
    except Exception as e:
        print(f"eval {args[:2]} failed: {e!r}", flush=True)
        return {"success": False, "t": 0.0, "collision": False, "latency_ms": 0.0, "error": repr(e)}


def run_episode(ckpt: Dict, env_id: str, seed: int, randomize: bool, dynamics: Optional[Dict] = None,
                max_steps: int = 500) -> Dict:
    """One closed-loop episode: render -> Controller -> servo targets, until the object rests on the goal."""
    import mujoco

    from src.real.deploy import Controller
    from src.robot import arm
    from src.sim.envs import sample_episode
    from src.sim.physics import ArmSim

    ep = sample_episode(env_id, seed, randomize=randomize)
    sim = ArmSim(ep, dynamics=dynamics)
    r = mujoco.Renderer(sim.model, height=SIZE, width=SIZE)
    ctl = Controller(ckpt, NAME, max_delta=1e9)       # sim servo model limits the motion itself
    ctl.task = torch.from_numpy(task_vector(ep.obj, ep.goal, ep.goal_kind))[None]
    q_cmd = arm.Q_HOME.copy()
    lat, stable = [], 0
    try:
        for k in range(max_steps):
            if k % SUB == 0:
                obs = sim.observe()
                r.update_scene(sim.data, camera=CAMERA)
                out = ctl.act(r.render(), obs["q"])
                lat.append(out["latency_ms"])
                q_cmd = np.asarray(out["action"], np.float64).copy()
                q_cmd[5] = 1.0 if q_cmd[5] > 0.5 else 0.0
                q_cmd = arm.clamp_q(q_cmd)
            sim.step(q_cmd)
            stable = stable + 1 if sim.success() else 0
            if stable >= 10:  # object resting on the goal and released for 0.5 s
                break
    finally:
        r.close()
    return {"success": stable >= 10, "t": round(sim.t, 2), "collision": sim.collision_steps > 0,
            "latency_ms": float(np.mean(lat)) if lat else 0.0}


def eval_sets(n_train: int = 60, n_heldout: int = 30, n_hard: int = 40, seed0: int = 50_000):
    """Identical episodes to src.sim.train_pickplace.evaluate (directly comparable)."""
    from src.sim.envs import hard_dynamics, load_env
    from src.sim.train_pickplace import HELDOUT_ENV, TRAIN_ENVS
    jobs, tags = [], []
    for k in range(n_train):
        jobs.append((TRAIN_ENVS[k % 4], seed0 + k, True, None)); tags.append("train_envs")
    for k in range(n_heldout):
        jobs.append((HELDOUT_ENV, seed0 + 1000 + k, True, None)); tags.append("heldout_env")
    for k in range(n_hard):
        e = TRAIN_ENVS[k % 4]
        jobs.append((e, seed0 + 2000 + k, False, hard_dynamics(load_env(e)))); tags.append("hard_dynamics")
    return jobs, tags


def evaluate_closed_loop(ckpt_path: str, n_train: int = 60, n_heldout: int = 30, n_hard: int = 40,
                         workers: int = 0) -> Dict:
    jobs, tags = eval_sets(n_train, n_heldout, n_hard)
    workers = workers or max(1, min(6, (os.cpu_count() or 2) - 1))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(ckpt_path,)) as pool:
            res = list(pool.map(_eval_job, jobs, chunksize=2))
    else:
        _init_worker(ckpt_path)
        res = [_eval_job(j) for j in jobs]
    out = {}
    for tag in ("train_envs", "heldout_env", "hard_dynamics"):
        rs = [r for r, t in zip(res, tags) if t == tag]
        if rs:
            out[tag] = {"success_pct": 100 * float(np.mean([r["success"] for r in rs])),
                        "collision_pct": 100 * float(np.mean([r["collision"] for r in rs])),
                        "mean_t_success": float(np.mean([r["t"] for r in rs if r["success"]] or [0.0])), "n": len(rs)}
    out["latency_ms"] = float(np.mean([r["latency_ms"] for r in res if r["latency_ms"] > 0] or [0.0]))
    return out


# ----------------------------------------------------------------- experiment
def run(data: str = "data/qivla_vision", seeds: int = 3, steps: int = 6000, heal_steps: int = 1200, chi: int = 16,
        models: Sequence[str] = MODELS, n_train: int = 60, n_heldout: int = 30, n_hard: int = 40,
        workers: int = 0, out_json: str = "results/sim_vision.json", out_models: str = "models/sim_vision") -> Dict:
    import copy

    from src.real.models import Policy, compress_head, count, int8_head
    from src.real.train_real import latency_ms, train

    t_all = time.time()
    Path(out_models).mkdir(parents=True, exist_ok=True)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    runs: Dict[str, List[Dict]] = {}
    nthreads = max(1, (os.cpu_count() or 2) - 1)
    for s in range(seeds):
        B = SimBundle(data, seed=s)
        trained: Dict[str, torch.nn.Module] = {}

        def record(kind: str, m, t_train: float) -> None:
            path = Path(out_models) / f"seed{s}_{kind}.pt"
            torch.save(checkpoint(m, kind, B), path)
            r = {"seed": s, "train_s": round(t_train, 1), **count(m), "val_loss": val_loss(m, B),
                 "latency_ms_bench": latency_ms(m, B)}
            torch.set_num_threads(nthreads)
            r.update(evaluate_closed_loop(str(path), n_train, n_heldout, n_hard, workers))
            runs.setdefault(kind, []).append(r)
            print(f"[seed {s}] {kind:15s} params={r['params']:>8,} val={r['val_loss']:.4f} "
                  + " ".join(f"{t}={r[t]['success_pct']:.0f}%" for t in ("train_envs", "heldout_env", "hard_dynamics")
                             if t in r) + f" lat={r['latency_ms']:.2f}ms", flush=True)
            Path(out_json).write_text(json.dumps({"partial": True, "runs": runs}, indent=1), encoding="utf-8")

        torch.set_num_threads(nthreads)
        for kind, lr in (("state_mlp", 1e-3), ("cnn_mlp", 1e-3), ("act_tf", 5e-4)):
            if kind not in models:
                continue
            torch.manual_seed(s)
            m = Policy(kind, TASK_DIM, K)
            t0 = time.time()
            train(m, B, steps, lr, seed=s, aug=kind != "state_mlp")
            trained[kind] = m
            if kind in models:
                record(kind, m, time.time() - t0)
        if "cnn_film" in models or any(m in models for m in ("healing_ctrl", "cnn_ttns", "cnn_mps", "cnn_ttns_noheal",
                                                               "cnn_int8")):
            torch.manual_seed(s)
            m = FiLMPolicy(TASK_DIM, K)
            t0 = time.time()
            train_aux(m, B, steps, 1e-3, seed=s)
            trained["cnn_film"] = m
            if "cnn_film" in models:
                record("cnn_film", m, time.time() - t0)
        base = trained.get("cnn_film") or trained.get("cnn_mlp")
        for kind in models:
            if kind in trained:
                continue
            t0 = time.time()
            if kind == "healing_ctrl":
                m = copy.deepcopy(base)
                train(m, B, heal_steps, 3e-4, seed=s + 100, params=list(m.head.parameters()))
            elif kind in ("cnn_ttns", "cnn_mps", "cnn_ttns_noheal"):
                m = compress_head(base, "mps" if kind == "cnn_mps" else "ttns", chi)
                if kind != "cnn_ttns_noheal":
                    train(m, B, heal_steps, 3e-4, seed=s + 100, params=list(m.head.parameters()))
            elif kind == "cnn_int8":
                m = int8_head(base)
            else:
                continue
            trained[kind] = m
            record(kind, m, time.time() - t0)
        del B
    summary = {}
    for kind, rs in runs.items():
        e = {k: rs[0][k] for k in ("params", "storage_kb")}
        for k in ("val_loss", "latency_ms", "train_s"):
            v = [r[k] for r in rs]
            e[k] = {"mean": float(np.mean(v)), "std": float(np.std(v))}
        for tag in ("train_envs", "heldout_env", "hard_dynamics"):
            if tag in rs[0]:
                v = [r[tag]["success_pct"] for r in rs]
                e[tag] = {"success_mean": float(np.mean(v)), "success_std": float(np.std(v)), "per_seed": v,
                          "collision_mean": float(np.mean([r[tag]["collision_pct"] for r in rs])),
                          "n_per_seed": rs[0][tag]["n"]}
        summary[kind] = e
    meta = json.loads((Path(data) / "meta.json").read_text(encoding="utf-8"))
    priv = {}
    pp = Path("results/sim_pickplace.json")
    if pp.exists():  # privileged feature-based policy + expert on the SAME evaluation episodes
        r = json.loads(pp.read_text(encoding="utf-8"))
        priv = {"expert": r.get("expert_reference"),
                **{k: {t: r["summary"][k][t] for t in ("train_envs", "heldout_env", "hard_dynamics")} | {
                    "params": r["summary"][k]["params"]} for k in ("dense_dr", "ttns_dr") if k in r["summary"]}}
    result = {"task": "camera-based closed-loop pick-place (MuJoCo)", "dataset": meta,
              "config": {"seeds": seeds, "steps": steps, "heal_steps": heal_steps, "chi": chi, "chunk_k": K,
                         "policy_hz": 20 // SUB, "image": f"{SIZE}x{SIZE} RGB '{CAMERA}' camera",
                         "controller": "src/real/deploy.py Controller (temporal ensembling)",
                         "eval": {"train_envs": n_train, "heldout_env": n_heldout, "hard_dynamics": n_hard,
                                  "seed0": 50_000}},
              "summary": summary, "runs": runs, "privileged_reference": priv,
              "scope": ("Closed loop in MuJoCo with rendered images (sim, not the physical world). The policy sees "
                        "only a 64x64 overhead camera image, measured joints and a task one-hot; the privileged "
                        "reference sees object/goal coordinates. Same evaluation episodes for both."),
              "wall_s": round(time.time() - t_all, 1)}
    Path(out_json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", default="data/qivla_vision")
    c.add_argument("--episodes", type=int, default=800)
    c.add_argument("--seed0", type=int, default=0)
    c.add_argument("--workers", type=int, default=0)
    c.add_argument("--no-randomize", action="store_true")
    t = sub.add_parser("train")
    t.add_argument("--data", default="data/qivla_vision")
    t.add_argument("--seeds", type=int, default=3)
    t.add_argument("--steps", type=int, default=6000)
    t.add_argument("--heal-steps", type=int, default=1200)
    t.add_argument("--models", default=",".join(MODELS))
    t.add_argument("--n-train", type=int, default=60)
    t.add_argument("--n-heldout", type=int, default=30)
    t.add_argument("--n-hard", type=int, default=40)
    t.add_argument("--workers", type=int, default=0)
    t.add_argument("--out", default="results/sim_vision.json")
    t.add_argument("--models-dir", default="models/sim_vision")
    a = p.parse_args()
    if a.cmd == "collect":
        print(json.dumps(collect(a.out, a.episodes, randomize=not a.no_randomize, seed0=a.seed0,
                                 workers=a.workers), indent=1))
    else:
        r = run(a.data, a.seeds, a.steps, a.heal_steps, models=a.models.split(","), n_train=a.n_train,
                n_heldout=a.n_heldout, n_hard=a.n_hard, workers=a.workers, out_json=a.out, out_models=a.models_dir)
        for k, v in r["summary"].items():
            print(k, {t: round(v[t]["success_mean"], 1) for t in ("train_envs", "heldout_env", "hard_dynamics")
                      if t in v})


if __name__ == "__main__":
    # run through the importable module so pickled checkpoints reference src.sim.vision_policy.FiLMPolicy,
    # not __main__.FiLMPolicy (which other scripts could not load)
    from src.sim.vision_policy import main as _main
    _main()

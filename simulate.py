# simulate.py — run a compiled Kobe program in the arena and record it for the
# simulator window. Two modes:
#
#   as written  no learning: every walk/run goes at the commanded speed with no
#               steering, so the robot does exactly what the program says
#   trained     a saved policy (from backend.train_policy(save_path=...)) sets
#               speed and steering while the program runs
#
# Both modes use the same seeded arena, so the two runs can be compared directly.

from __future__ import annotations

import numpy as np
import torch

from arena_env import ArenaEnv

AS_WRITTEN_ACTION = np.array([1.0, 0.5], dtype=np.float32)   # full speed, no steering


def load_actor(path: str):
    """Rebuild the actor saved by train_policy(save_path=...)."""
    from backend import Actor, SACActor
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if ckpt.get('world') not in ('arena', 'course'):
        raise ValueError('This policy was not trained in the arena simulator.')
    if ckpt['algorithm'] == 'SAC':
        actor = SACActor(ckpt['obs_dim'], action_dim=ckpt['act_dim'])
    else:
        actor = Actor(ckpt['obs_dim'], action_dim=ckpt['act_dim'])
    actor.load_state_dict(ckpt['actor'])
    actor.eval()
    return actor


def policy_action(actor, obs: np.ndarray) -> np.ndarray:
    """Deterministic action: SAC's mean action, or the deterministic actor's output."""
    from backend import SACActor
    with torch.no_grad():
        t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        if isinstance(actor, SACActor):
            _, _, a = actor.get_action(t)
        else:
            a = actor(t)
    return a.cpu().numpy()[0]


def run_episode(ir: list[dict], priorities: dict, world_seed: int, actor=None,
                algorithm: str = 'SAC', weights: dict | None = None, course: bool = False) -> dict:
    """Run one episode on the arena generated from world_seed and record every tick.

    ``weights`` (optional) are the reward weights of an effective config
    (configs.py); the trained policy observes them, so a replay must use the
    same weights it was trained with.
    """
    env = ArenaEnv(ir, priorities, algorithm, weights=weights, course=course)
    env.record = True
    obs, _ = env.reset(seed=int(world_seed))
    done = False
    while not done:
        a = AS_WRITTEN_ACTION if actor is None else policy_action(actor, obs)
        obs, _, term, trunc, _ = env.step(a)
        done = term or trunc
    return {
        'mode': 'as_written' if actor is None else 'trained',
        'course': bool(course),
        'worldSeed': int(world_seed),
        'world': env.world.to_dict(),
        'frames': env.frames,
        'dt': 0.1,
        'sensors': list(env.sensors),
        'metrics': env.episode_metrics(),
    }

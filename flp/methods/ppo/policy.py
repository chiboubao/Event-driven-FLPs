"""Use of a trained policy: save, load, and redesign a layout with the best of K episodes."""
import copy

import numpy as np
import torch

from flp.methods.ppo.network import PolicyValueNetwork
from flp.problem.environment import next_keys
from flp.settings import NETWORK


def save_policy(model, path, config):
    """config: a dictionary with at least 'workstations'; the settings of the training are kept with the weights."""
    torch.save(dict(state_dict=model.state_dict(), config=config), path)


def load_policy(path):
    """(network, config) of a file written by save_policy."""
    data = torch.load(path, map_location='cpu', weights_only=True)
    config = data['config']
    model = PolicyValueNetwork(config['workstations'], **{k: config[k] for k in NETWORK})
    model.load_state_dict(data['state_dict'])
    model.eval()
    return model, config


@torch.no_grad()
def redesign(model, env, demand, episodes=16, start=None, demand_id=None, no_return=True):
    """
    The best layout found in K episodes for a demand, starting from the layout in place (default: the default layout).
    The first episode takes the most probable action at each step (greedy), the others draw their actions.
    no_return: an episode never goes back to a layout that it has already visited, or to one of its symmetric images.
    Returns (cost, layout). torch.manual_seed makes the draws reproducible.
    """
    # the episodes run side by side: one call of the network per step. The copies share the tables of the environment
    envs = [env] + [copy.copy(env) for _ in range(episodes - 1)]
    obs = np.stack([e.reset(demand, demand_id, start) for e in envs])
    visited = np.empty((episodes, env.episode_length + 1), dtype=np.int64)       # keys of the layouts of each episode
    visited[:, 0] = [e.key(e.layout) for e in envs]
    done = False
    while not done:
        masks = np.stack([e.action_mask() for e in envs])
        if no_return:
            keys, t = next_keys(envs), env.t + 1
            new = masks & (keys[:, :, None] != visited[:, None, :t]).all(axis=2)
            masks = np.where(new.any(axis=1, keepdims=True), new, masks)         # if every action goes back, all stay possible
        policy = model.policy(torch.as_tensor(obs), torch.as_tensor(masks))
        if episodes > 1:
            actions = policy.sample()
            actions[0] = policy.probs[0].argmax()
        else:
            actions = policy.probs.argmax(-1)
        steps = [e.step(int(a)) for e, a in zip(envs, actions)]
        if no_return:
            visited[:, t] = keys[np.arange(episodes), actions]
        obs, done = np.stack([s[0] for s in steps]), steps[0][2]
    best = envs[int(np.argmin([e.best_cost for e in envs]))]
    return best.best_cost, best.best_layout.copy()

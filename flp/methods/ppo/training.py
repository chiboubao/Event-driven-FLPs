"""PPO training (proximal policy optimisation, Schulman et al. 2017) on a processor."""
import csv
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from flp.methods.ppo.network import PolicyValueNetwork
from flp.settings import NETWORK


def train(make_env, steps, clip, seed=0, log_path=None, checkpoint=None, *, n_envs, n_steps, epochs, n_minibatches, lr,
          gamma, gae_lambda, entropy_coef, value_coef, max_grad_norm, network=NETWORK, window=200, verbose=True):
    """
    make_env:    function (seed) -> environment; n_envs of them run side by side
    steps:       actions taken in all the environments together
    checkpoint:  function (network), called every 25 updates; the log is written at the same moments
    window:      finished episodes in the moving averages of the log

    Returns (network, log): one dictionary per update, with the means of the last finished episodes.
    """
    torch.manual_seed(seed)
    envs = [make_env(seed * 1000 + i) for i in range(n_envs)]
    model = PolicyValueNetwork(envs[0].n, **network)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    obs_size, n_actions = envs[0].obs_size, envs[0].n_actions

    obs_buf = torch.zeros((n_steps, n_envs, obs_size))
    mask_buf = torch.zeros((n_steps, n_envs, n_actions), dtype=torch.bool)
    act_buf = torch.zeros((n_steps, n_envs), dtype=torch.long)
    logp_buf, rew_buf, done_buf, val_buf = [torch.zeros((n_steps, n_envs)) for _ in range(4)]

    obs = torch.as_tensor(np.stack([e.reset() for e in envs]))
    mask = torch.as_tensor(np.stack([e.action_mask() for e in envs]))
    episode_return = np.zeros(n_envs)
    recent = deque(maxlen=window)            # (return, best cost, last cost, first cost), costs / default cost
    log, start = [], time.time()
    batch = n_steps * n_envs
    updates = max(1, steps // batch)

    def write_log():
        if log_path and log:
            with open(log_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(log[0]))
                writer.writeheader()
                writer.writerows(log)

    for update in range(updates):
        optimizer.param_groups[0]['lr'] = lr * (1.0 - update / updates)

        # 1. play n_steps actions in every environment
        for t in range(n_steps):
            obs_buf[t], mask_buf[t] = obs, mask
            with torch.no_grad():
                policy, value = model.policy_and_value(obs, mask)
                action = policy.sample()
                act_buf[t], logp_buf[t], val_buf[t] = action, policy.log_prob(action), value
            next_obs, next_mask = [], []
            for i, env in enumerate(envs):
                o, reward, done = env.step(int(action[i]))
                rew_buf[t, i], done_buf[t, i] = reward, float(done)
                episode_return[i] += reward
                if done:
                    recent.append((episode_return[i], env.best_cost / env.default_cost, env.cost / env.default_cost,
                                   env.start_cost / env.default_cost))
                    episode_return[i] = 0.0
                    o = env.reset()
                next_obs.append(o)
                next_mask.append(env.action_mask())
            obs, mask = torch.as_tensor(np.stack(next_obs)), torch.as_tensor(np.stack(next_mask))

        # 2. generalised advantage estimation; the end of an episode is a true end, because the elapsed time is observed
        with torch.no_grad():
            next_value = model.value(obs)
        adv, last = torch.zeros_like(rew_buf), torch.zeros(n_envs)
        for t in reversed(range(n_steps)):
            alive = 1.0 - done_buf[t]
            after = next_value if t == n_steps - 1 else val_buf[t + 1]
            delta = rew_buf[t] + gamma * after * alive - val_buf[t]
            last = delta + gamma * gae_lambda * alive * last
            adv[t] = last
        returns = adv + val_buf

        # 3. several passes over these actions, with the clipped objective
        b_obs, b_mask = obs_buf.reshape(batch, obs_size), mask_buf.reshape(batch, n_actions)
        b_act, b_logp, b_adv, b_ret = [x.reshape(-1) for x in (act_buf, logp_buf, adv, returns)]
        for _ in range(epochs):
            order = torch.randperm(batch)
            for s in range(0, batch, batch // n_minibatches):
                idx = order[s:s + batch // n_minibatches]
                policy, value = model.policy_and_value(b_obs[idx], b_mask[idx])
                ratio = torch.exp(policy.log_prob(b_act[idx]) - b_logp[idx])
                a = b_adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                policy_loss = -torch.min(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a).mean()
                value_loss = 0.5 * (value - b_ret[idx]).pow(2).mean()
                loss = policy_loss + value_coef * value_loss - entropy_coef * policy.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        if recent:
            mean = np.array(recent).mean(axis=0)
            log.append(dict(steps=(update + 1) * batch, episode_return=mean[0], best_cost_ratio=mean[1],
                            final_cost_ratio=mean[2], start_cost_ratio=mean[3], seconds=time.time() - start))
            if verbose and (update % max(1, updates // 25) == 0 or update == updates - 1):
                print(f"{log[-1]['steps']:>9,} steps  return {mean[0]:+.3f}  best cost / default cost {mean[1]:.3f}  "
                      f"{log[-1]['steps'] / log[-1]['seconds']:.0f} steps/s", flush=True)
        if (update + 1) % 25 == 0:
            if checkpoint is not None:
                checkpoint(model)
            write_log()

    write_log()
    model.eval()
    return model, log

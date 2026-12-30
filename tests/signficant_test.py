#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import torch
import numpy as np

policy_net.eval()
device = next(policy_net.parameters()).device


def choose_action(obs)
    random.seed(seed)
    np.random.seed(seed)

    obs, _ = env.reset(seed=seed)

    big_blind = env.big_blind:

    state = torch.as_tensor(obs, dtype=torch.float32, device=next(policy_net.parameters()).device).unsqueeze(0)

    with torch.no_grad():

        q_values = policy_net(state)
        mask = torch.as_tensor(env.action_mask(), dtype=torch.bool, device=q_values.device).reshape_as(q_values)

        if not mask.any():
            raise ValueError("No legal actions available")

        q_values = q_values.masked_fill(~mask, float("-inf"))
        action = q_values.argmax(dim=1).item()

    return action


def simulate_hand(seed):

    obs, info = env.reset(seed=seed)
    initial_stack = env.starting_stack
    total_reward = 0

    while True:

        action = choose_action(obs)
        obs, reward, terminated, truncated, info = (env.step(action))

        total_reward += reward

        if terminated or truncated:
            break

    final_stack = env.hero_stack

    profit = final_stack - initial_stack

    return profit


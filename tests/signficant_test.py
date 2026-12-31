#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from scipy import stats
from src.DDQN_Training import env, PokerDQN
from src.environ import Poker  

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
policy_net = PokerDQN(11,7).to(device)
policy_net.load_state_dict(torch.load("policy_net_weights.pth",map_location=device,weights_only=True))
policy_net.eval()
device = next(policy_net.parameters()).device

def simulate_hand(seed):

    random.seed(seed)
    np.random.seed(seed)

    obs, _ = env.reset(seed=seed)
    big_blind = env.big_blind

    for _ in range(100):

        state = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)

        with torch.no_grad():

            q_values = policy_net(state)
            mask = torch.as_tensor(env.action_mask(),dtype=torch.bool, device=device)
            q_values = q_values.masked_fill(~mask, float("-inf"))
            action = q_values.argmax(dim=1).item()

        obs, reward, terminated, truncated, info = (env.step(action))

        if truncated:
            raise RuntimeError("Hand truncated")

        if terminated:
            profit = float(reward)

            return profit, profit / big_blind

    raise RuntimeError("Hand exceeded step limit")


# Experiment parameters

num_sessions = 100
hands_per_session = 100
alpha = 0.05
rng = np.random.default_rng(2027)

results = []

# Collect data

for session in range(num_sessions):
    for hand in range(hands_per_session):

        seed = int(rng.integers(0, 2**32))
        profit, profit_bb = simulate_hand(seed)
        results.append({
            "session": session,
            "hand": hand,
            "profit": profit,
            "profit_bb": profit_bb
        })

    print(f"Session {session + 1}/{num_sessions} complete")


df = pd.DataFrame(results)
df.to_csv("profitability_results.csv", index=False)

session_returns = (df.groupby("session")["profit_bb"].mean() * 100).to_numpy()


# statistics

n = len(session_returns)

mean = np.mean(session_returns)
std = np.std(session_returns, ddof=1)
se = std / np.sqrt(n)

lower, upper = stats.t.interval(confidence=0.95,df=n - 1,loc=mean,scale=se)


# One-sided hypothesis test
# H0: Expected profitability <= 0
# H1: Expected profitability > 0

t_stat, p_value = stats.ttest_1samp(session_returns,popmean=0,alternative="greater")


# Results

print("\nPROFITABILITY TEST")
print("-" * 45)

print(f"Total hands: {len(df)}")
print(f"Independent sessions: {n}")
print(f"Total chip profit: {df['profit'].sum():.4f}")
print(f"Mean BB/100: {mean:.4f}")
print(f"Standard deviation: {std:.4f}")
print(f"Standard error: {se:.4f}")
print(f"95% CI: ({lower:.4f}, {upper:.4f})")
print(f"T-statistic: {t_stat:.4f}")
print(f"P-value: {p_value:.6g}")
print(f"Profitable sessions: "f"{np.mean(session_returns > 0):.2%}")

if p_value < alpha:
    print("Reject H0: Evidence of positive profitability.")
else:
    print("Fail to reject H0: Insufficient evidence.")


# Plot 1: Cumulative profitability

plt.figure(figsize=(10, 5))

plt.plot(df["profit_bb"].cumsum())
plt.axhline(0, linestyle="--", color="black")

plt.xlabel("Hands Played")
plt.ylabel("Cumulative Profit (BB)")
plt.title("DDQN Cumulative Profitability")
plt.grid(alpha=0.3)
plt.show()


# Plot 2: Distribution of session returns

plt.figure(figsize=(10, 5))

plt.hist(session_returns, bins=25, edgecolor="black", alpha=0.7)

plt.axvline(mean, color="green", linestyle="--", label=f"Mean: {mean:.2f}")

plt.axvline(0, color="red", linestyle="--", label="Break-even")

plt.xlabel("BB/100")
plt.ylabel("Frequency")
plt.title("Distribution of Session Profitability")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# Plot 3: Convergence of expected profitability

sample_sizes = np.arange(2, n + 1)

means = []
lowers = []
uppers = []

for k in sample_sizes:

    sample = session_returns[:k]

    m = np.mean(sample)
    s = np.std(sample, ddof=1) / np.sqrt(k)

    margin = stats.t.ppf(0.975, k - 1) * s

    means.append(m)
    lowers.append(m - margin)
    uppers.append(m + margin)

plt.figure(figsize=(10, 5))

plt.plot(sample_sizes, means, label="Estimated BB/100")

plt.fill_between(sample_sizes, lowers, uppers, alpha=0.2, label="95% Confidence Interval")

plt.axhline(0, color="red", linestyle="--")

plt.xlabel("Number of Sessions")
plt.ylabel("Mean BB/100")
plt.title("Convergence of Expected Profitability")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# In[ ]:





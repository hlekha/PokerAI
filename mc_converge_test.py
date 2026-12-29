#!/usr/bin/env python
# coding: utf-8

# In[6]:


import numpy as np
import pandas as pd
import random
import time
import matplotlib.pyplot as plt
from scipy.stats import linregress



from treys import Card, Deck, Evaluator
from itertools import combinations

import mc_equity_calc
from mc_equity_calc import simulate_prereveal
evaluator = Evaluator()


def exact_prob(hero, board):

    known = set(hero + board)
    remaining = [
    card for card in Deck.GetFullDeck()
    if card not in known
    ]

    hero_score = evaluator.evaluate(hero, board)

    wins = 0
    ties = 0
    total = 0

    for opp in combinations(remaining, 2):

        opp_score = evaluator.evaluate(list(opp), board)

        if hero_score < opp_score:
            wins += 1

        elif hero_score == opp_score:
            ties += 1

        total += 1

    return wins/total

# Different hero hands

test_cases = {
    "Strong Hand": {
        "hero": ['As', 'Ad'],
        "board": ['Ah', '7c', '7d', '2s', '9h']
    },

    "Medium Hand": {
        "hero": ['As', 'Jd'],
        "board": ['Ac', '7c', '4d', '9s', '2h']
    },

    "Weak Hand": {
        "hero": ["8s", "3d"],
        "board": ["Ac", "Kh", "Jd", "7s", "2h"]
    },

    "Drawing Board": {
        "hero": ["Ks", "Kd"],
        "board": ["Ah", "Jh", "9h", "7c", "2s"]
    }
}

counts = [100, 250, 750, 1500, 2500, 5000, 10000]

reps = 100
epsilon = 0.02

random.seed(42)
np.random.seed(42)

results = []
raw_estimates = {}

for name, case in test_cases.items():

    hero = [Card.new(c) for c in case["hero"]]
    board = [Card.new(c) for c in case["board"]]

    true_p = exact_prob(hero, board)

    for N in counts:

        estimates = []
        start = time.perf_counter()

        for i in range(reps):

            estimate = simulate_prereveal(*case["hero"], *case["board"], N=N)
            estimates.append(estimate)

        runtime = time.perf_counter() - start

        estimates = np.array(estimates)
        errors = estimates - true_p

        raw_estimates[(name, N)] = estimates

        results.append({
            "hand": name,
            "N": N,
            "true_probability": true_p,
            "mean_estimate": estimates.mean(),
            "bias": errors.mean(),
            "empirical_std": estimates.std(ddof=1),
            "theoretical_std": np.sqrt(true_p * (1 - true_p) / N),
            "rmse": np.sqrt(np.mean(errors**2)),
            "mae": np.mean(np.abs(errors)),
            "error_probability": np.mean(np.abs(errors) >= epsilon),
            "chebyshev_bound": min(1, true_p * (1 - true_p) / (N * epsilon**2)),
            "runtime": runtime / reps
        })

        print(f"{name} | N={N} | " f"True={true_p:.4f} | " f"Estimated={estimates.mean():.4f}")

df = pd.DataFrame(results)

df.to_csv("monte_carlo_results.csv", index=False)

print(df)

for name, group in df.groupby("hand"):

    plt.figure(figsize=(9, 5))

    plt.errorbar(group["N"], group["mean_estimate"], yerr=group["empirical_std"], marker="o", capsize=4, label="Monte Carlo Estimate ± 1 SD")

    plt.axhline(group["true_probability"].iloc[0], linestyle="--", label="Exact Probability")

    plt.xscale("log")
    plt.xlabel("Number of Simulations")
    plt.ylabel("Win Probability")
    plt.title(f"Monte Carlo Convergence: {name}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

for name, group in df.groupby("hand"):

    plt.figure(figsize=(9, 5))

    plt.loglog(group["N"], group["rmse"], marker="o", label="Empirical RMSE")

    plt.loglog(group["N"], group["theoretical_std"], linestyle="--", label="Theoretical RMSE")

    plt.xlabel("Number of Simulations")
    plt.ylabel("RMSE")
    plt.title(f"Monte Carlo Error Decay: {name}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


# In[11]:


for name, group in df.groupby("hand"):

    plt.figure(figsize=(9, 5))

    plt.plot(group["N"], group["error_probability"], marker="o", label="Empirical Error Probability")

    plt.plot(group["N"], group["chebyshev_bound"], linestyle="--", label="Chebyshev Upper Bound")

    plt.xscale("log")
    plt.xlabel("Number of Simulations")
    plt.ylabel("Probability")
    plt.title(f"Chebyshev's Inequality: {name}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


# In[ ]:





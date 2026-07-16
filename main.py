import matplotlib.pyplot as plt
import numpy as np


# --- Figure 2.1: the (stationary) 10-armed testbed ---


def get_true_rewards(rng, k, N):
    q_star = rng.normal(loc=0, scale=1, size=k)
    rewards = rng.normal(loc=q_star, scale=1, size=(N, k))

    return q_star, rewards


def plot_testbed(q_star, rewards):
    k = len(q_star)
    actions = np.arange(1, k + 1)

    fig, ax = plt.subplots(figsize=(10, 6))

    parts = ax.violinplot(
        rewards,
        positions=actions,
        widths=0.5,
        showextrema=False,
    )
    for body in parts["bodies"]:
        body.set_facecolor("0.6")
        body.set_alpha(1.0)

    ax.axhline(0, color="black", linewidth=0.8, linestyle=(0, (6, 6)))

    # Mean tick and q*(a) label on each violin
    for a, q in zip(actions, q_star):
        ax.hlines(q, a - 0.15, a + 0.15, color="black", linewidth=1)
        ax.text(a + 0.2, q, rf"$q_*({a})$", va="center", fontsize=11)

    ax.set_xticks(actions)
    ax.set_xlabel("Action", fontsize=13)
    ax.set_ylabel("Reward\ndistribution", fontsize=13, rotation=0, ha="right", va="center")
    ax.set_ylim(-4, 4)
    ax.set_yticks(range(-3, 4))

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(left=False)

    fig.tight_layout()
    return fig


# --- Exercise 2.5: sample averages vs constant step size on a nonstationary bandit ---

METHODS = ("sample average", "constant step size")


def epsilon_greedy(rng, Q, epsilon):
    if rng.random() < epsilon:
        return rng.integers(len(Q))
    # greedy, breaking ties randomly
    return rng.choice(np.flatnonzero(Q == Q.max()))


def experiment(rng, k=10, epsilon=0.1, alpha=0.1, N=10_000):
    """One run: both agents play the same drifting bandit for N steps.

    Returns per-step rewards and was-the-action-optimal flags, keyed by method.
    """
    q_star = np.zeros(k)  # all arms start equal, then random-walk

    Q = {method: np.zeros(k) for method in METHODS}
    n = np.zeros(k, dtype=int)  # pull counts, used by the sample-average agent

    rewards = {method: np.zeros(N) for method in METHODS}
    optimal = {method: np.zeros(N) for method in METHODS}

    for t in range(N):
        best_action = np.argmax(q_star)

        for method in METHODS:
            a = epsilon_greedy(rng, Q[method], epsilon)
            reward = rng.normal(loc=q_star[a], scale=1)

            if method == "sample average":
                n[a] += 1
                step = 1 / n[a]
            else:
                step = alpha
            Q[method][a] += step * (reward - Q[method][a])

            rewards[method][t] = reward
            optimal[method][t] = a == best_action

        # every arm drifts each step
        q_star += rng.normal(loc=0, scale=0.01, size=k)

    return rewards, optimal


def run_experiments(rng, runs=300, N=10_000, **kwargs):
    """Average reward and %-optimal curves over many independent runs."""
    avg_reward = {method: np.zeros(N) for method in METHODS}
    pct_optimal = {method: np.zeros(N) for method in METHODS}

    for run in range(runs):
        rewards, optimal = experiment(rng, N=N, **kwargs)
        for method in METHODS:
            avg_reward[method] += rewards[method]
            pct_optimal[method] += optimal[method]
        if (run + 1) % 50 == 0:
            print(f"{run + 1}/{runs} runs done")

    for method in METHODS:
        avg_reward[method] /= runs
        pct_optimal[method] /= runs

    return avg_reward, pct_optimal


def plot_exercise_2_5(avg_reward, pct_optimal):
    fig, (ax_reward, ax_optimal) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    colors = {"sample average": "#2166ac", "constant step size": "#b2182b"}

    for method in METHODS:
        ax_reward.plot(avg_reward[method], color=colors[method], linewidth=1.5, label=method)
        ax_optimal.plot(pct_optimal[method] * 100, color=colors[method], linewidth=1.5, label=method)

    ax_reward.set_ylabel("Average\nreward", rotation=0, ha="right", va="center", fontsize=12)
    ax_optimal.set_ylabel("%\nOptimal\naction", rotation=0, ha="right", va="center", fontsize=12)
    ax_optimal.set_xlabel("Steps", fontsize=12)
    ax_optimal.set_ylim(0, 100)
    ax_reward.legend(frameon=False)

    for ax in (ax_reward, ax_optimal):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.tight_layout()
    return fig


def main():
    rng = np.random.default_rng(seed=42)

    q_star, rewards = get_true_rewards(rng, k=10, N=10_000)
    fig = plot_testbed(q_star, rewards)
    fig.savefig("testbed.png", dpi=150)

    avg_reward, pct_optimal = run_experiments(rng)
    fig = plot_exercise_2_5(avg_reward, pct_optimal)
    fig.savefig("exercise_2_5.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()

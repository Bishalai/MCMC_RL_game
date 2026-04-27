import matplotlib.pyplot as plt
import numpy as np

def plot_learning_curves(logs):
    """Win rate and return smoothed over training."""
    episodes = [l["episode"] for l in logs]
    returns  = [l["total_return"] for l in logs]
    wins     = [float(l["success"]) for l in logs]

    # Rolling window smoothing
    window = max(1, len(logs) // 20)
    def smooth(x): return np.convolve(x, np.ones(window)/window, 'valid')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(smooth(returns), color='#D85A30')
    ax1.set_title('Average return per episode')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Return')
    ax1.axhline(0, color='gray', lw=0.5, linestyle='--')

    ax2.plot(smooth(wins), color='#1D9E75')
    ax2.set_title('Win rate (reached goal)')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Win rate')
    ax2.set_ylim(0, 1)

    plt.tight_layout()
    plt.show()

def plot_q_convergence(logs):
    """Epsilon decay curve — proxy for exploration collapse."""
    epsilons = [l["epsilon"] for l in logs]
    plt.figure(figsize=(8, 3))
    plt.plot(epsilons, color='#534AB7')
    plt.title('ε decay over training')
    plt.xlabel('Episode')
    plt.ylabel('ε (exploration rate)')
    plt.tight_layout()
    plt.show()
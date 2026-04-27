import numpy as np

def run_training(env, agent, n_episodes=8000, max_steps=200,
                 eval_every=500, verbose=True):
    """
    Connects environment ↔ agent in the MC learning loop.

    Each episode is a Markov chain sample:
      s0 --a0--> s1 --a1--> s2 ... sT (terminal)
    The full trajectory is handed to agent.update() once done.
    """
    logs = []   # {episode, total_return, steps, epsilon, success}

    for ep in range(1, n_episodes + 1):
        state   = env.reset()
        episode = []           # trajectory buffer: (s, a, r)
        done    = False
        steps   = 0

        # ── Roll out one full episode ──────────────────────────────────
        while not done and steps < max_steps:
            action             = agent.act(state)
            next_state, r, done, _ = env.step(action)
            episode.append((state, action, r))
            state  = next_state
            steps += 1

        # ── Monte Carlo update once the episode is complete ───────────
        agent.update(episode)

        total_return = sum(r for _, _, r in episode)
        logs.append({
            "episode":      ep,
            "total_return": total_return,
            "steps":        steps,
            "epsilon":      agent.epsilon,
            "success":      done and state == env.goal
        })

        if verbose and ep % eval_every == 0:
            recent = logs[-eval_every:]
            win_rate = np.mean([l["success"] for l in recent])
            avg_ret  = np.mean([l["total_return"] for l in recent])
            print(f"Ep {ep:>6} | ε={agent.epsilon:.3f} | "
                  f"win rate={win_rate:.1%} | avg return={avg_ret:.3f}")

    return logs
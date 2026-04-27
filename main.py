from envs.gridworld      import GridWorld
from agents.mc_agent     import MCAgent
from training.runner     import run_training
from analysis.visualize  import plot_learning_curves, plot_q_convergence
from analysis.pygame_render import run_pygame

# ── 1. Build environment ──────────────────────────────────────────────
env = GridWorld(size=6)

# ── 2. Build agent ────────────────────────────────────────────────────
agent = MCAgent(
    n_actions=4,
    gamma=0.99,          # high gamma = care about long-run reward
    epsilon=1.0,         # start fully random
    epsilon_min=0.05,
    epsilon_decay=0.997  # slower decay = more exploration early
)

# ── 3. Train (Monte Carlo over Markov chain episodes) ─────────────────
logs = run_training(env, agent, n_episodes=8000, eval_every=500)

# ── 4. Extract learned policy and values ─────────────────────────────
V, policy = agent.get_value_and_policy()

# ── 5. Static matplotlib visualisation ───────────────────────────────
plot_learning_curves(logs)
plot_q_convergence(logs)
env.render_static(V=V, policy=policy, title="Learned policy after 8000 episodes")

# ── 6. Live pygame visualisation ──────────────────────────────────────
agent.epsilon = 0.0    # pure greedy — exploit everything learned
run_pygame(env, agent, cell=90, fps=5)
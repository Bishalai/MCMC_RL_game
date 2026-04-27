from collections import defaultdict
import numpy as np

class MCAgent:
    """
    Monte Carlo Control agent.
    - Stores Q(s,a) as a defaultdict of numpy arrays.
    - Acts via ε-greedy policy.
    - Updates Q using first-visit MC with incremental mean.
    - The Markov property is encoded here: Q(s,a) depends only
      on the current state s, not on history — memoryless.
    """

    def __init__(self, n_actions=4, gamma=0.99,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.997):
        self.n_actions     = n_actions
        self.gamma         = gamma           # discount factor
        self.epsilon       = epsilon         # exploration rate
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: state → array of action values
        # defaultdict means unseen states get zeros automatically
        self.Q       = defaultdict(lambda: np.zeros(n_actions))
        # Stores all returns observed for each (s,a) pair
        self.returns = defaultdict(list)

    # ------------------------------------------------------------------
    # Decision-making: ε-greedy over Q(s, ·)
    # ------------------------------------------------------------------
    def act(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)   # explore
        return int(np.argmax(self.Q[state]))            # exploit

    # ------------------------------------------------------------------
    # Learning: First-visit Monte Carlo update
    # This is where the Markov Chain + MC sampling connect:
    # - The episode IS a Markov chain sample path
    # - We compute discounted returns backward through it
    # - We only update Q(s,a) on the FIRST visit to each (s,a)
    # ------------------------------------------------------------------
    def update(self, episode):
        """
        episode: list of (state, action, reward) tuples
        for a complete trajectory s0,a0,r1,s1,a1,r2,...,sT
        """
        G       = 0.0
        visited = set()

        for state, action, reward in reversed(episode):
            G = self.gamma * G + reward   # discounted return

            if (state, action) not in visited:       # first-visit check
                visited.add((state, action))
                self.returns[(state, action)].append(G)
                # Incremental mean = running average of all returns
                n = len(self.returns[(state, action)])
                self.Q[state][action] += (G - self.Q[state][action]) / n

        # Decay exploration after each episode
        self.epsilon = max(self.epsilon_min,
                           self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    # Extract learned value function V(s) and greedy policy π(s)
    # ------------------------------------------------------------------
    def get_value_and_policy(self):
        V      = {s: float(np.max(q)) for s, q in self.Q.items()}
        policy = {s: int(np.argmax(q)) for s, q in self.Q.items()}
        return V, policy
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

class GridWorld:
    """
    NxN grid. Agent navigates from start to goal avoiding walls.
    Implements the Gym-style interface: reset(), step(), render().
    """
    ACTIONS = {0: (-1,0), 1: (1,0), 2: (0,-1), 3: (0,1)}
    ACTION_SYMBOLS = {0:'↑', 1:'↓', 2:'←', 3:'→'}

    def __init__(self, size=6, walls=None, start=(0,0), goal=None):
        self.size   = size
        self.start  = start
        self.goal   = goal or (size-1, size-1)
        # Default maze walls — customise freely
        self.walls  = walls or {(1,1),(1,2),(2,2),(3,1),(3,3),(4,2)}
        self.agent  = start

    # ------------------------------------------------------------------
    # Core MDP interface
    # ------------------------------------------------------------------
    def reset(self):
        self.agent = self.start
        return self.agent                  # state = (row, col)

    def step(self, action):
        dr, dc   = self.ACTIONS[action]
        r, c     = self.agent
        nr, nc   = r + dr, c + dc

        # Boundary + wall check — agent stays put if blocked
        if 0 <= nr < self.size and 0 <= nc < self.size \
                and (nr, nc) not in self.walls:
            self.agent = (nr, nc)

        done   = (self.agent == self.goal)
        reward = self._reward(done)
        return self.agent, reward, done, {}

    def _reward(self, done):
        if done:
            return  1.0   # reaching the goal
        if self.agent in self.walls:
            return -1.0   # should never happen, but safety net
        return -0.01      # small step penalty encourages short paths

    # ------------------------------------------------------------------
    # Matplotlib visualisation — static snapshot
    # ------------------------------------------------------------------
    def render_static(self, V=None, policy=None, title="GridWorld"):
        fig, ax = plt.subplots(figsize=(self.size, self.size))
        ax.set_xlim(0, self.size)
        ax.set_ylim(0, self.size)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(title, fontsize=14)

        for r in range(self.size):
            for c in range(self.size):
                pos = (r, c)
                # Choose cell color
                if pos in self.walls:
                    color = '#2C2C2A'
                elif pos == self.goal:
                    color = '#1D9E75'   # teal: goal
                elif pos == self.start:
                    color = '#185FA5'   # blue: start
                elif pos == self.agent:
                    color = '#D85A30'   # coral: agent
                elif V is not None:
                    # Heat-map intensity from value function
                    v_norm = (V.get(pos, 0) - min(V.values())) / \
                             (max(V.values()) - min(V.values()) + 1e-9)
                    color  = plt.cm.YlOrRd(v_norm)
                else:
                    color = '#F1EFE8'

                rect = patches.FancyBboxPatch(
                    (c + 0.05, self.size - r - 0.95),
                    0.9, 0.9,
                    boxstyle="round,pad=0.04",
                    facecolor=color, edgecolor='white', linewidth=1.5
                )
                ax.add_patch(rect)

                # Policy arrows
                if policy and pos not in self.walls and pos != self.goal:
                    sym = self.ACTION_SYMBOLS[policy.get(pos, 0)]
                    ax.text(c + 0.5, self.size - r - 0.5, sym,
                            ha='center', va='center', fontsize=14,
                            color='white' if pos in (self.goal, self.start) else '#2C2C2A')

                # Value text
                if V and pos not in self.walls:
                    ax.text(c + 0.5, self.size - r - 0.78,
                            f"{V.get(pos, 0):.2f}",
                            ha='center', va='center', fontsize=7,
                            color='white' if pos in (self.goal, self.start) else '#888780')

        plt.tight_layout()
        plt.show()
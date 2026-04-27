import pygame, sys, time

COLORS = {
    'empty':  (241, 239, 232),
    'wall':   ( 44,  44,  42),
    'goal':   ( 29, 158, 117),
    'start':  ( 24,  95, 165),
    'agent':  (216,  90,  48),
    'path':   (206, 183, 255),
}

def run_pygame(env, agent, cell=90, fps=6):
    """
    Watch a trained agent solve the maze in real time.
    Press Q or close the window to quit.
    """
    pygame.init()
    n    = env.size
    W, H = n * cell, n * cell + 60
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("GridWorld — MC Agent")
    font = pygame.font.SysFont('monospace', 14)
    clock = pygame.time.Clock()

    state = env.reset()
    path  = [state]
    done  = False
    total_reward = 0.0
    steps = 0

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or \
               (event.type == pygame.KEYDOWN and event.key == pygame.K_q):
                pygame.quit(); sys.exit()

        screen.fill((255, 255, 255))

        # Draw grid
        for r in range(n):
            for c in range(n):
                pos = (r, c)
                if pos in env.walls:
                    color = COLORS['wall']
                elif pos == env.goal:
                    color = COLORS['goal']
                elif pos == env.start:
                    color = COLORS['start']
                elif pos in path[:-1]:
                    color = COLORS['path']    # visited trail
                elif pos == state:
                    color = COLORS['agent']
                else:
                    color = COLORS['empty']

                pygame.draw.rect(screen, color,
                    (c*cell+2, r*cell+2, cell-4, cell-4),
                    border_radius=8)

                # Show Q-value of best action in each cell
                if pos not in env.walls:
                    q_val = max(agent.Q[pos]) if pos in agent.Q else 0
                    txt = font.render(f"{q_val:.2f}", True, (136,135,128))
                    screen.blit(txt, (c*cell+5, r*cell+5))

        # Status bar
        status = font.render(
            f"Step {steps}  |  Reward {total_reward:.2f}  |  "
            f"ε={agent.epsilon:.3f}  |  {'DONE!' if done else 'running'}",
            True, (44, 44, 42)
        )
        screen.blit(status, (8, n*cell + 18))
        pygame.display.flip()
        clock.tick(fps)

        if not done:
            action = agent.act(state)          # greedy (ε≈0 after training)
            state, reward, done, _ = env.step(action)
            path.append(state)
            total_reward += reward
            steps += 1
        else:
            time.sleep(2)
            state = env.reset()
            path  = [state]
            done  = False
            total_reward = 0.0
            steps = 0
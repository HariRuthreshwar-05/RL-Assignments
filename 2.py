import numpy as np
import random

# ==========================================
# 1. Environment Setup (Gridworld)
# ==========================================

GRID_SIZE = 4
START_POS = (0, 0)
GOAL_POS = (3, 3)
TRAPS = [(1, 1), (2, 2)]

# Actions: 0=Up, 1=Right, 2=Down, 3=Left
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ACTION_NAMES = ["Up", "Right", "Down", "Left"]

def state_to_index(pos):
    """Converts a (y, x) tuple into a single integer index for the Q-table."""
    y, x = pos
    return y * GRID_SIZE + x

def step(pos, action_idx):
    """Takes a step in the environment and returns (new_pos, reward, done)."""
    y, x = pos
    dy, dx = ACTIONS[action_idx]
    
    # Calculate new position, but prevent walking off the grid
    new_y = max(0, min(GRID_SIZE - 1, y + dy))
    new_x = max(0, min(GRID_SIZE - 1, x + dx))
    new_pos = (new_y, new_x)
    
    # Determine reward and if the game is over
    if new_pos == GOAL_POS:
        return new_pos, 10, True  # Found the goal!
    elif new_pos in TRAPS:
        return new_pos, -10, True # Fell in a trap!
    else:
        return new_pos, -1, False # Standard step penalty to encourage speed

# ==========================================
# 2. Q-Learning Algorithm
# ==========================================

# Initialize Q-table with zeros
num_states = GRID_SIZE * GRID_SIZE
num_actions = len(ACTIONS)
q_table = np.zeros((num_states, num_actions))

# Hyperparameters
alpha = 0.1       # Learning rate: How quickly to adopt new information
gamma = 0.9       # Discount factor: Importance of future rewards
epsilon = 0.2     # Exploration rate: 20% chance to take a random action
episodes = 1000   # Number of games to play during training

print("Training the agent...")

for episode in range(episodes):
    current_pos = START_POS
    done = False
    
    while not done:
        state_idx = state_to_index(current_pos)
        
        # Epsilon-Greedy Strategy: Explore or Exploit?
        if random.uniform(0, 1) < epsilon:
            action_idx = random.randint(0, 3) # Explore: pick random action
        else:
            action_idx = np.argmax(q_table[state_idx]) # Exploit: pick best known action
            
        # Take the action
        next_pos, reward, done = step(current_pos, action_idx)
        next_state_idx = state_to_index(next_pos)
        
        # Bellman Equation: Update the Q-value
        # Q(s,a) = Q(s,a) + alpha * [Reward + gamma * max(Q(s',a')) - Q(s,a)]
        old_value = q_table[state_idx, action_idx]
        next_max = np.max(q_table[next_state_idx])
        
        new_value = old_value + alpha * (reward + gamma * next_max - old_value)
        q_table[state_idx, action_idx] = new_value
        
        current_pos = next_pos

print("Training complete!\n")

# ==========================================
# 3. Test the Learned Policy
# ==========================================

print("--- Agent Testing ---")
current_pos = START_POS
done = False
steps_taken = 0

while not done and steps_taken < 20:
    print(f"Current Position: {current_pos}")
    state_idx = state_to_index(current_pos)
    
    # Always exploit the best action during testing (epsilon = 0)
    best_action_idx = np.argmax(q_table[state_idx])
    action_name = ACTION_NAMES[best_action_idx]
    
    print(f"Agent chooses to move: {action_name}")
    
    current_pos, reward, done = step(current_pos, best_action_idx)
    steps_taken += 1
    
    if reward == 10:
        print(f"Final Position: {current_pos} -> GOAL REACHED! (+10)")
    elif reward == -10:
        print(f"Final Position: {current_pos} -> FELL IN TRAP! (-10)")
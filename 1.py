import numpy as np

# ==========================================
# 1. Environment Setup (MDP)
# ==========================================

# States
NUM_STATES = 3
EMPTY = 0
APPROACHING = 1
WAITING = 2
STATE_NAMES = ["Empty", "Approaching", "Waiting"]

# Actions
NUM_ACTIONS = 3
CLOSE = 0
WAIT = 1
OPEN = 2
ACTION_NAMES = ["Close", "Wait", "Open"]

# Rewards matrix R[state, action]
# Defines the immediate reward for taking an action in a given state
R = np.array([
    [  1,  -1,  -2],  # State 0: Empty (Reward closing, penalize opening)
    [ -5,  -1,  10],  # State 1: Approaching (Penalize closing, highly reward opening)
    [-10,  -5,  10]   # State 2: Waiting (Heavily penalize closing, highly reward opening)
])

# Transition Probabilities matrix P[state, action, next_state]
P = np.zeros((NUM_STATES, NUM_ACTIONS, NUM_STATES))

# From Empty (0)
P[EMPTY, CLOSE] = [0.8, 0.2, 0.0]  # 80% stays empty, 20% someone approaches
P[EMPTY, WAIT]  = [0.8, 0.2, 0.0]
P[EMPTY, OPEN]  = [0.8, 0.2, 0.0]

# From Approaching (1)
P[APPROACHING, CLOSE] = [0.1, 0.1, 0.8]  # 80% they reach the door and wait, 10% they leave
P[APPROACHING, WAIT]  = [0.1, 0.1, 0.8]
P[APPROACHING, OPEN]  = [0.9, 0.1, 0.0]  # 90% they walk through (empty), 10% another approaches

# From Waiting (2)
P[WAITING, CLOSE] = [0.2, 0.0, 0.8]      # 80% they keep waiting, 20% they give up and leave
P[WAITING, WAIT]  = [0.2, 0.0, 0.8]
P[WAITING, OPEN]  = [0.9, 0.1, 0.0]      # 90% they walk through, 10% another approaches

# ==========================================
# 2. Policy Iteration Algorithm
# ==========================================

def policy_evaluation(pi, V, P, R, gamma, theta=1e-6):
    """
    Evaluates the value function V for a given policy pi.
    """
    while True:
        delta = 0
        for s in range(NUM_STATES):
            v = V[s]
            a = pi[s]
            # V(s) = R(s,a) + gamma * sum(P(s'|s,a) * V(s'))
            expected_future_value = sum([P[s, a, s_prime] * V[s_prime] for s_prime in range(NUM_STATES)])
            V[s] = R[s, a] + gamma * expected_future_value
            
            delta = max(delta, abs(v - V[s]))
            
        if delta < theta:
            break
    return V

def policy_improvement(pi, V, P, R, gamma):
    """
    Improves the policy pi by acting greedily with respect to V.
    """
    policy_stable = True
    for s in range(NUM_STATES):
        old_action = pi[s]
        
        # Calculate expected value for all actions
        action_values = np.zeros(NUM_ACTIONS)
        for a in range(NUM_ACTIONS):
            expected_future_value = sum([P[s, a, s_prime] * V[s_prime] for s_prime in range(NUM_STATES)])
            action_values[a] = R[s, a] + gamma * expected_future_value
            
        # Update policy to choose the action with the maximum value
        pi[s] = np.argmax(action_values)
        
        if old_action != pi[s]:
            policy_stable = False
            
    return pi, policy_stable

def policy_iteration(P, R, gamma=0.9):
    """
    Executes the full Policy Iteration loop.
    """
    # Initialize arbitrary policy and value function
    pi = np.zeros(NUM_STATES, dtype=int) 
    V = np.zeros(NUM_STATES)
    
    iteration = 1
    while True:
        print(f"Iteration {iteration}...")
        # 1. Evaluate current policy
        V = policy_evaluation(pi, V, P, R, gamma)
        
        # 2. Improve policy
        pi, policy_stable = policy_improvement(pi, V, P, R, gamma)
        
        if policy_stable:
            print("Policy stabilized!\n")
            break
        iteration += 1
        
    return pi, V

# ==========================================
# 3. Execution
# ==========================================

if __name__ == "__main__":
    discount_factor = 0.9  # Gamma: How much we care about future rewards vs immediate
    
    optimal_policy, optimal_values = policy_iteration(P, R, gamma=discount_factor)
    
    print("--- Final Results ---")
    print("\nOptimal Value Function:")
    for s in range(NUM_STATES):
        print(f"State: {STATE_NAMES[s]} -> Value: {optimal_values[s]:.2f}")
        
    print("\nOptimal Policy:")
    for s in range(NUM_STATES):
        state_name = STATE_NAMES[s]
        action_name = ACTION_NAMES[optimal_policy[s]]
        print(f"If '{state_name}', the door should: [{action_name}]")
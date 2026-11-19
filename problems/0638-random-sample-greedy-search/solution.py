import numpy as np

def random_sample_greedy_search(q_table: np.ndarray, states: list, sample_size: int, epsilon: float, seed: int) -> dict:
    """
    Perform Random Sample Greedy action selection for a batch of states.
    
    Args:
        q_table: np.ndarray of shape (num_states, num_actions), Q-value estimates
        states: list of int, state indices to select actions for
        sample_size: int, number of actions to sample for greedy selection
        epsilon: float, probability of selecting a uniformly random action
        seed: int, random seed for reproducibility
    
    Returns:
        dict with keys:
            'actions': list of int, selected action indices
            'q_values': list of float, Q-values for selected actions (rounded to 4 dp)
            'greedy_match_rate': float, fraction matching true greedy (rounded to 4 dp)
    """
    rng = np.random.RandomState(seed)

    num_actions = q_table.shape[1]

    k = min(sample_size, num_actions)

    actions = []
    q_values = []
    greedy_matches = 0

    for state in states:
        if rng.random() < epsilon:
            action = rng.randint(0, num_actions)
        else:
            sampled_actions = rng.choice(
                num_actions, size = k, replace = False
            )
            sampled_actions = np.sort(sampled_actions)

            sampled_q_values = q_table[state, sampled_actions]

            best_idx = np.argmax(sampled_q_values)
            action = sampled_actions[best_idx]

        action = int(action)
        actions.append(action)
        q_values.append(round(float(q_table[state,action]),4))

        true_greedy_action = int(np.argmax(q_table[state]))

        if action == true_greedy_action:
            greedy_matches+=1

    match_rate = (
        greedy_matches / len(states) if len(states) > 0 else 0.0
    )


    return {
        "actions":actions,
        "q_values":q_values,
        "greedy_match_rate": round(float(match_rate),4)
    }
from rdkit import Chem # no idea but it has to be the first to import

import os
import json
import math
import numpy as np
import torch
from tqdm import tqdm
from datetime import datetime

from utils import CSVWriter, get_fingerprint
from environment import QED_SA_RewardMolecule
from agent import Agent
import hyp


# Initialize the environment
env = QED_SA_RewardMolecule(
    discount_factor=hyp.discount_factor,
    atom_types=set(hyp.atom_types),
    init_mol=hyp.start_molecule,
    allow_removal=hyp.allow_removal,
    allow_no_modification=hyp.allow_no_modification,
    allow_bonds_between_rings=hyp.allow_bonds_between_rings,
    allowed_ring_sizes=set(hyp.allowed_ring_sizes),
    max_steps=hyp.max_steps_per_episode,
)
env.initialize()


# Initialize the agent
# DQN Inputs and Outputs:
# input: appended action (fingerprint_length + 1) .
# Output size is (1).
agent = Agent(hyp.fingerprint_length + 1, 1, 
              device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))


# Initialize the writer
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
TB_LOG_PATH = f"./Results/runs/{TIMESTAMP}"
writer = CSVWriter(TB_LOG_PATH)

# Save the hyperparameters
with open(os.path.join(TB_LOG_PATH, "hyp.json"), "w") as f:
    json.dump(hyp.HYPERPARAMETERS, f, indent=2, sort_keys=True)

# Initial molecule score
discounted_reward = env._reward()
initial_reward = discounted_reward * env.discount_factor ** (env.num_steps_taken - env.max_steps)
print(f"Initial reward: {initial_reward}")

# Initialize the variables in the main loop``
episodes = 0
# batch_losses = []
unique_smiles = set()

# Main loop
try:
    for it in tqdm(range(hyp.iterations)):

        ### 1. get T-t, A_t ###
        steps_left = hyp.max_steps_per_episode - env.num_steps_taken

        # Compute a list of all possible valid actions. (Here valid_actions stores the states after taking the possible actions)
        valid_actions = list(env.get_valid_actions())

        # Append each valid action to steps_left and store in observations.
        observations = np.vstack(
            [
                np.append(
                    get_fingerprint(
                        act, hyp.fingerprint_length, hyp.fingerprint_radius
                    ),
                    steps_left,
                )
                for act in valid_actions
            ]
        )  # (num_actions, fingerprint_length)

        observations_tensor = torch.Tensor(observations)
        # Get action through epsilon-greedy policy with the following scheduler.
        epsilon = hyp.epsilon_end + (hyp.epsilon_start - hyp.epsilon_end) * \
            math.exp(-1. * it / hyp.epsilon_decay)

        ### 2. get a_t from agent and take the step in the env ###
        a = agent.get_action(observations_tensor, epsilon)

        # Find out the new state (we store the new state in "action" here. Bit confusing but taken from original implementation)
        action = valid_actions[a]
        # Take a step based on the action
        result = env.step(action)

        # s_{t+1}, T-t; This is y_t for the DQN update
        action_fingerprint = np.append(
            get_fingerprint(action, hyp.fingerprint_length, hyp.fingerprint_radius),
            steps_left,
        )

        # Compute number of steps left (T-(t+1))
        steps_left = hyp.max_steps_per_episode - env.num_steps_taken

        # [(a_{t+1}, T-(t+1))]; used for target_t for the DQN update
        action_fingerprints = np.vstack(
            [
                np.append(
                    get_fingerprint(
                        act, hyp.fingerprint_length, hyp.fingerprint_radius
                    ),
                    steps_left,
                )
                for act in env.get_valid_actions()
            ]
        )  # (num_actions, fingerprint_length + 1)

        # Update replay buffer
        agent.replay_buffer.add(
            obs_t=action_fingerprint,  # (fingerprint_length + 1)
            action=0,  # No use
            reward=result.reward,
            obs_tp1=action_fingerprints,  # (num_actions, fingerprint_length + 1)
            done=float(result.terminated),
        )

        if result.terminated: # episode is done
            final_reward = result.reward
            writer.add_row("episode_reward", final_reward, episodes)
            # writer.add_row("episode_loss", 
            #             np.array(batch_losses).mean() if len(batch_losses) != 0 else np.nan, 
            #             episodes)

            final_smiles = Chem.MolToSmiles(Chem.MolFromSmiles(action)) # convert to canonical SMILES
            unique_smiles.add(final_smiles)
            unique_count = len(unique_smiles)
            writer.add_row("episode_smiles", final_smiles, episodes)
            writer.add_row("episode_unique", unique_count, episodes)

            episodes += 1
            batch_losses = []
            env.initialize()

        if it % hyp.update_interval == 0 and agent.replay_buffer.__len__() >= hyp.batch_size:
            for update in range(hyp.num_updates_per_it):
                # if buffer is large enough, update the agent for num_updates_per_it times every update_interval iterations
                loss = agent.update_params(hyp.batch_size, hyp.gamma, hyp.polyak)
                # loss = loss.item()
                # batch_losses.append(loss)
finally:
    writer.close()

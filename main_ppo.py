from rdkit import Chem  # no idea but it has to be the first to import

import os
import json
import numpy as np
import torch
from tqdm import tqdm
from datetime import datetime

from utils import CSVWriter, get_fingerprint
from environment import QED_SA_RewardMolecule
from agent_ppo import PPOAgent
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
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
agent = PPOAgent(
    state_dim=hyp.fingerprint_length,
    action_dim=hyp.fingerprint_length,  # not really used
    t_dep=True,
    device=device,
)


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

# Initialize the variables in the main loop
episodes = 0
unique_smiles = set()

# Main loop
pbar = tqdm(total=hyp.ppo_iterations * hyp.ppo_rollout_steps)
try:
    for it in range(hyp.ppo_iterations):
        env.initialize()

        for t in range(hyp.ppo_rollout_steps):
            steps_left = hyp.max_steps_per_episode - env.num_steps_taken

            # state fingerprint
            state_fp = get_fingerprint(
                env.state,
                hyp.fingerprint_length,
                hyp.fingerprint_radius,
            )

            # action space fingerprints
            valid_actions = list(env.get_valid_actions())
            action_space_fp = [
                get_fingerprint(act, hyp.fingerprint_length, hyp.fingerprint_radius)
                for act in valid_actions
            ]
            action_space_fp = np.array(action_space_fp, dtype=np.float32)  # (N, F)

            # rollout: no grad
            action_idx, log_prob = agent.select_action(state_fp, action_space_fp, steps_left)
            value = agent.get_value(state_fp, steps_left)

            action = valid_actions[action_idx]
            result = env.step(action)

            # store into buffer
            agent.store_rollout_step(
                state=state_fp,
                action_space=action_space_fp,
                action_idx=action_idx,
                log_prob=log_prob,
                reward=result.reward,
                value=value,
                done=result.terminated,
                t=steps_left,
            )

            if result.terminated:
                final_reward = result.reward
                writer.add_row("episode_reward", final_reward, episodes)

                final_smiles = Chem.MolToSmiles(Chem.MolFromSmiles(action))  # canonical SMILES
                unique_smiles.add(final_smiles)
                unique_count = len(unique_smiles)
                writer.add_row("episode_smiles", final_smiles, episodes)
                writer.add_row("episode_unique", unique_count, episodes)

                episodes += 1
                env.initialize()
            
            pbar.update(1)

        losses = agent.update_parameters(hyp.gamma)
        agent.clear_buffer()

finally:
    writer.close()
    pbar.close()
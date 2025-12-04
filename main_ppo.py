from rdkit import Chem # no idea but it has to be the first to import

import math
import numpy as np
import torch
from tqdm import tqdm
from datetime import datetime

from utils import CSVWriter, get_fingerprint
from environment import QEDRewardMolecule
from agent_ppo import PPOAgent
import hyp


# Initialize the environment
environment = QEDRewardMolecule(
    discount_factor=hyp.discount_factor,
    atom_types=set(hyp.atom_types),
    init_mol=hyp.start_molecule,
    allow_removal=hyp.allow_removal,
    allow_no_modification=hyp.allow_no_modification,
    allow_bonds_between_rings=hyp.allow_bonds_between_rings,
    allowed_ring_sizes=set(hyp.allowed_ring_sizes),
    max_steps=hyp.max_steps_per_episode,
)
environment.initialize()


# Initialize the agent
agent = PPOAgent(
    state_dim=hyp.fingerprint_length,
    action_dim=hyp.fingerprint_length,
    t_dep=True,
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    generate_action_space=environment.get_valid_actions
)


# Initialize the writer
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
TB_LOG_PATH = f"./Results/runs/{TIMESTAMP}"
writer = CSVWriter(TB_LOG_PATH)


# Initialize the variables in the main loop``
episodes = 0
unique_smiles = set()

# Main loop
try:
    for it in tqdm(range(hyp.ppo_iterations)):
        
        environment.initialize()

        for t in range(hyp.ppo_rollout_steps):
            steps_left = hyp.max_steps_per_episode - environment.num_steps_taken
            state = get_fingerprint(environment.state, hyp.fingerprint_length, hyp.fingerprint_radius)
            valid_actions = list(environment.get_valid_actions())
            action_space = [get_fingerprint(act, hyp.fingerprint_length, hyp.fingerprint_radius) for act in valid_actions]
            action_space = np.array(action_space)

            with torch.no_grad():
                a, log_prob, _ = agent.select_action(state, action_space, steps_left)
                a, log_prob = int(a.item()), float(log_prob.item())
                value = agent.get_value(state, steps_left)
                value = float(value.item())
            
            action = valid_actions[a]
            result = environment.step(action)

            agent.store_rollout_step(environment.state, action, log_prob, result.reward, value, result.terminated, t)

            if result.terminated:
                final_reward = result.reward
                writer.add_row("episode_reward", final_reward, episodes)

                final_smiles = Chem.MolToSmiles(Chem.MolFromSmiles(action)) # convert to canonical SMILES
                unique_smiles.add(final_smiles)
                unique_count = len(unique_smiles)
                writer.add_row("episode_smiles", final_smiles, episodes)
                writer.add_row("episode_unique", unique_count, episodes)

                episodes += 1
                environment.initialize()
        
        losses = agent.update_parameters(hyp.gamma)
        agent.clear_buffer()

finally:
    writer.close()
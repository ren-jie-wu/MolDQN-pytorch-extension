from rdkit import Chem

import os
import json
import random
from datetime import datetime
from tqdm import tqdm

from environment import QED_SA_RewardMolecule
from utils import CSVWriter
import hyp

# init env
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

# writer
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_PATH = f"./Results/runs/{TIMESTAMP}"
writer = CSVWriter(LOG_PATH)

# Save the hyperparameters
with open(os.path.join(LOG_PATH, "hyp.json"), "w") as f:
    json.dump(hyp.HYPERPARAMETERS, f, indent=2, sort_keys=True)

# Initial molecule score
discounted_reward = env._reward()
initial_reward = discounted_reward * env.discount_factor ** (env.num_steps_taken - env.max_steps)
print(f"Initial reward: {initial_reward}")

episodes = 0
unique_smiles = set()

total_steps = hyp.iterations

try:
    for step in tqdm(range(total_steps)):

        valid_actions = list(env.get_valid_actions())
        action = random.choice(valid_actions)

        result = env.step(action)

        if result.terminated:
            final_reward = result.reward
            writer.add_row("episode_reward", final_reward, episodes)

            final_smiles = Chem.MolToSmiles(Chem.MolFromSmiles(action))
            unique_smiles.add(final_smiles)
            writer.add_row("episode_smiles", final_smiles, episodes)
            writer.add_row("episode_unique", len(unique_smiles), episodes)

            episodes += 1
            env.initialize()

finally:
    writer.close()

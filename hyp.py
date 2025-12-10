import os

def getenv_int(name, default):
    val = os.getenv(name)
    return int(val) if val is not None else default

def getenv_float(name, default):
    val = os.getenv(name)
    return float(val) if val is not None else default

# common
start_molecule = "CC(=O)OC1=CC=CC=C1C(=O)O"
atom_types = ["C", "O", "N"]
allow_removal = True
allow_no_modification = True
allow_bonds_between_rings = False
allowed_ring_sizes = [3, 4, 5, 6]
fingerprint_radius = 3
fingerprint_length = 2048
discount_factor = 0.9
max_steps_per_episode = 8
alpha = 0.75
gamma = 1 # deprecated

iterations = getenv_int("ITERATIONS", 5000)
batch_size = getenv_int("BATCH_SIZE", 64)


# DQN
epsilon_start = 1.0
epsilon_end = 0.05
epsilon_decay = 400
replay_buffer_size = 5000
polyak = 0.99

optimizer = "Adam"
learning_rate = 1e-4
update_interval = 5
num_updates_per_it = 1


# PPO
ppo_value_coef = 0.5
ppo_entropy_coef = 0.01
ppo_clip_eps = 0.2

ppo_optimizer = "Adam"
ppo_learning_rate = getenv_float("PPO_LEARNING_RATE", learning_rate) # same learning rate as DQN
ppo_episodes_per_rollout = getenv_int("PPO_EPISODES_PER_ROLLOUT", 25)
ppo_rollout_steps = ppo_episodes_per_rollout * max_steps_per_episode # 200
ppo_iterations = iterations // ppo_rollout_steps # 25
ppo_epochs = getenv_int("PPO_EPOCHS", 4)
ppo_batch_size = batch_size # same batch size as DQN


HYPERPARAMETERS = {
    "start_molecule": start_molecule,
    "atom_types": atom_types,
    "allow_removal": allow_removal,
    "allow_no_modification": allow_no_modification,
    "allow_bonds_between_rings": allow_bonds_between_rings,
    "allowed_ring_sizes": allowed_ring_sizes,
    "fingerprint_radius": fingerprint_radius,
    "fingerprint_length": fingerprint_length,
    "discount_factor": discount_factor,
    "max_steps_per_episode": max_steps_per_episode,
    "alpha": alpha,
    "gamma": gamma,
    "iterations": iterations,
    "batch_size": batch_size,
    "epsilon_start": epsilon_start,
    "epsilon_end": epsilon_end,
    "epsilon_decay": epsilon_decay,
    "replay_buffer_size": replay_buffer_size,
    "polyak": polyak,
    "optimizer": optimizer,
    "learning_rate": learning_rate,
    "update_interval": update_interval,
    "num_updates_per_it": num_updates_per_it,
    "ppo_value_coef": ppo_value_coef,
    "ppo_entropy_coef": ppo_entropy_coef,
    "ppo_clip_eps": ppo_clip_eps,
    "ppo_optimizer": ppo_optimizer,
    "ppo_learning_rate": ppo_learning_rate,
    "ppo_episodes_per_rollout": ppo_episodes_per_rollout,
    "ppo_rollout_steps": ppo_rollout_steps,
    "ppo_iterations": ppo_iterations,
    "ppo_epochs": ppo_epochs,
    "ppo_batch_size": ppo_batch_size,
}
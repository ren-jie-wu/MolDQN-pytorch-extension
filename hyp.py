# common
start_molecule = "CC(=O)OC1=CC=CC=C1C(=O)O" # asprin
atom_types = ["C", "O", "N", "S"]
allow_removal = True
allow_no_modification = True
allow_bonds_between_rings = False
allowed_ring_sizes = [3, 4, 5, 6]
fingerprint_radius = 3
fingerprint_length = 2048
discount_factor = 0.9
max_steps_per_episode = 8

gamma = 1.0 # deprecated


# DQN
epsilon_start = 1.0
epsilon_end = 0.05
epsilon_decay = 400
replay_buffer_size = 5000
polyak = 0.99

optimizer = "Adam"
learning_rate = 1e-4
iterations = 2000
update_interval = 5
num_updates_per_it = 1
batch_size = 64


# PPO
ppo_value_coef = 0.5
ppo_entropy_coef = 0.01
ppo_clip_eps = 0.2

ppo_optimizer = "Adam"
ppo_learning_rate = learning_rate # same learning rate as DQN
ppo_rollout_steps = 400
ppo_iterations = iterations // ppo_rollout_steps # same number of steps as DQN
ppo_epochs = num_updates_per_it // update_interval * ppo_rollout_steps # same average parameter update frequency as DQN
ppo_batch_size = batch_size # same batch size as DQN

# common
start_molecule = None
atom_types = ["C", "O", "N"]
allow_removal = True
allow_no_modification = True
allow_bonds_between_rings = False
allowed_ring_sizes = [3, 4, 5, 6]
fingerprint_radius = 3
fingerprint_length = 2048
discount_factor = 0.9

optimizer = "Adam"
iterations = 2000
max_steps_per_episode = 10
batch_size = 64
update_interval = 5
num_updates_per_it = 1
learning_rate = 1e-4
gamma = 1.0 # 0.95


# DQN
epsilon_start = 1.0
epsilon_end = 0.01
epsilon_decay = 400
replay_buffer_size = 1000
polyak = 0.995


# PPO
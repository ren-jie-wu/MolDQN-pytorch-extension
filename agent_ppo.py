import torch
import torch.nn as nn
import torch.optim as opt
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np

from model import MolPolicyNet, MolValueNet
from environment import QEDRewardMolecule
import hyp
from utils import get_fingerprint

optimizer = hyp.ppo_optimizer
lr = hyp.ppo_learning_rate
epochs = hyp.ppo_epochs
ppo_value_coef = hyp.ppo_value_coef
ppo_entropy_coef = hyp.ppo_entropy_coef
rollout_steps = hyp.ppo_rollout_steps
batch_size = hyp.ppo_batch_size
clip_eps = hyp.ppo_clip_eps
fingerprint_length = hyp.fingerprint_length
fingerprint_radius = hyp.fingerprint_radius


class RolloutBuffer:
    def __init__(self, buffer_size, batch_size):
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.clear()
    
    def store(self, state, action, log_prob, reward, value, done, t):
        if self.load >= self.buffer_size:
            print("[WARNING] Storage buffer is full but will still store the new data. Check if there is any logical error.")
        self.load += 1
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.ts.append(t)
    
    def calculate_stats(self, gamma):
        returns = np.zeros_like(self.rewards)
        G = 0.0
        for t in reversed(range(len(self.rewards))):
            if self.dones[t]:
                G = 0.0
            G = self.rewards[t] + gamma * G
            returns[t] = G
        advantages = returns - self.values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        self.returns = returns.tolist()
        self.advantages = advantages.tolist()
    
    def shuffle(self):
        indices = np.random.permutation(self.load)
        self.states = [self.states[i] for i in indices]
        self.actions = [self.actions[i] for i in indices]
        self.log_probs = [self.log_probs[i] for i in indices]
        self.rewards = [self.rewards[i] for i in indices]
        self.values = [self.values[i] for i in indices]
        self.dones = [self.dones[i] for i in indices]
        self.ts = [self.ts[i] for i in indices]
        if self.returns is not None:
            self.returns = [self.returns[i] for i in indices]
        if self.advantages is not None:
            self.advantages = [self.advantages[i] for i in indices]
    
    def generate_batches(self, device):
        for i in range(0, self.load, self.batch_size):
            states = torch.FloatTensor(np.stack(self.states[i:i+self.batch_size], dim=0)).to(device)
            actions = torch.FloatTensor(np.stack(self.actions[i:i+self.batch_size], dim=0)).to(device)
            log_probs = torch.FloatTensor(np.stack(self.log_probs[i:i+self.batch_size], dim=0)).to(device)
            rewards = torch.FloatTensor(np.stack(self.rewards[i:i+self.batch_size], dim=0)).to(device)
            values = torch.FloatTensor(np.stack(self.values[i:i+self.batch_size], dim=0)).to(device)
            dones = torch.FloatTensor(np.stack(self.dones[i:i+self.batch_size], dim=0)).to(device)
            ts = torch.FloatTensor(np.stack(self.ts[i:i+self.batch_size], dim=0)).to(device)
            returns = torch.FloatTensor(np.stack(self.returns[i:i+self.batch_size], dim=0)).to(device) if self.returns is not None else None
            advantages = torch.FloatTensor(np.stack(self.advantages[i:i+self.batch_size], dim=0)).to(device) if self.advantages is not None else None
            yield states, actions, log_probs, rewards, values, dones, ts, returns, advantages

    def __len__(self):
        return self.load
    
    def clear(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.ts = []
        self.returns = None
        self.advantages = None
        self.load = 0


class PPOAgent:
    """
    Agent class for the PPO.
    """
    def __init__(self, state_dim, action_dim, t_dep=True, device="cpu", generate_action_space=None):
        """
        Initialize the agent's two networks, rollout buffer, and optimizer.

        Args:
            state_dim: The dimension of the state.
            action_dim: The dimension of the action.
            t_dep: Whether the network output is dependent on current time step.
            device: The device to use.
        """
        self.device = device
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.t_dep = t_dep

        self.policy_net, self.value_net = (
            MolPolicyNet(state_dim+action_dim+int(t_dep), 1).to(self.device),
            MolValueNet(state_dim+int(t_dep), 1).to(self.device),
        )
        self.optimizer = getattr(opt, optimizer)(
            list(self.policy_net.parameters()) + list(self.value_net.parameters()),
            lr=lr
        )
        self.buffer = RolloutBuffer(rollout_steps, batch_size)
    
    def select_action(self, state, action_space, t=None):
        """
        Select an action from the action space based on the state and the time step.
        
        Args:
            state: The current state of the molecule.
            action_space: The action space of the molecule.
            t: The time step.
        
        Returns:
            action_idx: The index of the action in the action space.
            log_prob: The log probability of the action.
            dist: The distribution of actions.
        """
        state = torch.FloatTensor(state).to(self.device)
        if t is not None:
            t = torch.FloatTensor([t]).to(self.device)
        
        action_space = torch.FloatTensor(action_space).to(self.device) # (a_size, batch, dim)
        a_size = action_space.shape[0]
        state_rep = state.unsqueeze(0).expand(a_size, -1) if state.dim() == 1 else state.unsqueeze(0).expand(a_size, -1, -1)
        if t is not None:
            t_rep = t.unsqueeze(0).expand(a_size, -1) if t.dim() == 1 else t.unsqueeze(0).expand(a_size, -1, -1)
            x = torch.cat([state_rep, action_space, t_rep], dim=-1)
        else:
            x = torch.cat([state_rep, action_space], dim=-1)

        logits = self.policy_net(x).squeeze(-1)
        probs = F.softmax(logits, dim=0)
        dist = Categorical(probs)
        action_idx = dist.sample()
        log_prob = dist.log_prob(action_idx)

        return action_idx.cpu(), log_prob.cpu(), dist
    
    def get_value(self, state, t=None):
        """
        Get the value of the state and the time step.

        Args:
            state: The current state of the molecule.
            t: The time step.
        
        Returns:
            value: The value of the state and the time step.
        """
        state = torch.FloatTensor(state).to(self.device)
        t = torch.FloatTensor([t]).to(self.device) if t is not None else None
        x = torch.cat([state, t], dim=-1) if t is not None else state
        value = self.value_net(x).squeeze(-1)
        return value.cpu()
    
    def store_rollout_step(self, state, action, log_prob, reward, value, done, t=None):
        """
        Store a rollout step in the buffer.
        """
        self.buffer.store(state, action, log_prob, reward, value, done, t)

    def update_parameters(self, gamma):
        """
        Update the parameters of the agent.
        """
        if len(self.buffer) == 0:
            return []

        self.buffer.calculate_stats(gamma)

        losses = []
        for epoch in range(epochs):
            policy_losses = []
            value_losses = []
            entropies = []

            self.buffer.shuffle()
            for batch in self.buffer.generate_batches(self.device):

                states, actions, old_log_probs, rewards, values, dones, ts, returns, advantages = batch
                value_pred = self.get_value(states, ts)

                valid_smiles_lists = [list(self.generate_action_space(state)) for state in states] # list of smiles lists
                a_size = max(len(smiles_list) for smiles_list in valid_smiles_lists)
                action_spaces = [[get_fingerprint(act, fingerprint_length, fingerprint_radius) for act in smiles_list] + 
                                 [np.zeros(fingerprint_length)] * (a_size - len(smiles_list)) for smiles_list in valid_smiles_lists] # batch, a_size, dim
                action_spaces = np.array(action_spaces).transpose(1, 0, 2) # a_size, batch, dim
                _, new_log_probs, dist = self.select_action(states, action_spaces, ts)
                
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1-clip_eps, 1+clip_eps) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = F.mse_loss(value_pred, returns)

                entropy = dist.entropy().mean()
                
                policy_losses.append(policy_loss)
                value_losses.append(value_loss)
                entropies.append(entropy)
                
            loss = (
                torch.stack(policy_losses).mean() +
                ppo_value_coef * torch.stack(value_losses).mean() -
                ppo_entropy_coef * torch.stack(entropies).mean()
            )

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            losses.append(loss.item())

        return losses
        
    def clear_buffer(self):
        self.buffer.clear()

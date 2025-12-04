import torch
import torch.nn as nn
import torch.optim as opt
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np

from model import MolPolicyNet, MolValueNet
import hyp

optimizer = hyp.ppo_optimizer
lr = hyp.ppo_learning_rate
epochs = int(hyp.ppo_epochs)
ppo_value_coef = hyp.ppo_value_coef
ppo_entropy_coef = hyp.ppo_entropy_coef
rollout_steps = hyp.ppo_rollout_steps
batch_size = hyp.ppo_batch_size
clip_eps = hyp.ppo_clip_eps


class RolloutBuffer:
    """
    每一步存：
      - state: np.array, shape (F,)
      - action_space: np.array, shape (N_i, F)
      - action_idx: int
      - log_prob: float
      - reward: float
      - value: float
      - done: bool
      - t: float (steps_left)
    """
    def __init__(self, buffer_size, batch_size):
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.clear()
    
    def store(self, state, action_space, action_idx, log_prob, reward, value, done, t):
        """
        state: np.array (F,)
        action_space: np.array (N_i, F)
        action_idx: int
        log_prob, reward, value: float
        done: bool
        t: float (steps_left)
        """
        if self.load >= self.buffer_size:
            print("[WARNING] Storage buffer is full but will still store the new data. "
                  "Check if there is any logical error.")
        self.load += 1
        self.states.append(np.array(state, copy=True))
        self.action_spaces.append(np.array(action_space, copy=True))
        self.action_indices.append(int(action_idx))
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.dones.append(bool(done))
        self.ts.append(float(t))
    
    def calculate_stats(self, gamma):
        """
        计算每个时间步的 return 和 advantage (A = R - V)，并做标准化。
        """
        rewards = np.array(self.rewards, dtype=np.float32)
        values = np.array(self.values, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.bool_)

        returns = np.zeros_like(rewards, dtype=np.float32)
        G = 0.0
        for t in reversed(range(len(rewards))):
            if dones[t]:
                G = 0.0
            G = rewards[t] + gamma * G
            returns[t] = G

        advantages = returns - values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        self.returns = returns.tolist()
        self.advantages = advantages.tolist()
    
    def shuffle(self):
        indices = np.random.permutation(self.load)
        self.states = [self.states[i] for i in indices]
        self.action_spaces = [self.action_spaces[i] for i in indices]
        self.action_indices = [self.action_indices[i] for i in indices]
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
        """
        这里只把 batch 的标量和 state 拼好；
        action_spaces 因为长度不等，不 stack，直接以 list 形式返回。
        """
        for start in range(0, self.load, self.batch_size):
            end = min(start + self.batch_size, self.load)
            idxs = list(range(start, end))

            states = torch.FloatTensor(
                np.stack([self.states[i] for i in idxs], axis=0)
            ).to(device)  # (B, F)

            actions = torch.LongTensor(
                [self.action_indices[i] for i in idxs]
            ).to(device)  # (B,)

            log_probs = torch.FloatTensor(
                [self.log_probs[i] for i in idxs]
            ).to(device)  # (B,)

            rewards = torch.FloatTensor(
                [self.rewards[i] for i in idxs]
            ).to(device)

            values = torch.FloatTensor(
                [self.values[i] for i in idxs]
            ).to(device)

            dones = torch.FloatTensor(
                [self.dones[i] for i in idxs]
            ).to(device)

            ts = torch.FloatTensor(
                [self.ts[i] for i in idxs]
            ).to(device)  # (B,)

            returns = torch.FloatTensor(
                [self.returns[i] for i in idxs]
            ).to(device) if self.returns is not None else None

            advantages = torch.FloatTensor(
                [self.advantages[i] for i in idxs]
            ).to(device) if self.advantages is not None else None

            action_spaces_batch = [self.action_spaces[i] for i in idxs]  # list of (N_i, F)

            yield states, action_spaces_batch, actions, log_probs, rewards, values, dones, ts, returns, advantages

    def __len__(self):
        return self.load
    
    def clear(self):
        self.states = []
        self.action_spaces = []
        self.action_indices = []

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
    policy_net: f([fp(s), fp(s'), t]) -> logit
    value_net : g([fp(s), t])        -> V(s)
    """
    def __init__(self, state_dim, action_dim=None, t_dep=True, device="cpu", generate_action_space=None):
        """
        Args:
            state_dim: fingerprint dim F
            action_dim: not used (for API compatibility)
            t_dep: whether to use time step
            device: "cpu" or "cuda"
        """
        self.device = device
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.t_dep = t_dep

        # input dims
        policy_input_dim = state_dim * 2 + (1 if t_dep else 0)
        value_input_dim = state_dim + (1 if t_dep else 0)

        self.policy_net = MolPolicyNet(policy_input_dim, 1).to(self.device)
        self.value_net = MolValueNet(value_input_dim, 1).to(self.device)

        self.optimizer = getattr(opt, optimizer)(
            list(self.policy_net.parameters()) + list(self.value_net.parameters()),
            lr=lr
        )
        self.buffer = RolloutBuffer(rollout_steps, batch_size)

    # --------- helper: batched policy forward with padding ---------
    def _policy_logits_batch(self, states, action_spaces_padded, ts, mask):
        """
        states: (B, F)
        action_spaces_padded: (B, A_max, F)
        ts: (B,) or (B,1)
        mask: (B, A_max) bool, True for valid actions, False for padded
        return: logits: (B, A_max) with padded positions masked to large negative
        """
        B, A_max, F = action_spaces_padded.shape
        if ts.dim() == 1:
            ts = ts.unsqueeze(1)                 # (B,1)

        states_rep = states.unsqueeze(1).expand(B, A_max, -1)       # (B, A_max, F)
        if self.t_dep:
            ts_rep = ts.unsqueeze(1).expand(B, A_max, -1)           # (B, A_max, 1)
            x = torch.cat([states_rep, action_spaces_padded, ts_rep], dim=-1)  # (B, A_max, 2F+1)
        else:
            x = torch.cat([states_rep, action_spaces_padded], dim=-1)          # (B, A_max, 2F)

        x_flat = x.reshape(B * A_max, -1)
        logits_flat = self.policy_net(x_flat).squeeze(-1)                         # (B*A_max,)
        logits = logits_flat.view(B, A_max)                                       # (B, A_max)

        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)  # padded actions -> -inf
        return logits

    # --------- rollout 阶段接口（单个样本，不需要梯度） ---------
    def select_action(self, state, action_space, t=None):
        """
        state: np.array (F,)
        action_space: np.array (N, F)
        t: steps_left
        返回: action_idx (int), log_prob (float)
        """
        if t is None:
            t = 0.0

        state_t = torch.FloatTensor(state).to(self.device).unsqueeze(0)          # (1, F)
        actions_t = torch.FloatTensor(action_space).to(self.device).unsqueeze(0) # (1, N, F)
        ts_t = torch.FloatTensor([t]).to(self.device)                            # (1,)
        mask = torch.ones(1, actions_t.shape[1], dtype=torch.bool, device=self.device)

        with torch.no_grad():
            logits = self._policy_logits_batch(state_t, actions_t, ts_t, mask)   # (1, N)
            probs = F.softmax(logits, dim=-1)                                    # (1, N)
            dist = Categorical(probs=probs)
            action_idx = dist.sample()[0]                                       # scalar
            log_prob = dist.log_prob(action_idx)[0]

        return int(action_idx.item()), float(log_prob.item())
    
    def get_value(self, state, t=None):
        """
        state: np.array (F,)
        t: steps_left
        返回: scalar value (float)
        """
        if t is None:
            t = 0.0
        state_t = torch.FloatTensor(state).to(self.device)
        t_t = torch.FloatTensor([t]).to(self.device) if self.t_dep else None
        if self.t_dep:
            x = torch.cat([state_t, t_t], dim=-1)   # (F+1,)
        else:
            x = state_t
        with torch.no_grad():
            value = self.value_net(x).squeeze(-1)
        return float(value.item())
    
    def store_rollout_step(self, state, action_space, action_idx, log_prob, reward, value, done, t=None):
        """
        state: np.array (F,)
        action_space: np.array (N, F)
        action_idx: int
        """
        if t is None:
            t = 0.0
        self.buffer.store(state, action_space, action_idx, log_prob, reward, value, done, t)

    # --------- update（这里用 batch + padding） ---------
    def update_parameters(self, gamma):
        """
        用当前 buffer 的数据做一次 PPO 更新。
        gamma: 折扣因子（你可以传 hyp.gamma）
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
                (
                    states,                  # (B, F)
                    action_spaces_batch,    # list of length B, each (N_i, F)
                    actions,                # (B,)
                    old_log_probs,          # (B,)
                    rewards, values, dones, # 这些其实 update 里不用
                    ts,                     # (B,)
                    returns,                # (B,)
                    advantages,             # (B,)
                ) = batch

                B = states.size(0)
                # 1. value 前向（batched）
                if self.t_dep:
                    ts_value = ts.unsqueeze(1)             # (B,1)
                    v_input = torch.cat([states, ts_value], dim=1)  # (B, F+1)
                else:
                    v_input = states
                value_pred = self.value_net(v_input).squeeze(-1)    # (B,)

                # 2. 为每个样本 padding action_space
                A_max = max(space.shape[0] for space in action_spaces_batch)
                F_dim = self.state_dim
                action_spaces_padded = torch.zeros(B, A_max, F_dim, device=self.device)
                mask = torch.zeros(B, A_max, dtype=torch.bool, device=self.device)

                for i, space_np in enumerate(action_spaces_batch):
                    n_i = space_np.shape[0]
                    action_spaces_padded[i, :n_i, :] = torch.from_numpy(space_np).to(self.device)
                    mask[i, :n_i] = True

                # 3. policy 前向（batched）
                logits = self._policy_logits_batch(states, action_spaces_padded, ts, mask)  # (B, A_max)
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(actions)             # (B,)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_log_probs - old_log_probs)   # (B,)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = F.mse_loss(value_pred, returns)

                policy_losses.append(policy_loss)
                value_losses.append(value_loss)
                entropies.append(entropy)
                
            loss = (
                torch.stack(policy_losses).mean()
                + ppo_value_coef * torch.stack(value_losses).mean()
                - ppo_entropy_coef * torch.stack(entropies).mean()
            )

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            losses.append(loss.item())

        return losses
        
    def clear_buffer(self):
        self.buffer.clear()

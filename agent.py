import torch
import torch.nn as nn
import numpy as np
import torch.optim as opt
from baselines.deepq import replay_buffer

from model import MolDQN
import hyp

REPLAY_BUFFER_CAPACITY = hyp.replay_buffer_size
optimizer = hyp.optimizer
lr = hyp.learning_rate
fingerprint_length = hyp.fingerprint_length


class Agent(object):
    """
    Agent class for the DQN.
    """
    def __init__(self, input_length, output_length, device):
        """
        Initialize the agent's two networks, replay buffer, and optimizer.
        """
        self.device = device
        self.dqn, self.target_dqn = (
            MolDQN(input_length, output_length).to(self.device),
            MolDQN(input_length, output_length).to(self.device),
        )
        for p in self.target_dqn.parameters():
            p.requires_grad = False
        self.replay_buffer = replay_buffer.ReplayBuffer(REPLAY_BUFFER_CAPACITY)
        self.optimizer = getattr(opt, optimizer)(
            self.dqn.parameters(), lr=lr
        )

    def get_action(self, observations, epsilon):
        """
        Get the action from the agent by epsilon-greedy policy.
        Args:
            observations: The observations of the agent; passed in the main Q-network to find the action with the highest Q-value.
            epsilon: The epsilon value for the epsilon-greedy policy.
        Returns:
            action: The action from the agent (index of the action in the action space).
        """
        if np.random.uniform() < epsilon:
            action = np.random.randint(0, observations.shape[0])
        else:
            q_value = self.dqn.forward(observations.to(self.device)).cpu()
            action = torch.argmax(q_value).numpy()

        return action

    def update_params(self, batch_size, gamma, polyak):
        """
        Update the parameters of main Q-network and target network in the agent with a sampleed batch from the replay buffer.
        Args:
            batch_size: The number of transitions to sample from the replay buffer.
            gamma: The discount factor.
            polyak: The polyak value for the target network update.
        Returns:
            q_loss: The loss of the Q-network.
        """
        # sample batch of transitions
        states, _, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        q_t = torch.zeros(batch_size, 1, requires_grad=False)
        v_tp1 = torch.zeros(batch_size, 1, requires_grad=False)
        for i in range(batch_size):
            state = (
                torch.FloatTensor(states[i])
                .reshape(-1, fingerprint_length + 1)
                .to(self.device)
            )
            q_t[i] = self.dqn(state)

            next_state = (
                torch.FloatTensor(next_states[i])
                .reshape(-1, fingerprint_length + 1)
                .to(self.device)
            )
            v_tp1[i] = torch.max(self.target_dqn(next_state))

        rewards = torch.FloatTensor(rewards).reshape(q_t.shape).to(self.device)
        q_t = q_t.to(self.device)
        v_tp1 = v_tp1.to(self.device)
        dones = torch.FloatTensor(dones).reshape(q_t.shape).to(self.device)

        # get q values
        q_tp1_masked = (1 - dones) * v_tp1
        q_t_target = rewards + gamma * q_tp1_masked
        td_error = q_t - q_t_target

        # calculate the loss
        q_loss = torch.where(
            torch.abs(td_error) < 1.0,
            0.5 * td_error * td_error,
            1.0 * (torch.abs(td_error) - 0.5),
        )
        q_loss = q_loss.mean()

        # backpropagate
        self.optimizer.zero_grad()
        q_loss.backward()
        self.optimizer.step()

        # update the target network by polyak averaging; similar effect as update every 1/(1-polyak) steps
        with torch.no_grad():
            for p, p_targ in zip(self.dqn.parameters(), self.target_dqn.parameters()):
                p_targ.data.mul_(polyak)
                p_targ.data.add_((1 - polyak) * p.data)

        return q_loss

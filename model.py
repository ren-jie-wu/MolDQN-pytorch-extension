import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """
    MLP-based model.
    """
    def __init__(self, input_length, output_length, hidden_layers):
        super(MLP, self).__init__()
        self.module_list = nn.ModuleList()
        self.module_list.append(nn.Linear(input_length, hidden_layers[0]))
        self.module_list.append(nn.ReLU())
        for i in range(len(hidden_layers)-1):
            self.module_list.append(nn.Linear(hidden_layers[i], hidden_layers[i+1]))
            self.module_list.append(nn.ReLU())
        self.module_list.append(nn.Linear(hidden_layers[-1], output_length))

    def forward(self, x):
        for module in self.module_list:
            x = module(x)
        return x


class MolDQN(MLP):
    """
    MLP-based model for DQN.
    """
    def __init__(self, input_length, output_length):
        super(MolDQN, self).__init__(input_length, output_length, [1024, 512, 128, 32])


class MolPolicyNet(MLP):
    """
    MLP-based model for policy network. To compare the two methods, we use the same model architecture.
    """
    def __init__(self, input_length, output_length):
        super(MolPolicyNet, self).__init__(input_length, output_length, [1024, 512, 128, 32])


class MolValueNet(MLP):
    """
    MLP-based model for value network. To compare the two methods, we use the same model architecture.
    """
    def __init__(self, input_length, output_length):
        super(MolValueNet, self).__init__(input_length, output_length, [1024, 512, 128, 32])
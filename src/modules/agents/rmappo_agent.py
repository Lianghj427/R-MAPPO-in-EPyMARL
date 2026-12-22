import torch.nn as nn
import torch.nn.functional as F


class RMAPPOAgent(nn.Module):
    def __init__(self, input_shape, args):
        super(RMAPPOAgent, self).__init__()
        self.args = args
        self.input_shape = input_shape

        self._use_orthogonal = getattr(args, "use_orthogonal", True)
        self._use_layer_norm = getattr(args, "use_layer_norm", True)
        self._use_feature_normalization = getattr(args, "use_feature_normalization", True)
        self._layer_N = getattr(args, "layer_N", 1)

        if self._use_feature_normalization:
            self.feature_norm = nn.LayerNorm(input_shape)

        self.fc1 = nn.Linear(input_shape, args.rnn_hidden_dim)
        if self._use_layer_norm:
            self.fc1_norm = nn.LayerNorm(args.rnn_hidden_dim)

        if self._layer_N > 0:
            self.mlp_layers = nn.ModuleList()
            for _ in range(self._layer_N):
                self.mlp_layers.append(nn.Linear(args.rnn_hidden_dim, args.rnn_hidden_dim))
                if self._use_layer_norm:
                    self.mlp_layers.append(nn.LayerNorm(args.rnn_hidden_dim))

        self.rnn = nn.GRUCell(args.rnn_hidden_dim, args.rnn_hidden_dim)

        if self._use_layer_norm:
            self.rnn_norm = nn.LayerNorm(args.rnn_hidden_dim)

        self.action_fc1 = nn.Linear(args.rnn_hidden_dim, args.rnn_hidden_dim)
        self.action_fc2 = nn.Linear(args.rnn_hidden_dim, args.n_actions)

        if self._use_orthogonal:
            self._orthogonal_init()

    def _orthogonal_init(self):
        gain_relu = nn.init.calculate_gain("relu")

        nn.init.orthogonal_(self.fc1.weight, gain=gain_relu)
        nn.init.constant_(self.fc1.bias, 0)

        for i in range(self._layer_N):
            idx = i * 2 if self._use_layer_norm else i
            nn.init.orthogonal_(self.mlp_layers[idx].weight, gain=gain_relu)
            nn.init.constant_(self.mlp_layers[idx].bias, 0)

        for name, param in self.rnn.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0)
            elif "weight" in name:
                nn.init.orthogonal_(param, gain=1.0)

        nn.init.orthogonal_(self.action_fc1.weight, gain=gain_relu)
        nn.init.constant_(self.action_fc1.bias, 0)

        # Small output gain initializes a near-uniform policy.
        _gain = getattr(self.args, "gain", 0.01)
        nn.init.orthogonal_(self.action_fc2.weight, gain=_gain)
        nn.init.constant_(self.action_fc2.bias, 0)

    def init_hidden(self):
        return self.fc1.weight.new(1, self.args.rnn_hidden_dim).zero_()

    def forward(self, inputs, hidden_state, alive_agent):
        """Return logits [B*A, n_actions] and updated hidden states [B, A, hidden_dim]."""
        inputs = inputs.view(-1, self.args.n_agents, self.input_shape)
        b, a, e = inputs.size()
        inputs = inputs.reshape(-1, e)

        if self._use_feature_normalization:
            x = self.feature_norm(inputs)
        else:
            x = inputs

        x = F.relu(self.fc1(x), inplace=True)
        if self._use_layer_norm:
            x = self.fc1_norm(x)

        for i in range(self._layer_N):
            idx = i * 2 if self._use_layer_norm else i
            x = F.relu(self.mlp_layers[idx](x), inplace=True)
            if self._use_layer_norm:
                x = self.mlp_layers[idx + 1](x)

        alive_flat = alive_agent.reshape(-1, 1).float()
        h_in = hidden_state.reshape(-1, self.args.rnn_hidden_dim)
        # Reset hidden state for inactive agents.
        h_in = h_in * alive_flat
        hh = self.rnn(x, h_in)

        if self._use_layer_norm:
            hh = self.rnn_norm(hh)

        act_h = F.relu(self.action_fc1(hh), inplace=True)
        q = self.action_fc2(act_h)

        return q.view(b * a, -1), hh.view(b, a, -1)

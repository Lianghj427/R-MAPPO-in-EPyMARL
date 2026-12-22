import torch as th
import torch.nn as nn
import torch.nn.functional as F


class RCentralVCritic(nn.Module):
    def __init__(self, scheme, args):
        super(RCentralVCritic, self).__init__()

        self.args = args
        self.n_actions = args.n_actions
        self.n_agents = args.n_agents

        input_shape = self._get_input_shape(scheme)
        self.output_type = "v"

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

        if args.critic_rnn:
            self.rnn = nn.GRUCell(args.rnn_hidden_dim, args.rnn_hidden_dim)
            if self._use_layer_norm:
                self.rnn_norm = nn.LayerNorm(args.rnn_hidden_dim)
        else:
            self.fc2 = nn.Linear(args.rnn_hidden_dim, args.rnn_hidden_dim)
            if self._use_layer_norm:
                self.fc2_norm = nn.LayerNorm(args.rnn_hidden_dim)

        self.v_out = nn.Linear(args.rnn_hidden_dim, 1)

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

        if self.args.critic_rnn:
            for name, param in self.rnn.named_parameters():
                if "bias" in name:
                    nn.init.constant_(param, 0)
                elif "weight" in name:
                    nn.init.orthogonal_(param, gain=1.0)
        else:
            nn.init.orthogonal_(self.fc2.weight, gain=gain_relu)
            nn.init.constant_(self.fc2.bias, 0)

        nn.init.orthogonal_(self.v_out.weight, gain=1.0)
        nn.init.constant_(self.v_out.bias, 0)

    def init_hidden(self, batch_size):
        return self.fc1.weight.new(batch_size, self.n_agents, self.args.rnn_hidden_dim).zero_()

    def forward(self, batch, t=None, hidden_state=None, alive_agents=None):
        inputs, bs, max_t = self._build_inputs(batch, t=t)

        x = F.relu(self.fc1(inputs))
        if self._use_layer_norm:
            x = self.fc1_norm(x)

        for i in range(self._layer_N):
            idx = i * 2 if self._use_layer_norm else i
            x = F.relu(self.mlp_layers[idx](x))
            if self._use_layer_norm:
                x = self.mlp_layers[idx + 1](x)

        x = x.reshape(-1, self.args.rnn_hidden_dim)

        if self.args.critic_rnn:
            if hidden_state is not None:
                h_in = hidden_state.reshape(-1, self.args.rnn_hidden_dim)
                if alive_agents is not None:
                    h_in = h_in * alive_agents.reshape(-1, 1).float()
                h = self.rnn(x, h_in)
                if self._use_layer_norm:
                    h_feat = self.rnn_norm(h)
                else:
                    h_feat = h
                q = self.v_out(h_feat)
                q = q.reshape(bs, self.n_agents, 1)
                h = h.reshape(bs, self.n_agents, self.args.rnn_hidden_dim)
                return q, h
            else:
                h_in = x.new_zeros(x.shape[0], self.args.rnn_hidden_dim)
                h = self.rnn(x, h_in)
                if self._use_layer_norm:
                    h_feat = self.rnn_norm(h)
                else:
                    h_feat = h
                q = self.v_out(h_feat)
                q = q.reshape(bs, self.n_agents, 1)
                return q
        else:
            h = F.relu(self.fc2(x))
            if self._use_layer_norm:
                h_feat = self.fc2_norm(h)
            else:
                h_feat = h
            q = self.v_out(h_feat)
            q = q.reshape(bs, self.n_agents, 1)
            return q

    def forward_step(self, inputs, hidden_state, alive_agents=None):
        x = F.relu(self.fc1(inputs))

        for i in range(self._layer_N):
            idx = i * 2 if self._use_layer_norm else i
            x = F.relu(self.mlp_layers[idx](x))
            if self._use_layer_norm:
                x = self.mlp_layers[idx + 1](x)

        x = x.reshape(-1, self.args.rnn_hidden_dim)

        if self.args.critic_rnn:
            if hidden_state is not None:
                if alive_agents is not None:
                    hidden_state = hidden_state * alive_agents.float()
                h = self.rnn(x, hidden_state)
            else:
                h = x.new_zeros(x.shape[0], self.args.rnn_hidden_dim)
                h = self.rnn(x, h)

            if self._use_layer_norm:
                h_feat = self.rnn_norm(h)
            else:
                h_feat = h
            q = self.v_out(h_feat)
            return q, h
        else:
            h = F.relu(self.fc2(x))
            if self._use_layer_norm:
                h_feat = self.fc2_norm(h)
            else:
                h_feat = h
            q = self.v_out(h_feat)
            return q, None

    def _build_inputs(self, batch, t=None):
        bs = batch.batch_size
        max_t = batch.max_seq_length if t is None else 1
        ts = slice(None) if t is None else slice(t, t + 1)

        inputs = []
        inputs.append(
            batch["state"][:, ts].unsqueeze(2).repeat(1, 1, self.n_agents, 1)
        )

        if getattr(self.args, "critic_use_last_action", self.args.obs_last_action):
            if t == 0:
                inputs.append(th.zeros_like(batch["actions_onehot"][:, 0:1]))
            elif isinstance(t, int):
                inputs.append(batch["actions_onehot"][:, slice(t - 1, t)])
            else:
                last_actions = th.cat(
                    [
                        th.zeros_like(batch["actions_onehot"][:, 0:1]),
                        batch["actions_onehot"][:, :-1],
                    ],
                    dim=1,
                )
                inputs.append(last_actions)

        if getattr(self.args, "critic_use_agent_id", True):
            inputs.append(
                th.eye(self.n_agents, device=batch.device)
                .unsqueeze(0)
                .unsqueeze(0)
                .expand(bs, max_t, -1, -1)
            )
        inputs = th.cat(inputs, dim=-1)
        return inputs, bs, max_t

    def _get_input_shape(self, scheme):
        input_shape = scheme["state"]["vshape"]
        if getattr(self.args, "critic_use_last_action", self.args.obs_last_action):
            input_shape += scheme["actions_onehot"]["vshape"][0]
        if getattr(self.args, "critic_use_agent_id", True):
            input_shape += self.n_agents
        return input_shape

"""MoE-adapter cho khoi cuoi (LBR-MoE): moi task mot expert (Adapter AdaptFormer), router tuyen tinh theo token tren
LN(x), softmax tren cac expert. Nam hoan toan sau x' (dau vao MLP khoi cuoi), nen head_from_xprime van dung va mau x'
gia co the day qua router -> expert -> f."""
import torch
import torch.nn.functional as F
from torch import nn


class MoEAdapter(nn.Module):
    def __init__(self, expert_kwargs, d=768, temp=1.0):
        super().__init__()
        self.expert_kwargs = dict(expert_kwargs)
        self.experts = nn.ModuleList([self._make()])
        self.norm = nn.LayerNorm(d)
        self.rw = nn.ParameterList([nn.Parameter(torch.zeros(d))])
        self.rb = nn.ParameterList([nn.Parameter(torch.zeros(()))])
        self.temp = float(temp)
        self.route = None        # None hoac LongTensor (B,): route cung theo id expert (oracle task-id khi eval)
        self.gate = None         # None hoac Tensor (B, E): gate co dinh theo mau (route mem khi eval)
        self.cache = False       # True: luu x'_CLS (dau vao, detach) cua lan forward gan nhat vao self.cls
        self.cls = None

    def _make(self):
        from network.vision_transformer_adapter import Adapter
        return Adapter(**self.expert_kwargs)

    @property
    def n_experts(self):
        return len(self.experts)

    def add_expert(self, init="copy"):
        dev = self.rw[0].device
        e = self._make()
        if init == "copy":
            e.load_state_dict(self.experts[-1].state_dict())
        self.experts.append(e.to(dev).train(self.training))
        self.rw.append(nn.Parameter(torch.zeros_like(self.rw[0])))
        self.rb.append(nn.Parameter(torch.zeros_like(self.rb[0])))

    def router_params(self):
        return list(self.rw) + list(self.rb) + list(self.norm.parameters())

    def logits(self, x):
        W = torch.stack(list(self.rw))
        b = torch.stack(list(self.rb))
        return (self.norm(x) @ W.t() + b) / self.temp

    def gates(self, x):
        return torch.softmax(self.logits(x), dim=-1)

    def forward(self, x, add_residual=False, residual=None):
        if self.cache:
            self.cls = x[:, 0].detach()
        if self.route is not None:
            g = F.one_hot(self.route.to(x.device), self.n_experts).to(x.dtype)[:, None, :].expand(
                x.shape[0], x.shape[1], -1)
        elif self.gate is not None:
            g = self.gate.to(x.device, x.dtype)[:, None, :].expand(x.shape[0], x.shape[1], -1)
        else:
            g = self.gates(x)
        out = 0
        for e, E in enumerate(self.experts):
            out = out + g[..., e:e + 1] * E(x, add_residual=False)
        if add_residual:
            out = out + (x if residual is None else residual)
        return out

"""SLCA++ + LBR: classifier alignment from Gaussians stored at x' (the CLS token entering the
last block's MLP, i.e. the input of blocks[-1].norm2) and pushed through the CURRENT last-block
MLP + final norm, instead of Gaussians stored at f (SLCA++ default).

Config keys (all optional):
  ca_source   "xp" (default) | "f"     where the replayed Gaussians live
  drift       "none" (default) | "procrustes" | "ridge"
              global linear map fitted on the current task's train images (model before vs after
              the task), applied to the stored statistics of old classes at that layer
  drift_alpha 1.0                       shrinkage of the map toward identity
  xp_scale    false                     also apply SLCA++'s feature down-scaling to pushed samples
  diag_final  true                      after the last task: CA from several sources on the same
                                        final backbone, incl. oracle Gaussians fitted on real old
                                        train features; drift of stored means. Logged as [DIAG].
Copied to models/slca_lbr.py by kaggle/slca/slca_kaggle.py; selected by model_name containing "slcalbr".
"""
import copy
import logging

import numpy as np
import torch
from torch import optim
from torch.distributions.multivariate_normal import MultivariateNormal
from torch.nn import functional as F
from torch.utils.data import DataLoader

import models.slca_pp as spp
from models.slca_pp import SLCApp


class SLCALBR(SLCApp):
    def __init__(self, args):
        super().__init__(args)
        self.ca_source = args.get("ca_source", "xp")
        self.drift = args.get("drift", "none")
        self.drift_alpha = float(args.get("drift_alpha", 1.0))
        self.xp_scale = bool(args.get("xp_scale", False))
        self.diag_final = bool(args.get("diag_final", True))
        assert self.ca_source in ("xp", "f") and self.drift in ("none", "procrustes", "ridge")
        self._capture, self._buf = False, []
        self._network.convnet.blocks[-1].norm2.register_forward_pre_hook(self._hook)
        self._xm = None  # K x d float64 (x' means)
        self._xc = None  # K x d x d float32 (x' covs)
        self._dm = None
        logging.info(f"[LBR] ca_source={self.ca_source} drift={self.drift} alpha={self.drift_alpha} "
                     f"xp_scale={self.xp_scale} diag_final={self.diag_final}")

    # ------------------------------------------------------------------ features
    def _hook(self, mod, inp):
        if self._capture:
            self._buf.append(inp[0][:, 0].detach().float())

    @torch.no_grad()
    def _extract_both(self, loader):
        """(f, x', y) for a loader, eval mode; f = network features, x' = CLS before last MLP."""
        net = self._network
        net.eval()
        F_, X_, Y_ = [], [], []
        self._capture = True
        try:
            for _, inp, tgt in loader:
                self._buf = []
                f = net.convnet(inp.to(self._device))["features"]
                F_.append(f.float().cpu())
                X_.append(self._buf[-1].cpu())
                Y_.append(tgt)
        finally:
            self._capture, self._buf = False, []
        return torch.cat(F_), torch.cat(X_), torch.cat(Y_)

    def _loader(self, lo, hi, source="train"):
        ds = self._dm.get_dataset(np.arange(lo, hi), source=source, mode="test")
        return DataLoader(ds, batch_size=128, shuffle=False, num_workers=spp.num_workers)

    @torch.no_grad()
    def _push(self, x):
        """x' (N x d) -> f through the current last-block MLP and final norm."""
        cn = self._network.convnet
        blk = cn.blocks[-1]
        return cn.pre_logits(cn.norm(x + blk.mlp(blk.norm2(x))))

    # ------------------------------------------------------------------ training hooks
    def incremental_train(self, data_manager):
        self._dm = data_manager
        super().incremental_train(data_manager)
        if self.diag_final and self._cur_task == data_manager.nb_tasks - 1:
            try:
                self._diag()
            except Exception as e:  # never lose the run because of the diagnostic
                logging.info(f"[DIAG] failed: {e!r}")

    def _stage1_training(self, train_loader, test_loader):
        old = None
        if self._cur_task > 0 and self.drift != "none":
            old = self._extract_both(self._loader(self._known_classes, self._total_classes))
        super()._stage1_training(train_loader, test_loader)
        if old is not None:
            new = self._extract_both(self._loader(self._known_classes, self._total_classes))
            self._transport(old, new)

    def _fit_map(self, X, Y):
        X, Y = X.double(), Y.double()
        m, m2 = X.mean(0), Y.mean(0)
        Xc, Yc = X - m, Y - m2
        d = X.size(1)
        lam = self.drift_alpha * (Xc ** 2).sum() / d
        I = torch.eye(d, dtype=X.dtype)
        if self.drift == "procrustes":
            U, _, Vh = torch.linalg.svd(Xc.t() @ Yc + lam * I)
            A = U @ Vh
        else:
            A = I + torch.linalg.solve(Xc.t() @ Xc + lam * I, Xc.t() @ (Yc - Xc))
        return m, m2, A

    def _transport(self, old, new):
        K = self._known_classes
        for name, i in (("f", 0), ("xp", 1)):
            m, m2, A = self._fit_map(old[i], new[i])
            if name == "f":
                mu = torch.from_numpy(self._class_means[:K]).double()
                self._class_means[:K] = (m2 + (mu - m) @ A).numpy()
                C = self._class_covs[:K].double()
                self._class_covs[:K] = (A.t() @ C @ A).float()
            elif self._xm is not None:
                mu = self._xm[:K]
                self._xm[:K] = m2 + (mu - m) @ A
                self._xc[:K] = (A.t() @ self._xc[:K].double() @ A).float()
            res = ((new[i].double() - (m2 + (old[i].double() - m) @ A)) ** 2).sum(1).mean() / (
                (new[i].double() - new[i].double().mean(0)) ** 2).sum(1).mean()
            logging.info(f"[LBR] task {self._cur_task} drift map at {name}: residual/var {res.item():.4f}")

    def _compute_class_mean(self, data_manager, check_diff=False, oracle=False):
        super()._compute_class_mean(data_manager, check_diff=check_diff, oracle=oracle)
        d = self.feature_dim
        T = self._total_classes
        if self._xm is None:
            self._xm = torch.zeros(T, d, dtype=torch.float64)
            self._xc = torch.zeros(T, d, d)
        else:
            xm, xc = torch.zeros(T, d, dtype=torch.float64), torch.zeros(T, d, d)
            xm[:self._known_classes], xc[:self._known_classes] = self._xm[:self._known_classes], self._xc[:self._known_classes]
            self._xm, self._xc = xm, xc
        _, X, Y = self._extract_both(self._loader(self._known_classes, T))
        for c in range(self._known_classes, T):
            v = X[Y == c].double()
            self._xm[c] = v.mean(0)
            self._xc[c] = (torch.cov(v.t()) + torch.eye(d, dtype=torch.float64) * 1e-4).float()
        # stale copies (never transported) for the diagnostic
        K = self._known_classes
        new = dict(fm=torch.from_numpy(self._class_means[K:T]).double(), fc=self._class_covs[K:T].clone(),
                   xm=self._xm[K:T].clone(), xc=self._xc[K:T].clone())
        if not hasattr(self, "_stale"):
            self._stale = new
        else:
            self._stale = {k: torch.cat([self._stale[k][:K], v]) for k, v in new.items()}

    # ------------------------------------------------------------------ classifier alignment
    def _sample(self, c, n, source, task_size, scale, stats=None):
        """n samples of class c at f (N x d, on device)."""
        if stats is not None:  # (means, covs, at) oracle / custom statistics
            mu, cov, at = stats[0][c], stats[1][c], stats[2]
        elif source == "xp":
            mu, cov, at = self._xm[c], self._xc[c], "xp"
        else:
            mu, cov, at = torch.from_numpy(self._class_means[c]), self._class_covs[c], "f"
        m = MultivariateNormal(mu.float().to(self._device), cov.float().to(self._device))
        s = m.sample((n,))
        if at == "xp":
            s = self._push(s)
        if scale:
            t_id = c // task_size
            r = self.fc_scale_mu + 0.02 * (torch.rand(n, device=self._device) - 0.5)
            s = (1 / (1 + r * (self._cur_task - t_id))).unsqueeze(1) * s
        return s

    def _stage2_compact_classifier(self, task_size):
        """Same loop as SLCApp's CA; only the sampling source differs."""
        if self.ca_source == "f":
            return super()._stage2_compact_classifier(task_size)
        self._ca_loop(self._network.fc, task_size, source="xp", scale=self.xp_scale, log=True)

    def _ca_loop(self, fc, task_size, source, scale, stats=None, log=False, test=None):
        for n, p in fc.named_parameters():
            p.requires_grad = "scales" not in n
        crct_num = self._total_classes
        params = [p for p in fc.parameters() if p.requires_grad]
        opt = optim.SGD([{"params": params, "lr": spp.lrate, "weight_decay": spp.weight_decay}],
                        lr=spp.lrate, momentum=0.9, weight_decay=spp.weight_decay)
        sch = optim.lr_scheduler.CosineAnnealingLR(optimizer=opt, T_max=spp.ca_epochs)
        self._network.eval()
        npc = 256
        for epoch in range(spp.ca_epochs):
            data = torch.cat([self._sample(c, npc, source, task_size, scale, stats) for c in range(crct_num)]).float()
            lab = torch.arange(crct_num, device=self._device).repeat_interleave(npc)
            idx = torch.randperm(data.size(0), device=self._device)
            data, lab = data[idx], lab[idx]
            losses = 0.
            for it in range(crct_num):
                inp, tgt = data[it * npc:(it + 1) * npc], lab[it * npc:(it + 1) * npc]
                logits = fc(inp)["logits"]
                if self.logit_norm is not None:
                    norms, prev = [], 0
                    for ti in range(self._cur_task + 1):
                        cur = prev + self.task_sizes[ti]
                        norms.append(torch.norm(logits[:, prev:cur], p=2, dim=-1, keepdim=True) + 1e-7)
                        prev = cur
                    norms = torch.cat(norms, -1).mean(-1, keepdim=True)
                    loss = F.cross_entropy(torch.div(logits[:, :crct_num], norms) / self.logit_norm, tgt)
                else:
                    loss = F.cross_entropy(logits[:, :crct_num], tgt)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses += loss.item()
            sch.step()
            if log:
                logging.info("CA Task {} => Loss {:.3f}, Test_accy {:.3f}".format(
                    self._cur_task, losses / crct_num, self._compute_accuracy(self._network, self.test_loader)))

    # ------------------------------------------------------------------ diagnostic after the last task
    @torch.no_grad()
    def _acc(self, fc, Ft, Yt):
        pred = fc(Ft.to(self._device))["logits"].argmax(1).cpu()
        return (pred == Yt).float().mean().item() * 100

    def _diag(self):
        T, d = self._total_classes, self.feature_dim
        last_lo = sum(self.task_sizes[:-1])
        Ftr, Xtr, Ytr = self._extract_both(self._loader(0, T, "train"))
        Fte, _, Yte = self._extract_both(self._loader(0, T, "test"))
        eye = torch.eye(d, dtype=torch.float64)
        rf_m, rf_c, rx_m, rx_c = torch.zeros(T, d, dtype=torch.float64), torch.zeros(T, d, d), \
            torch.zeros(T, d, dtype=torch.float64), torch.zeros(T, d, d)
        for c in range(T):
            v, x = Ftr[Ytr == c].double(), Xtr[Ytr == c].double()
            rf_m[c], rf_c[c] = v.mean(0), (torch.cov(v.t()) + eye * 1e-4).float()
            rx_m[c], rx_c[c] = x.mean(0), (torch.cov(x.t()) + eye * 1e-4).float()
        old = slice(0, last_lo)
        st_f, st_x = self._stale["fm"], self._stale["xm"]
        df = ((st_f[old] - rf_m[old]).norm(dim=1) / rf_m[old].norm(dim=1)).mean().item()
        dx = ((st_x[old] - rx_m[old]).norm(dim=1) / rx_m[old].norm(dim=1)).mean().item()
        # spread-normalised drift: |shift| / mean within-class std
        sf = torch.sqrt(torch.stack([torch.diagonal(rf_c[c]).sum() for c in range(last_lo)])).double()
        sx = torch.sqrt(torch.stack([torch.diagonal(rx_c[c]).sum() for c in range(last_lo)])).double()
        nf = ((st_f[old] - rf_m[old]).norm(dim=1) / sf).mean().item()
        nx = ((st_x[old] - rx_m[old]).norm(dim=1) / sx).mean().item()
        if self.drift != "none":
            cf = torch.from_numpy(self._class_means).double()
            ncf = ((cf[old] - rf_m[old]).norm(dim=1) / sf).mean().item()
            ncx = ((self._xm[old] - rx_m[old]).norm(dim=1) / sx).mean().item()
            logging.info(f"[DIAG] after drift compensation: per-std f {ncf:.3f} | per-std x' {ncx:.3f}")
        logging.info(f"[DIAG] drift of stored means (old classes): rel f {df:.4f} | rel x' {dx:.4f} | "
                     f"per-std f {nf:.3f} | per-std x' {nx:.3f}")
        ts = self.task_sizes[0]
        base = copy.deepcopy(self._network.fc.state_dict())
        S = self._stale
        sf, sx = (S["fm"], S["fc"], "f"), (S["xm"], S["xc"], "xp")
        variants = [
            ("current (as evaluated)", None),
            ("f_stale+scale (SLCA++)", dict(source="f", scale=True, stats=sf)),
            ("f_stale", dict(source="f", scale=False, stats=sf)),
            ("xp_stale", dict(source="xp", scale=False, stats=sx)),
            ("xp_stale+scale", dict(source="xp", scale=True, stats=sx)),
        ]
        if self.drift != "none":
            variants += [
                ("f_comp+scale", dict(source="f", scale=True)),
                ("f_comp", dict(source="f", scale=False)),
                ("xp_comp", dict(source="xp", scale=False)),
                ("xp_comp+scale", dict(source="xp", scale=True)),
            ]
        variants += [
            ("OrG_f (oracle)", dict(source="f", scale=False, stats=(rf_m, rf_c, "f"))),
            ("OrG_xp (oracle x')", dict(source="xp", scale=False, stats=(rx_m, rx_c, "xp"))),
        ]
        fc = self._network.fc
        backup = copy.deepcopy(fc.old_state_dict)  # before CA of this task
        res = []
        for name, kw in variants:
            if kw is None:
                res.append((name, self._acc(fc, Fte, Yte)))
                continue
            fc.load_state_dict(backup)
            self._ca_loop(fc, ts, **kw)
            fc.update_scale()
            a = self._acc(fc, Fte, Yte)
            sc = [s.weight.item() for s in fc.scales] if fc.scales is not None else []
            for s in (fc.scales or []):
                s.weight.data.fill_(1.0)
            res.append((name, a))
            res.append((name + " [no inf. scale]", self._acc(fc, Fte, Yte)))
            for s, w in zip(fc.scales or [], sc):
                s.weight.data.fill_(w)
        fc.load_state_dict(base)
        for name, a in res:
            logging.info(f"[DIAG] CA {name}: {a:.2f}")

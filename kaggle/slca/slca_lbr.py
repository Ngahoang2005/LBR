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
  --- v2 (SLCA++-LBR v2) ---
  mlp_lr_mult   1.0     LR multiplier for the last-block MLP from task 1 on (v2: 0.1)
  anchor_lambda 0.0     weight of the data-free anchor loss: x' samples of old classes pushed through
                        the current vs the previous last-block MLP + final norm (relative MSE at f)
  res_beta      0.0     add beta * per-class residual covariance of the drift map at x' (v2: 1.0)
  res_k         64      current-task samples nearest to each transported class mean used for it
  calib         false   replace SLCA++'s heuristic inference scales with per-old-task scales fitted
                        on real current-task features + x' samples of old classes (balanced CE)
  --- v3 (head + inference-scale study) ---
  heads_eval  true      at every task, also evaluate several classifier heads on the SAME backbone:
                        CA modes xp (x' samples, no CA feature shrink) and xps (with SLCA++'s
                        shrink, = xp_scale true), each with inference-scale rules heur (SLCA++),
                        none, mu<v> (fixed sweep, diagnostic), dcal (drift-simulated calibration)
                        and dcal0 (same fit without simulated drift). Curves logged as [HEADS].
                        The CA of SLCA++ restarts from the pre-CA head every task (fc.recall in
                        after_task), so these curves equal separate runs up to RNG.
  heads_mu    [0.01, 0.03, 0.05]   fixed inference-scale strengths for the sweep
  dcal_worlds 4         drift draws per class for dcal; dcal_npc 64 samples per draw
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
        self.mlp_lr_mult = float(args.get("mlp_lr_mult", 1.0))
        self.anchor_lambda = float(args.get("anchor_lambda", 0.0))
        self.res_beta = float(args.get("res_beta", 0.0))
        self.res_k = int(args.get("res_k", 64))
        self.calib = bool(args.get("calib", False))
        self._xc_nores = None
        self.heads_eval = bool(args.get("heads_eval", True))
        self.heads_mu = [float(v) for v in args.get("heads_mu", [0.01, 0.03, 0.05])]
        self.dcal_worlds = int(args.get("dcal_worlds", 4))
        self.dcal_npc = int(args.get("dcal_npc", 64))
        self._rho = {}  # task -> leave-one-class-out drift-map error (per-std^2) at x'
        self._curves = {}
        logging.info(f"[LBR v2] mlp_lr_mult={self.mlp_lr_mult} anchor_lambda={self.anchor_lambda} "
                     f"res_beta={self.res_beta} res_k={self.res_k} calib={self.calib}")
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
        if self.calib and self._cur_task > 0:
            self._calibrate(self._network.fc, self.task_sizes[0], log=True)
        if self.heads_eval:
            try:
                self._heads_step(data_manager)
            except Exception as e:  # never lose the run because of the extra heads
                logging.info(f"[HEADS] failed: {e!r}")
                self.heads_eval = False
        if self.diag_final and self._cur_task == data_manager.nb_tasks - 1:
            try:
                self._diag()
            except Exception as e:  # never lose the run because of the diagnostic
                logging.info(f"[DIAG] failed: {e!r}")

    def _stage1_training(self, train_loader, test_loader):
        old = None
        if self._cur_task > 0 and self.drift != "none":
            old = self._extract_both(self._loader(self._known_classes, self._total_classes))
        if self._cur_task > 0 and (self.mlp_lr_mult != 1.0 or self.anchor_lambda > 0):
            self._stage1_v2(train_loader, test_loader)
        else:
            super()._stage1_training(train_loader, test_loader)
        if old is not None:
            new = self._extract_both(self._loader(self._known_classes, self._total_classes))
            self._transport(old, new)

    def _stage1_v2(self, train_loader, test_loader):
        """SLCA++ Full stage 1 with (a) slower last-block MLP, (b) data-free anchor loss on x' samples."""
        net, cn = self._network, self._network.convnet
        mlp_ids = {id(p) for p in cn.blocks[-1].mlp.parameters()}
        mlp_p = [p for p in cn.parameters() if id(p) in mlp_ids]
        rest_p = [p for p in cn.parameters() if id(p) not in mlp_ids]
        fc_p = [p for p in net.fc.parameters() if p.requires_grad]
        lr, wd = spp.lrate, spp.weight_decay
        groups = [{"params": rest_p, "lr": lr * self.bcb_lrscale, "weight_decay": wd},
                  {"params": mlp_p, "lr": lr * self.bcb_lrscale * self.mlp_lr_mult, "weight_decay": wd},
                  {"params": fc_p, "lr": lr, "weight_decay": wd}]
        opt = optim.SGD(groups, lr=lr, momentum=0.9, weight_decay=wd)
        sch = optim.lr_scheduler.CosineAnnealingLR(
            optimizer=opt, T_max=spp.epochs, eta_min=lr * self.bcb_lrscale * spp.lrate_decay ** len(spp.milestones))
        pool = None
        if self.anchor_lambda > 0 and self._xm is not None and self._known_classes > 0:
            K, npc = self._known_classes, 256
            with torch.no_grad():
                pool = torch.cat([MultivariateNormal(self._xm[c].float().to(self._device),
                                                     self._xc[c].float().to(self._device)).sample((npc,))
                                  for c in range(K)])
                old_head = copy.deepcopy(torch.nn.ModuleDict(
                    {"norm2": cn.blocks[-1].norm2, "mlp": cn.blocks[-1].mlp, "norm": cn.norm})).eval()
                for p in old_head.parameters():
                    p.requires_grad = False
        logging.info(f"[LBR v2] stage1: mlp lr x{self.mlp_lr_mult}, anchor pool "
                     f"{0 if pool is None else pool.size(0)} samples, lambda {self.anchor_lambda}")

        def g(h, x):
            return cn.pre_logits(h["norm"](x + h["mlp"](h["norm2"](x))))

        cur = {"norm2": cn.blocks[-1].norm2, "mlp": cn.blocks[-1].mlp, "norm": cn.norm}
        for epoch in range(1, spp.epochs + 1):
            net.train()
            losses, anc = 0., 0.
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                logits = net(inputs, bcb_no_grad=self.fix_bcb)["logits"]
                cur_t = torch.where(targets - self._known_classes >= 0, targets - self._known_classes, -100)
                cur_l = logits[:, self._known_classes:]
                ce = F.cross_entropy(cur_l, cur_t)
                pred = torch.clamp(F.softmax(cur_l, dim=1), min=1e-7, max=1.0)
                oh = torch.clamp(F.one_hot(cur_t, pred.size(1)).float(), min=1e-4, max=1.0)
                loss = self.sce_a * ce + self.sce_b * (-(pred * torch.log(oh)).sum(1)).mean()
                if pool is not None:
                    xs = pool[torch.randint(0, pool.size(0), (inputs.size(0),), device=self._device)]
                    with torch.no_grad():
                        tgt = g(old_head, xs)
                    la = ((g(cur, xs) - tgt) ** 2).sum(1).mean() / (tgt ** 2).sum(1).mean()
                    loss = loss + self.anchor_lambda * la
                    anc += la.item()
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses += loss.item()
            sch.step()
            n = len(train_loader)
            msg = "Task {}, Epoch {}/{} => Loss {:.3f}, anchor {:.4f}".format(
                self._cur_task, epoch, spp.epochs, losses / n, anc / n)
            if epoch % 5 == 0:
                msg += ", Test_accy {:.3f}".format(self._compute_accuracy(net, test_loader))
            logging.info(msg)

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
                try:
                    self._rho[self._cur_task] = self._loco_err(old[1], new[1], old[2])
                    logging.info(f"[HEADS] task {self._cur_task} drift-map LOCO error at x' (per-std^2): "
                                 f"{self._rho[self._cur_task]:.4f}")
                except Exception as e:
                    logging.info(f"[HEADS] LOCO error failed: {e!r}")
                mu = self._xm[:K]
                self._xm[:K] = m2 + (mu - m) @ A
                self._xc[:K] = (A.t() @ self._xc[:K].double() @ A).float()
                self._xc_nores = self._xc[:K].clone()
                if self.res_beta > 0:
                    Xo = new[i].double()
                    R = Xo - (m2 + (old[i].double() - m) @ A)  # residual of the map, per sample
                    D = torch.cdist(self._xm[:K], Xo)  # transported class means vs new positions
                    k = min(self.res_k, Xo.size(0))
                    idx = D.topk(k, dim=1, largest=False).indices
                    rr = []
                    for c in range(K):
                        r = R[idx[c]]
                        Sc = (r.t() @ r) / k
                        self._xc[c] = (self._xc[c].double() + self.res_beta * Sc).float()
                        rr.append(torch.diagonal(Sc).sum() / torch.diagonal(self._xc_nores[c].double()).sum())
                    logging.info(f"[LBR v2] task {self._cur_task} residual cov added: trace ratio "
                                 f"{torch.stack(rr).mean().item():.4f}")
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
        if self._xc_nores is not None:
            xn = self._xc.clone()
            xn[:self._xc_nores.size(0)] = self._xc_nores
            self._xc_nores = xn
        _, X, Y = self._extract_both(self._loader(self._known_classes, T))
        for c in range(self._known_classes, T):
            v = X[Y == c].double()
            self._xm[c] = v.mean(0)
            self._xc[c] = (torch.cov(v.t()) + torch.eye(d, dtype=torch.float64) * 1e-4).float()
            if self._xc_nores is not None:
                self._xc_nores[c] = self._xc[c]
        self._cur_real = (X, Y)  # x' of the current task's train images (for calibration)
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

    def _calibrate(self, fc, task_size, stats=None, log=False, steps=300):
        """Fit per-old-task input scales of fc (heads frozen): real x' of the current task and
        x' samples of old classes, all pushed through the current last block; class-balanced CE."""
        if fc.scales is None:
            return
        X, Y = self._cur_real
        K, T = self._known_classes, self._total_classes
        with torch.no_grad():
            f_new = self._push(X.to(self._device)).float()
            y_new = Y.to(self._device)
            npc = max(16, min(256, int(f_new.size(0) / max(1, T - K))))
            f_old = torch.cat([self._sample(c, npc, "xp", task_size, False, stats) for c in range(K)]).float()
            y_old = torch.arange(K, device=self._device).repeat_interleave(npc)
        Fs, Ys = torch.cat([f_old, f_new]), torch.cat([y_old, y_new])
        cnt = torch.bincount(Ys, minlength=T).float().clamp(min=1)
        w = (1.0 / cnt)[Ys]
        n_old = len(fc.heads) - 1
        init = torch.tensor([fc.scales[t].weight.item() for t in range(n_old)], device=self._device)
        logs = torch.log(init).clone().requires_grad_(True)
        opt = optim.Adam([logs], lr=0.02)
        bounds = [0]
        for ts in self.task_sizes:
            bounds.append(bounds[-1] + ts)
        with torch.no_grad():
            raw = [fc.heads[t](Fs) for t in range(len(fc.heads))]  # heads are linear (+LN) in x
        for _ in range(steps):
            outs = []
            for t in range(len(fc.heads)):
                if t < n_old:  # scale multiplies the head input; heads are affine -> recompute
                    outs.append(fc.heads[t](Fs * torch.exp(logs[t])))
                else:
                    outs.append(raw[t])
            loss = (F.cross_entropy(torch.cat(outs, 1), Ys, reduction="none") * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        for t in range(n_old):
            fc.scales[t].weight.data.fill_(float(torch.exp(logs[t]).item()))
        if log:
            logging.info(f"[LBR v2] task {self._cur_task} calibrated scales: heuristic "
                         f"{[round(v, 3) for v in init.tolist()]} -> {[round(fc.scales[t].weight.item(), 3) for t in range(n_old)]}")

    # ------------------------------------------------------------------ v3: heads + inference scales
    def _loco_err(self, Xo, Xn, Y):
        """Leave-one-class-out error of the drift map at x' on the current task: for each current
        class, fit the map on the other classes' images, transport this class's old mean, compare
        with its real new mean. Returns mean ||err||^2 / tr(Sigma_new) (squared per-std error)."""
        errs = []
        for c in torch.unique(Y).tolist():
            msk = Y == c
            if msk.sum() < 2 or (~msk).sum() < 2:
                continue
            m, m2, A = self._fit_map(Xo[~msk], Xn[~msk])
            xo, xn = Xo[msk].double(), Xn[msk].double()
            mu_hat = m2 + (xo.mean(0) - m) @ A
            var = ((xn - xn.mean(0)) ** 2).sum(1).mean()
            errs.append((((mu_hat - xn.mean(0)) ** 2).sum() / var).item())
        return float(np.mean(errs)) if errs else 0.0

    def _task_bounds(self):
        b = [0]
        for ts in self.task_sizes:
            b.append(b[-1] + ts)
        return b

    def _gamma(self):
        """Per-class accumulated drift-error variance (in units of the class covariance): a class
        learned at task tau has been transported at tau+1..cur, each step adding rho_k."""
        b, T = self._task_bounds(), self._total_classes
        g = torch.zeros(T, dtype=torch.float64)
        for tau in range(len(self.task_sizes)):
            g[b[tau]:b[tau + 1]] = sum(self._rho.get(k, 0.0) for k in range(tau + 1, self._cur_task + 1))
        return g

    @torch.no_grad()
    def _dcal_samples(self, gamma):
        """Validation f-samples for every class: x' ~ N(mu_c + delta, Sigma_c), delta ~ N(0, gamma_c Sigma_c)
        drawn once per 'world' (systematic error of the stored mean), pushed through the current block."""
        T, d, W, n = self._total_classes, self.feature_dim, self.dcal_worlds, self.dcal_npc
        Fs, Ys = [], []
        for c in range(T):
            cov = self._xc[c].double().to(self._device)
            L, info = torch.linalg.cholesky_ex(cov)
            if info.item() != 0:
                L = torch.linalg.cholesky(cov + torch.eye(d, dtype=cov.dtype, device=cov.device) * 1e-3)
            L = L.float()
            mu = self._xm[c].float().to(self._device)
            delta = (torch.randn(W, 1, d, device=self._device) @ L.t()) * float(gamma[c]) ** 0.5
            x = (mu + delta + torch.randn(W, n, d, device=self._device) @ L.t()).reshape(W * n, d)
            Fs.append(self._push(x).float())
            Ys.append(torch.full((W * n,), c, device=self._device, dtype=torch.long))
        return torch.cat(Fs), torch.cat(Ys)

    def _fit_scales(self, fc, Fs, Ys, steps=200):
        """Per-old-task inference scales s_t (logit_t = s_t W_t f + b_t, heads frozen) plus a shared
        temperature, class-balanced CE on the validation samples. Returns a list of n_old floats."""
        n_old = len(fc.heads) - 1
        with torch.no_grad():
            lin = [fc.heads[t][-1] for t in range(len(fc.heads))]
            A = [Fs @ l.weight.t() for l in lin]
            B = [l.bias for l in lin]
        init = torch.tensor([fc.scales[t].weight.item() for t in range(n_old)], device=self._device)
        logs = torch.log(init).clone().requires_grad_(True)
        # a shared temperature absorbs over/under-confidence, so the per-task scales only fix the
        # old-vs-new balance (argmax is unaffected by the temperature)
        logtau = torch.zeros(1, device=self._device, requires_grad=True)
        opt = optim.Adam([logs, logtau], lr=0.05)
        for _ in range(steps):
            s = torch.exp(logs.clamp(np.log(0.5), np.log(2.0)))
            z = torch.cat([(s[t] * A[t] if t < n_old else A[t]) + B[t] for t in range(len(lin))], 1)
            loss = F.cross_entropy(z * torch.exp(-logtau), Ys)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return torch.exp(logs.detach().clamp(np.log(0.5), np.log(2.0))).tolist()

    @torch.no_grad()
    def _set_scales(self, fc, vals):
        for s, v in zip(fc.scales, vals):
            s.weight.data.fill_(float(v))

    def _heads_step(self, data_manager):
        """Evaluate CA modes x inference-scale rules on the current backbone (see docstring)."""
        T, t = self._total_classes, self._cur_task
        Fte, _, Yte = self._extract_both(self._loader(0, T, "test"))
        fc = self._network.fc
        res, info = {}, []
        if t == 0 or fc.scales is None:
            a = self._acc(fc, Fte, Yte)
            names = [f"{m}/{r}" for m in ("xp", "xps")
                     for r in ["heur", "none"] + [f"mu{v:g}" for v in self.heads_mu] + ["dcal", "dcal0"]]
            res = {k: a for k in names}
        else:
            main_state = copy.deepcopy(fc.state_dict())
            main_mode = "xps" if self.xp_scale else "xp"
            gamma = self._gamma()
            val = self._dcal_samples(gamma)
            val0 = self._dcal_samples(torch.zeros_like(gamma))
            n_old = len(fc.heads) - 1
            for mode in ("xp", "xps"):
                if mode == main_mode and self.ca_source == "xp" and not self.calib:
                    fc.load_state_dict(main_state)
                else:
                    fc.load_state_dict(fc.old_state_dict)
                    self._ca_loop(fc, self.task_sizes[0], source="xp", scale=(mode == "xps"))
                    fc.update_scale()
                heur = [s.weight.item() for s in fc.scales]
                res[f"{mode}/heur"] = self._acc(fc, Fte, Yte)
                self._set_scales(fc, [1.0] * len(fc.scales))
                res[f"{mode}/none"] = self._acc(fc, Fte, Yte)
                for v in self.heads_mu:
                    self._set_scales(fc, [1 + v * (n_old - k) for k in range(n_old)] + [1.0])
                    res[f"{mode}/mu{v:g}"] = self._acc(fc, Fte, Yte)
                for name, (Fs, Ys) in (("dcal", val), ("dcal0", val0)):
                    self._set_scales(fc, heur)
                    sc = self._fit_scales(fc, Fs, Ys)
                    self._set_scales(fc, sc + [1.0])
                    res[f"{mode}/{name}"] = self._acc(fc, Fte, Yte)
                    info.append(f"{mode}/{name} scales {[round(v, 3) for v in sc]}")
            fc.load_state_dict(main_state)
            b = self._task_bounds()
            info.append("gamma per task " + str([round(gamma[b[k]].item(), 4) for k in range(t + 1)]))
        for k, v in res.items():
            self._curves.setdefault(k, []).append(round(v, 2))
        logging.info(f"[HEADS] task {t}: " + " | ".join(f"{k} {v:.2f}" for k, v in res.items()))
        for l in info:
            logging.info(f"[HEADS] task {t} {l}")
        if t == data_manager.nb_tasks - 1:
            for k, v in self._curves.items():
                logging.info(f"[HEADS] curve {k}: {v}")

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
            if self.res_beta > 0 and self._xc_nores is not None:
                variants += [("xp_comp_nores", dict(source="xp", scale=False,
                                                     stats=(self._xm, self._xc_nores, "xp")))]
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
            if fc.scales is not None and name.startswith("xp_comp") and hasattr(self, "_cur_real"):
                self._calibrate(fc, ts, stats=kw.get("stats"))
                res.append((name + " [calib scale]", self._acc(fc, Fte, Yte)))
            for s, w in zip(fc.scales or [], sc):
                s.weight.data.fill_(w)
        fc.load_state_dict(base)
        for name, a in res:
            logging.info(f"[DIAG] CA {name}: {a:.2f}")

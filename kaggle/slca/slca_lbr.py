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
  --- v4 (measured accumulated drift error for the inference-scale calibration) ---
  dacc        true      keep snapshots of the backbone after each task (fp16, CPU) and, at the start
                        of task t, measure the REAL multi-step error of the stored drift maps on the
                        current task's images: their classes are untrained under theta_0..theta_{t-1},
                        exactly like old classes, and were never used to fit maps 1..t-1. For each
                        start j, x' class means under theta_j are pushed through maps j+1..t-1 and
                        compared with the real means under theta_{t-1} -> per age k = t-1-j:
                        g (total error, per-std^2), kappa (contraction of class means about the task
                        centre), goff (shared shift of the task), gres (rest), eta (within-class
                        spread growth). Older ages are extrapolated (g, gres, goff linear in age,
                        log kappa / log eta linear in age). New rules in [HEADS]:
                          dacc = dcal with g measured instead of the LOCO sum (isotropic error)
                          dsys = dcal with the systematic part: contraction + task shift + spread
                        After the last task [DIAG] prints the TRUE g/kappa/goff/gres/eta of the old
                        classes (real old features, diagnostic only) next to the predicted ones, and
                        the accuracy of scales fitted on real train features (orcal, oracle).
  --- v5 (ablation of the v1 core on ONE backbone) ---
  abl         false     also evaluate, at every task and on the same backbone, the CA heads of the
                        ablation: abl/f_stale (= SLCA++: Gaussians at f, never compensated, SLCA++
                        feature shrink), abl/f_proc, abl/f_ridge (f + drift map), abl/xp_stale,
                        abl/xp_proc (= v1 core), abl/xp_ridge; each with SLCA++ inference scale (heur)
                        and without (none). Ridge statistics are kept in a separate copy transported
                        by the ridge map (drift_alpha), so the main run is unchanged.
  --- v6 (method = x' + ridge, no inference scale; extra ablation heads) ---
  inf_scale   "heur"    inference scale of the REPORTED head: "heur" (SLCA++) or "none" (all scales 1).
                        The [HEADS] xp/heur and xp/none curves are still both logged.
  abl_alphas  []        extra ablation heads abl/xp_ridge_a<alpha>: x' stats in their own copy,
                        transported by the ridge map with that drift_alpha (sensitivity of alpha)
  abl_sdc     false     extra ablation heads abl/f_sdc and abl/xp_sdc: Semantic Drift Compensation
                        (Yu et al., CVPR 2020) at f / x': each class mean is moved by the kernel-weighted
                        mean displacement of the current task's images (Gaussian kernel on the distance to
                        the class mean, bandwidth^2 = mean of the sdc_k smallest squared distances);
                        covariances are not changed (as in SDC)
  sdc_k       32
  --- v7 (SLDC as drift compensator on the same backbone; longer task sequences) ---
  abl_proc    true      keep the abl/*_proc heads (Procrustes copy)
  abl_sldc    []        extra ablation heads with the drift compensators of SLDC (Rao et al., "Compensating
                        Distribution Drifts in Class-incremental Learning of Pre-trained Vision Transformers",
                        AAAI 2026, github.com/raoxuan98-hash/sldc), at f and at x', each in its own copy:
                          "lin": alpha1-SLDC, ridge fit on L2-normalised features
                                 W = (X^T X + g1 I)^-1 X^T Y, shrunk W <- (1-w) W + w I, w = exp(-n/(alpha_t d)),
                                 mu <- mu W, Sigma <- W^T Sigma W + 1e-2 I (as the official code)
                          "wnl": alpha2-SLDC, weak-nonlinear map T(x) = a0 x + a1 A x + a2 MLP(x) (softmax weights,
                                 A init identity) on normalised features, trained 5000 steps (batch 32, Adam 1e-3,
                                 cosine to 5e-4) with MSE + g2 (a0 + a1 - 1)^2; old Gaussians are re-estimated from
                                 10 d samples pushed through T(x/|x|) |x| (+1e-3 I)
                        No auxiliary data and no KD (both change what SLDC adds beyond the compensator).
  sldc_gamma1 1e-4      sldc_alpha_t 1.0      sldc_gamma2 0.5      sldc_steps 5000
  --- v10 (LDC as drift compensator; drift error by class age) ---
  abl_ldc     false     extra ablation heads abl/f_ldc and abl/xp_ldc: Learnable Drift Compensation
                        (Gomez-Villa et al., ECCV 2024, github.com/alviur/ldc) at f / x', each in its own copy:
                        a new Linear(d, d, bias=False) per task (default PyTorch init), trained 20 epochs with
                        Adam 1e-3, batch 128, MSE(P f_old, f_new) on the current task's train images, then
                        mu <- P mu. As in the official code. Differences: features are the cached test-transform
                        features of the train images (no augmentation), and covariances are transported too
                        (Sigma <- P Sigma P^T), because CA samples Gaussians while LDC only keeps prototypes.
                        Uses its own random generator, so the other heads are unchanged.
  ldc_epochs 20         ldc_lr 1e-3           ldc_bs 128
  abl_ldc_eye false     extra heads abl/f_ldc_eye, abl/xp_ldc_eye: the same LDC projector initialised at the
                        identity (not in the official code; a stronger variant when 20 epochs from a random
                        init are not enough in d=768)
  drift_log also logs, after every task, the per-std mean error and the relative covariance error
  |Sigma_hat - Sigma|_F / |Sigma|_F of the stored statistics, per class age (age = current task - task the
  class was learned in), as [DRIFTAGE] lines.
  --- v11 (how much of the drift at f comes from the last-block MLP) ---
  mlp_log     false     after every task, on the REAL train images of all old classes (measurement only), with
                        x' = input of the last-block MLP and psi_t = that MLP + final norm after task t:
                          total = |f_t - f_s|^2,  rem = |f_t - psi_t(x'_s)|^2,  mlp = |psi_t(x'_s) - f_s|^2
                        rem is what is left when old x' go through the current MLP, i.e. what still has to be
                        estimated. s = t-1 ("step") and s = task the class was learned in ("cum", per class age).
                        Logged as [MLPDRIFT]: per dataset sums over images ("img") and over class means ("mean"),
                        rem/total and mlp/total in %, plus the per-std class-mean errors (x100) of f_s and psi_t(x'_s).
  quiet_eval  false     skip the train/test accuracies printed during training (time only)
  In v6 the abl/*_proc and abl/*_ridge heads always use their own copies (procrustes and ridge with
  drift_alpha), whatever the main drift is, so their names keep the v5 meaning.
  dacc_snaps  12        max number of backbone snapshots kept (oldest dropped); stored as fp16 files
                        in a temp dir on local disk (~170 MB each), deleted after the last task
  diag_final  true                      after the last task: CA from several sources on the same
                                        final backbone, incl. oracle Gaussians fitted on real old
                                        train features; drift of stored means. Logged as [DIAG].
Copied to models/slca_lbr.py by kaggle/slca/slca_kaggle.py; selected by model_name containing "slcalbr".
"""
import copy
import logging
import os
import shutil
import time
import tempfile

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
        self.heads_mu = [float(v) for v in args.get("heads_mu", [0.01])]
        self.dcal_worlds = int(args.get("dcal_worlds", 4))
        self.dcal_npc = int(args.get("dcal_npc", 64))
        self._rho = {}  # task -> leave-one-class-out drift-map error (per-std^2) at x'
        self.dacc = bool(args.get("dacc", True))
        self.dacc_snaps = int(args.get("dacc_snaps", 12))
        self._snaps = {}  # j -> file with the convnet state dict after task j (fp16, local disk)
        self._snapdir = None
        self.abl = bool(args.get("abl", False))
        self.inf_scale = args.get("inf_scale", "heur")
        assert self.inf_scale in ("heur", "none")
        self.abl_alphas = [float(v) for v in args.get("abl_alphas", [])]
        self.abl_sdc = bool(args.get("abl_sdc", False))
        self.sdc_k = int(args.get("sdc_k", 32))
        self.abl_proc = bool(args.get("abl_proc", True))
        v = args.get("abl_sldc", [])
        self.abl_sldc = [x for x in v.split(",") if x] if isinstance(v, str) else [str(x) for x in v]
        assert all(v in ("lin", "wnl") for v in self.abl_sldc)
        self.sldc_gamma1 = float(args.get("sldc_gamma1", 1e-4))
        self.sldc_alpha_t = float(args.get("sldc_alpha_t", 1.0))
        self.sldc_gamma2 = float(args.get("sldc_gamma2", 0.5))
        self.sldc_steps = int(args.get("sldc_steps", 5000))
        self.abl_ldc = bool(args.get("abl_ldc", False))
        self.abl_ldc_eye = bool(args.get("abl_ldc_eye", False))
        self.ldc_epochs = int(args.get("ldc_epochs", 20))
        self.ldc_lr = float(args.get("ldc_lr", 1e-3))
        self.ldc_bs = int(args.get("ldc_bs", 128))
        self._alts = None  # ablation copies: name -> dict(fm, fc, xm, xc) (missing keys: not kept)
        self._xmaps = {}  # task -> (m, m2, A) drift map at x' fitted at that task
        self._prof = {}  # age -> measured drift-error stats (latest measurement)
        self._curves = {}
        # backbone recipe: "slca" (SLCA++ stage 1, default) or "sldc" (SLDC's LoRA-only training with
        # feature distillation: AdamW, symmetric CE a=b=0.5, KD = MSE of final features + norm loss)
        self.bb_recipe = args.get("bb_recipe", "slca")
        assert self.bb_recipe in ("slca", "sldc")
        ds = str(args.get("dataset", ""))
        self.rc_epochs = int(args.get("rc_epochs", 5 if "cifar" in ds else 10 if "imagenet" in ds else 15))
        self.rc_lr = float(args.get("rc_lr", 1e-4))
        self.rc_wd = float(args.get("rc_wd", 3e-5))
        self.rc_head_scale = float(args.get("rc_head_scale", 10.0))
        self.kd_gamma = float(args.get("kd_gamma", 1.0))
        self.kd_norm = float(args.get("kd_norm", 0.1))
        if self.bb_recipe == "sldc":
            for n, p in self._network.convnet.named_parameters():
                p.requires_grad = "lora" in n
            logging.info(f"[LBR] backbone recipe sldc: epochs {self.rc_epochs}, lr {self.rc_lr}, wd {self.rc_wd}, "
                         f"kd {self.kd_gamma}, kd_norm {self.kd_norm}, trainable "
                         f"{sum(p.numel() for p in self._network.convnet.parameters() if p.requires_grad)}")
        self.drift_log = bool(args.get("drift_log", False))
        self.mlp_log = bool(args.get("mlp_log", False))
        self.quiet_eval = bool(args.get("quiet_eval", False))
        self._ml = None  # features of all seen train images: first (when learned) and previous task
        logging.info(f"[LBR v2] mlp_lr_mult={self.mlp_lr_mult} anchor_lambda={self.anchor_lambda} "
                     f"res_beta={self.res_beta} res_k={self.res_k} calib={self.calib}")
        logging.info(f"[LBR] ca_source={self.ca_source} drift={self.drift} alpha={self.drift_alpha} "
                     f"xp_scale={self.xp_scale} diag_final={self.diag_final} inf_scale={self.inf_scale} "
                     f"abl={self.abl} abl_alphas={self.abl_alphas} abl_sdc={self.abl_sdc}")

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

    def _compute_accuracy(self, model, loader):
        return 0.0 if self.quiet_eval else super()._compute_accuracy(model, loader)

    @torch.no_grad()
    def _mlp_drift(self):
        """[MLPDRIFT]: share of the drift at f that disappears when old x' are pushed through the current MLP."""
        K, t, b = self._known_classes, self._cur_task, self._task_bounds()
        Fn, Xn, Y = self._extract_both(self._loader(0, self._total_classes))

        def push(X):
            return torch.cat([self._push(x.to(self._device)).float().cpu() for x in X.split(4096)])

        if self._ml is not None:
            n = len(self._ml["y"])
            assert torch.equal(self._ml["y"], Y[:n]), "image order changed"
            F_t, y = Fn[:n].double(), Y[:n]
            chk = ((push(Xn[:n]).double() - F_t).norm(dim=1) / F_t.norm(dim=1)).max().item()
            age = torch.tensor([t - next(j for j in range(len(b) - 1) if b[j] <= c < b[j + 1]) for c in range(K)])
            cm = lambda Z: torch.stack([Z[y == c].mean(0) for c in range(K)])
            M = cm(F_t)
            sd = torch.stack([((F_t[y == c] - M[c]) ** 2).sum(1).mean().sqrt() for c in range(K)])
            for kind, fk, xk in (("step", "fp", "xp"), ("cum", "f0", "x0")):
                Fo, G = self._ml[fk].double(), push(self._ml[xk]).double()
                parts = []
                for lev, A, B, C in (("img", F_t, Fo, G), ("mean", M, cm(Fo), cm(G))):
                    tot, rem, mlp = ((A - B) ** 2).sum(1), ((A - C) ** 2).sum(1), ((C - B) ** 2).sum(1)
                    ag = age if lev == "mean" else age[y]
                    row = lambda m: (f"{100 * float(rem[m].sum() / tot[m].sum()):.1f}/"
                                     f"{100 * float(mlp[m].sum() / tot[m].sum()):.1f}")
                    parts.append(f"{lev} rem/mlp % all {row(ag > 0)} ages " +
                                 " ".join(row(ag == a) for a in range(1, t + 1)))
                    if lev == "mean":
                        pr = lambda e: " ".join(f"{100 * float((e.sqrt() / sd)[m].mean()):.1f}"
                                                for m in [ag > 0] + [ag == a for a in range(1, t + 1)])
                        parts.append(f"per-std f_old {pr(tot)} pushed {pr(rem)}")
                logging.info(f"[MLPDRIFT] task {t} {kind} " + " | ".join(parts) + f" | check {chk:.1e}")
        n = 0 if self._ml is None else len(self._ml["y"])
        f0 = Fn if n == 0 else torch.cat([self._ml["f0"], Fn[n:]])
        x0 = Xn if n == 0 else torch.cat([self._ml["x0"], Xn[n:]])
        self._ml = dict(y=Y, f0=f0, x0=x0, fp=Fn, xp=Xn, t=t)

    # ------------------------------------------------------------------ training hooks
    def incremental_train(self, data_manager):
        self._dm = data_manager
        super().incremental_train(data_manager)
        if self.inf_scale == "none" and self._network.fc.scales is not None:
            self._set_scales(self._network.fc, [1.0] * len(self._network.fc.scales))
        if self.calib and self._cur_task > 0:
            self._calibrate(self._network.fc, self.task_sizes[0], log=True)
        if self.mlp_log:
            try:
                self._mlp_drift()
            except Exception as e:  # never lose the run because of the measurement
                logging.info(f"[MLPDRIFT] failed: {e!r}")
                self.mlp_log = False
        if self.heads_eval:
            main_state = copy.deepcopy(self._network.fc.state_dict())
            try:
                self._heads_step(data_manager)
            except Exception as e:  # never lose the run because of the extra heads
                self._network.fc.load_state_dict(main_state)  # the reported classifier, not a half-trained head
                logging.info(f"[HEADS] failed: {e!r}")
                self.heads_eval = False
        if self._snapdir is not None and self._cur_task == data_manager.nb_tasks - 1:
            shutil.rmtree(self._snapdir, ignore_errors=True)
            self._snapdir, self._snaps = None, {}
        if self.diag_final and self._cur_task == data_manager.nb_tasks - 1:
            try:
                self._diag()
            except Exception as e:  # never lose the run because of the diagnostic
                logging.info(f"[DIAG] failed: {e!r}")

    def _stage1_training(self, train_loader, test_loader):
        old = None
        if self._cur_task > 0 and self.drift != "none":
            old = self._extract_both(self._loader(self._known_classes, self._total_classes))
            if self.dacc and self.heads_eval:
                try:
                    self._drift_profile(old)
                except Exception as e:  # never lose the run because of the measurement
                    logging.info(f"[HEADS] drift profile failed: {e!r}")
                    self.dacc = False
        if self._cur_task > 0 and (self.mlp_lr_mult != 1.0 or self.anchor_lambda > 0):
            self._stage1_v2(train_loader, test_loader)
        elif self.bb_recipe == "sldc":
            self._stage1_sldc(train_loader)
        else:
            super()._stage1_training(train_loader, test_loader)
        if old is not None:
            new = self._extract_both(self._loader(self._known_classes, self._total_classes))
            self._transport(old, new)

    def _stage1_sldc(self, train_loader):
        """SLDC's backbone training (Rao et al., AAAI 2026, official code): LoRA parameters only, AdamW,
        cosine lr to lr/3, head lr x10, symmetric CE on the current task's logits, and from task 1 on
        feature distillation from the previous backbone (MSE of final features + MSE of their norms)."""
        net, cn, K = self._network, self._network.convnet, self._known_classes
        prev = None
        if self._cur_task > 0 and (self.kd_gamma > 0 or self.kd_norm > 0):
            prev = copy.deepcopy(cn).eval()
            for p in prev.parameters():
                p.requires_grad = False
        bb = [p for p in cn.parameters() if p.requires_grad]
        fcp = [p for p in net.fc.parameters() if p.requires_grad]
        opt = optim.AdamW([{"params": bb, "lr": self.rc_lr}, {"params": fcp, "lr": self.rc_lr * self.rc_head_scale}],
                          lr=self.rc_lr, weight_decay=self.rc_wd)
        sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.rc_epochs, eta_min=self.rc_lr / 3)
        for ep in range(1, self.rc_epochs + 1):
            net.train()
            tot, tkd, n = 0.0, 0.0, 0
            for _, x, y in train_loader:
                x, y = x.to(self._device), y.to(self._device)
                feats = cn(x)["features"]
                logits = net.fc(feats)["logits"][:, K:]
                yt = y - K
                pred = F.softmax(logits, dim=1).clamp(min=1e-7, max=1.0)
                oh = F.one_hot(yt, pred.size(1)).float().clamp(min=1e-4, max=1.0)
                loss = 0.5 * -(oh * torch.log(pred)).sum(1).mean() + 0.5 * -(pred * torch.log(oh)).sum(1).mean()
                if prev is not None:
                    with torch.no_grad():
                        pf = prev(x)["features"]
                    kd = self.kd_gamma * ((pf - feats) ** 2).mean() + \
                        self.kd_norm * F.mse_loss(feats.norm(dim=1), pf.norm(dim=1))
                    loss = loss + kd
                    tkd += kd.item()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item()
                n += 1
            sch.step()
            logging.info(f"Task {self._cur_task}, Epoch {ep}/{self.rc_epochs} (sldc recipe) => "
                         f"Loss {tot / max(n, 1):.3f}, KD {tkd / max(n, 1):.4f}")
        del prev

    @torch.no_grad()
    def _drift_log(self):
        """Per-std error of the stored means of all old classes vs their real means under the current
        backbone (real old data, measurement only): mean over classes of |mu_hat - mu| / sqrt(tr Sigma)."""
        K, out = self._known_classes, {}
        stats = {"f_stale": self._stale["fm"], "xp_stale": self._stale["xm"]}
        covs = {"f_stale": self._stale["fc"], "xp_stale": self._stale["xc"]}
        if self.drift != "none":
            stats["f_main"] = torch.from_numpy(self._class_means).double()
            stats["xp_main"] = self._xm
            covs["f_main"], covs["xp_main"] = self._class_covs, self._xc
        for n, R in (self._alts or {}).items():
            if "fm" in R:
                stats[f"f_{n}"] = R["fm"]
                covs[f"f_{n}"] = R.get("fc", self._stale["fc"])
            if "xm" in R:
                stats[f"xp_{n}"] = R["xm"]
                covs[f"xp_{n}"] = R.get("xc", self._stale["xc"])
        if K == 0:
            return {k: 0.0 for k in stats}
        t, b = self._cur_task, self._task_bounds()
        age = torch.tensor([t - next(j for j in range(len(b) - 1) if b[j] <= c < b[j + 1]) for c in range(K)])
        ages = sorted(set(age.tolist()))
        if self._ml is not None and self._ml["t"] == t:  # same images, same backbone: already extracted
            n = int((self._ml["y"] < K).sum())
            Fo, Xo, Yo = self._ml["fp"][:n], self._ml["xp"][:n], self._ml["y"][:n]
        else:
            Fo, Xo, Yo = self._extract_both(self._loader(0, K))
        for src, Z in (("f", Fo), ("xp", Xo)):
            mu = torch.stack([Z[Yo == c].double().mean(0) for c in range(K)])
            sd = torch.stack([((Z[Yo == c].double() - mu[c]) ** 2).sum(1).mean().sqrt() for c in range(K)])
            Cr = [torch.cov(Z[Yo == c].double().t()) for c in range(K)]
            for k, m in stats.items():
                if not k.startswith(src + "_"):
                    continue
                e = (m[:K].double() - mu).norm(dim=1) / sd
                out[k] = float(e.mean())
                C = covs[k]
                ce = torch.stack([(C[c].double() - Cr[c]).norm() / Cr[c].norm().clamp(min=1e-12) for c in range(K)])
                logging.info(f"[DRIFTAGE] task {t} {k} ages {ages} mean "
                             f"{[round(float(e[age == a].mean()) * 100, 2) for a in ages]} cov "
                             f"{[round(float(ce[age == a].mean()) * 100, 2) for a in ages]}")
        return out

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

    def _fit_map(self, X, Y, method=None, alpha=None):
        method = method or self.drift
        alpha = self.drift_alpha if alpha is None else alpha
        X, Y = X.double(), Y.double()
        m, m2 = X.mean(0), Y.mean(0)
        Xc, Yc = X - m, Y - m2
        d = X.size(1)
        lam = alpha * (Xc ** 2).sum() / d
        I = torch.eye(d, dtype=X.dtype)
        if method == "procrustes":
            U, _, Vh = torch.linalg.svd(Xc.t() @ Yc + lam * I)
            A = U @ Vh
        else:
            A = I + torch.linalg.solve(Xc.t() @ Xc + lam * I, Xc.t() @ (Yc - Xc))
        return m, m2, A

    def _transport(self, old, new):
        K = self._known_classes
        if self.abl and self._alts is not None:
            t0 = time.time()
            for name, R in self._alts.items():
                method, alpha = self._alt_spec(name)
                for i, mk, ck in ((0, "fm", "fc"), (1, "xm", "xc")):
                    if mk not in R:
                        continue
                    if method == "sdc":
                        R[mk][:K] = R[mk][:K] + self._sdc_shift(R[mk][:K], old[i], new[i])
                        continue
                    if method == "sldc_lin":
                        W = self._sldc_lin(old[i], new[i])
                        R[mk][:K] = R[mk][:K] @ W
                        R[ck][:K] = (W.t() @ R[ck][:K].double() @ W + 1e-2 * torch.eye(W.size(0), dtype=W.dtype)).float()
                        continue
                    if method in ("ldc", "ldc_eye"):
                        M = self._ldc_map(old[i], new[i], name=mk, eye=method == "ldc_eye")
                        R[mk][:K] = R[mk][:K].double() @ M
                        if ck in R:
                            R[ck][:K] = (M.t() @ R[ck][:K].double() @ M).float()
                        continue
                    if method == "sldc_wnl":
                        R[mk][:K], R[ck][:K] = self._sldc_wnl(R[mk][:K], R[ck][:K], old[i], new[i])
                        continue
                    m, m2, A = self._fit_map(old[i], new[i], method=method, alpha=alpha)
                    R[mk][:K] = m2 + (R[mk][:K] - m) @ A
                    R[ck][:K] = (A.t() @ R[ck][:K].double() @ A).float()
            logging.info(f"[COST] task {self._cur_task} ablation copies transported in {time.time() - t0:.1f}s")
        t0 = time.time()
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
                self._xmaps[self._cur_task] = (m, m2, A)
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
        logging.info(f"[COST] task {self._cur_task} drift maps fitted and stats transported (f and x') "
                     f"in {time.time() - t0:.1f}s")

    def _alt_spec(self, name):
        if name == "sdc":
            return "sdc", None
        if name.startswith("sldc_"):
            return name, None
        if name in ("ldc", "ldc_eye"):
            return name, None
        if name == "proc":
            return "procrustes", self.drift_alpha
        if name == "ridge":
            return "ridge", self.drift_alpha
        return "ridge", float(name[len("ridge_a"):])

    def _sldc_lin(self, Xo, Xn):
        """alpha1-SLDC map (row convention: f_new ~ f_old @ W), as in the official code."""
        X, Y = F.normalize(Xo.double(), dim=1), F.normalize(Xn.double(), dim=1)
        n, d = X.shape
        W = torch.linalg.solve(X.t() @ X + self.sldc_gamma1 * torch.eye(d, dtype=X.dtype), X.t() @ Y)
        w = float(np.exp(-n / (self.sldc_alpha_t * d)))
        return (1 - w) * W + w * torch.eye(d, dtype=X.dtype)

    def _sldc_wnl(self, mu, cov, Xo, Xn):
        """alpha2-SLDC: fit the weak-nonlinear map on normalised features, re-estimate each old Gaussian
        from 10 d samples pushed through it (norm kept). Returns (means float64, covs float32)."""
        dev, d = self._device, Xo.size(1)
        X = F.normalize(Xo.float(), dim=1).to(dev)
        Y = F.normalize(Xn.float(), dim=1).to(dev)
        g = torch.Generator(device="cpu").manual_seed(1234 + self._cur_task)

        class Comp(torch.nn.Module):
            def __init__(s):
                super().__init__()
                s.fc1 = torch.nn.Linear(d, d, bias=False)
                torch.nn.init.eye_(s.fc1.weight)
                s.fc2 = torch.nn.Sequential(torch.nn.Linear(d, d), torch.nn.ReLU(), torch.nn.Linear(d, d))
                s.alphas = torch.nn.Parameter(torch.tensor([1.0, 0.0, 0.0]))

            def forward(s, x):
                a = F.softmax(s.alphas, dim=0)
                return a[0] * x + a[1] * s.fc1(x) + a[2] * s.fc2(x)

            def reg(s):
                a = F.softmax(s.alphas, dim=0)
                return (a[0] + a[1] - 1.0) ** 2

        m = Comp().to(dev)
        opt = optim.Adam(m.parameters(), lr=1e-3)
        sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.sldc_steps, eta_min=5e-4)
        for _ in range(self.sldc_steps):
            idx = torch.randint(0, X.size(0), (32,), generator=g).to(dev)
            loss = F.mse_loss(m(X[idx]), Y[idx]) + self.sldc_gamma2 * m.reg()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        m.eval()
        K, n = mu.size(0), 10 * d
        Z = torch.randn(n, d, generator=g).to(dev)
        mu_n, cov_n = torch.empty_like(mu), torch.empty_like(cov)
        eye = torch.eye(d, device=dev)
        with torch.no_grad():
            for c in range(K):
                s = mu[c].float().to(dev) + Z @ self._chol(cov[c]).t()
                s = m(F.normalize(s, dim=1)) * s.norm(dim=1, keepdim=True)
                mu_n[c] = s.mean(0).double().cpu()
                cov_n[c] = (torch.cov(s.t()) + 1e-3 * eye).float().cpu()
        a = F.softmax(m.alphas, dim=0).tolist()
        logging.info(f"[SLDC] task {self._cur_task} wnl map at d={d}: final mse {loss.item():.5f}, "
                     f"weights {[round(v, 3) for v in a]}")
        return mu_n, cov_n

    def _ldc_map(self, Xo, Xn, name="", eye=False):
        """LDC (official code): projector P = Linear(d, d, bias=False), default init, Adam, MSE(P(f_old), f_new).
        Returns M = P.weight^T (row convention: f_new ~ f_old @ M), float64 on cpu."""
        dev, d = self._device, Xo.size(1)
        X, Y = Xo.float().to(dev), Xn.float().to(dev)
        g = torch.Generator(device="cpu").manual_seed(4321 + self._cur_task)
        P = torch.nn.Linear(d, d, bias=False).to(dev)
        with torch.no_grad():  # nn.Linear default init (kaiming_uniform a=sqrt(5) -> U(-1/sqrt(d), 1/sqrt(d)))
            b = 1.0 / np.sqrt(d)
            W0 = torch.rand(d, d, generator=g) * 2 * b - b  # drawn in both cases: same random stream
            P.weight.copy_((torch.eye(d) if eye else W0).to(dev))
        opt = optim.Adam(P.parameters(), lr=self.ldc_lr)
        n = X.size(0)
        for _ in range(self.ldc_epochs):
            perm = torch.randperm(n, generator=g).to(dev)
            for s in range(0, n, self.ldc_bs):
                idx = perm[s:s + self.ldc_bs]
                loss = F.mse_loss(P(X[idx]), Y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            mse = F.mse_loss(P(X), Y).item()
            base = F.mse_loss(X, Y).item()
        logging.info(f"[LDC] task {self._cur_task} {name}{' eye' if eye else ''} d={d}: final mse {mse:.5f} (identity {base:.5f})")
        return P.weight.detach().t().double().cpu()

    def _sdc_shift(self, mu, Xo, Xn):
        """SDC: per-class drift = Gaussian-kernel weighted mean displacement of current-task samples."""
        Xo, Xn, mu = Xo.double(), Xn.double(), mu.double()
        d2 = torch.cdist(mu, Xo) ** 2  # K x N
        k = min(self.sdc_k, Xo.size(0))
        bw = d2.topk(k, dim=1, largest=False).values.mean(1, keepdim=True).clamp(min=1e-12)
        w = torch.exp(-(d2 - d2.min(1, keepdim=True).values) / (2 * bw))  # shift for stability
        return (w @ (Xn - Xo)) / w.sum(1, keepdim=True)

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
        if self.abl and self.drift != "none":
            names = (["proc"] if self.abl_proc else []) + ["ridge"] + [f"ridge_a{a:g}" for a in self.abl_alphas] + \
                (["sdc"] if self.abl_sdc else []) + [f"sldc_{v}" for v in self.abl_sldc] + \
                (["ldc"] if self.abl_ldc else []) + (["ldc_eye"] if self.abl_ldc_eye else [])
            full = ("fm", "fc", "xm", "xc")
            keep = {"proc": full, "ridge": full, "sdc": ("fm", "xm"), "sldc_lin": full, "sldc_wnl": full,
                    "ldc": full, "ldc_eye": full}
            if self._alts is None:
                self._alts = {n: {} for n in names}
            for n in names:
                for k in keep.get(n, ("xm", "xc")):
                    v = new[k].clone()
                    old_v = self._alts[n].get(k)
                    self._alts[n][k] = v if old_v is None else torch.cat([old_v[:K], v])

    # ------------------------------------------------------------------ classifier alignment
    def _sample(self, c, n, source, task_size, scale, stats=None):
        """n samples of class c at f (N x d, on device)."""
        if stats is not None:  # (means, covs, at) oracle / custom statistics
            mu, cov, at = stats[0][c], stats[1][c], stats[2]
        elif source == "xp":
            mu, cov, at = self._xm[c], self._xc[c], "xp"
        else:
            mu, cov, at = torch.from_numpy(self._class_means[c]), self._class_covs[c], "f"
        m = MultivariateNormal(mu.float().to(self._device), scale_tril=self._chol(cov))
        s = m.sample((n,))
        if at == "xp":
            s = self._push(s)
        if scale:
            t_id = c // task_size
            r = self.fc_scale_mu + 0.02 * (torch.rand(n, device=self._device) - 0.5)
            s = (1 / (1 + r * (self._cur_task - t_id))).unsqueeze(1) * s
        return s

    def _chol(self, cov):
        """Cholesky factor (float32, on device); same factor MultivariateNormal would use when cov is
        PD, otherwise cov is symmetrised and jittered until it is (e.g. ridge-transported covariances).
        info == 0 is not enough: for nearly singular covariances (LDC) the factor can still be rejected by
        MultivariateNormal, so its own validity test (finite, positive diagonal) is applied as well."""
        def valid(L, info):
            return info.item() == 0 and bool(torch.isfinite(L).all()) and bool((torch.diagonal(L) > 0).all())

        c = cov.float().to(self._device)
        if not bool(torch.isfinite(c).all()):
            raise ValueError("covariance has non-finite entries")
        L, info = torch.linalg.cholesky_ex(c)
        if valid(L, info):
            return L.tril()
        c = (c + c.t()) / 2
        eye = torch.eye(c.size(0), device=c.device)
        eps = 1e-6 * float(torch.diagonal(c).mean().clamp(min=1e-8))
        while True:
            L, info = torch.linalg.cholesky_ex(c + eps * eye)
            if valid(L, info):
                return L.tril()
            eps *= 10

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


    # ------------------------------------------------------------------ v4: measured accumulated drift error
    @staticmethod
    def _drift_stats(mu_hat, tr_hat, mu, tr):
        """Error of transported class means/spreads of ONE task's classes vs the real ones.
        mu_hat, mu: C x d; tr_hat, tr: C (trace of class covariance). Errors in units of tr (per-std^2).
        mu = c + kappa (mu_hat - c_hat) + (c - c_hat) + r."""
        mu_hat, mu, tr_hat, tr = mu_hat.double(), mu.double(), tr_hat.double(), tr.double()
        ch, c = mu_hat.mean(0), mu.mean(0)
        B, A = mu_hat - ch, mu - c
        w = (1.0 / tr.clamp(min=1e-12)).unsqueeze(1)  # same per-class weighting as the errors
        kap = float((w * A * B).sum() / (w * B * B).sum().clamp(min=1e-12))
        r = A - kap * B
        return dict(g=float((((mu - mu_hat) ** 2).sum(1) / tr).mean()),
                    goff=float(((c - ch) ** 2).sum() / tr.mean()),
                    gres=float(((r ** 2).sum(1) / tr).mean()),
                    kap=kap, eta=float((tr / tr_hat.clamp(min=1e-12)).mean()))

    @staticmethod
    def _class_stats(X, Y, classes):
        mu = torch.stack([X[Y == c].double().mean(0) for c in classes])
        tr = torch.stack([((X[Y == c].double() - mu[i]) ** 2).sum(1).mean() for i, c in enumerate(classes)])
        return mu, tr

    @torch.no_grad()
    def _drift_profile(self, old):
        """At the start of task t (before training): x' of the current task's images under the stored
        backbones theta_j (j < t-1) pushed through the stored maps j+1..t-1 vs their real x' under
        theta_{t-1} (= old). These classes are untrained under all of them, like old classes."""
        t = self._cur_task
        cn = self._network.convnet
        Xn, Y = old[1], old[2]
        classes = torch.unique(Y).tolist()
        mu_n, tr_n = self._class_stats(Xn, Y, classes)
        prof = {}
        if self._snaps:
            cur = {k: v.detach().to("cpu", copy=True) for k, v in cn.state_dict().items()}
            loader = self._loader(self._known_classes, self._total_classes)
            try:
                for j in sorted(self._snaps):
                    if j >= t - 1:
                        continue
                    sd = torch.load(self._snaps[j], map_location="cpu")
                    cn.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
                    del sd
                    _, Xj, Yj = self._extract_both(loader)
                    assert torch.equal(Yj, Y)
                    Xj = Xj.double()
                    for i in range(j + 1, t):
                        m, m2, A = self._xmaps[i]
                        Xj = m2 + (Xj - m) @ A
                    mu_h, tr_h = self._class_stats(Xj, Y, classes)
                    prof[t - 1 - j] = self._drift_stats(mu_h, tr_h, mu_n, tr_n)
            finally:
                cn.load_state_dict(cur)
        if prof:
            self._prof = prof
        for k in sorted(prof):
            logging.info(f"[HEADS] task {t} measured drift error, age {k}: " +
                         ", ".join(f"{n} {v:.4f}" for n, v in prof[k].items()))
        # snapshot theta_{t-1} for later measurements
        if self._snapdir is None:
            self._snapdir = tempfile.mkdtemp(prefix="lbr_snap_", dir=os.environ.get("LBR_SNAPDIR"))
        f = os.path.join(self._snapdir, f"theta_{t - 1}.pt")
        torch.save({k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
                    for k, v in cn.state_dict().items()}, f)
        self._snaps[t - 1] = f
        while len(self._snaps) > self.dacc_snaps:
            os.remove(self._snaps.pop(min(self._snaps)))

    def _age_params(self, k):
        """Drift-error stats for a class transported k times (k >= 1), from the latest profile;
        ages beyond the measured range are extrapolated from the oldest measured age."""
        if k <= 0:
            return dict(g=0.0, goff=0.0, gres=0.0, kap=1.0, eta=1.0)
        if not self._prof:  # task 1: no multi-step measurement yet -> one-step LOCO error
            r = sum(self._rho.get(i, 0.0) for i in range(max(1, self._cur_task - k + 1), self._cur_task + 1))
            return dict(g=r, goff=0.0, gres=r, kap=1.0, eta=1.0)
        if k in self._prof:
            return self._prof[k]
        m = max(a for a in self._prof if a < k)
        p, f = self._prof[m], k / m
        return dict(g=p["g"] * f, goff=p["goff"] * f, gres=p["gres"] * f,
                    kap=float(np.exp(np.log(max(p["kap"], 1e-3)) * f)),
                    eta=float(np.exp(np.log(max(p["eta"], 1e-3)) * f)))

    @torch.no_grad()
    def _dsim_samples(self, systematic):
        """Validation f-samples with the measured accumulated error. Per world, class c of old task tau
        (age k = cur - tau): x' = c_tau + kappa (mu_c - c_tau) + L_c (sqrt(goff) z_tau + sqrt(gres) z_c)
        + sqrt(eta) L_c z  (systematic), or x' = mu_c + sqrt(g) L_c z_c + L_c z (isotropic, dacc)."""
        T, d, W, n = self._total_classes, self.feature_dim, self.dcal_worlds, self.dcal_npc
        b = self._task_bounds()
        Fs, Ys = [], []
        for tau in range(self._cur_task + 1):
            p = self._age_params(self._cur_task - tau)
            ctr = self._xm[b[tau]:b[tau + 1]].mean(0).float().to(self._device)
            z_task = torch.randn(W, 1, d, device=self._device)
            for c in range(b[tau], b[tau + 1]):
                cov = self._xc[c].double().to(self._device)
                L, info = torch.linalg.cholesky_ex(cov)
                if info.item() != 0:
                    L = torch.linalg.cholesky(cov + torch.eye(d, dtype=cov.dtype, device=cov.device) * 1e-3)
                L = L.float()
                mu = self._xm[c].float().to(self._device)
                z_c = torch.randn(W, 1, d, device=self._device)
                z = torch.randn(W, n, d, device=self._device)
                if systematic:
                    x = ctr + p["kap"] * (mu - ctr) + (p["goff"] ** 0.5 * z_task + max(p["gres"], 0.0) ** 0.5 * z_c) @ L.t() \
                        + p["eta"] ** 0.5 * (z @ L.t())
                else:
                    x = mu + (max(p["g"], 0.0) ** 0.5 * z_c + z) @ L.t()
                Fs.append(self._push(x.reshape(W * n, d)).float())
                Ys.append(torch.full((W * n,), c, device=self._device, dtype=torch.long))
        return torch.cat(Fs), torch.cat(Ys)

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

    def _abl_variants(self):
        """CA settings of the ablation heads (name -> _ca_loop kwargs). f heads use SLCA++'s feature
        shrink (as SLCA++), x' heads do not (as the v1 core)."""
        if not self.abl or self._alts is None or self.drift == "none":
            return {}
        S, A = self._stale, self._alts
        out = {"f_stale": dict(source="f", scale=True, stats=(S["fm"], S["fc"], "f")),
               "xp_stale": dict(source="xp", scale=False, stats=(S["xm"], S["xc"], "xp"))}
        for n, R in A.items():
            tag = "_" + n
            if "fm" in R:
                out["f" + tag] = dict(source="f", scale=True, stats=(R["fm"], R.get("fc", S["fc"]), "f"))
            out["xp" + tag] = dict(source="xp", scale=False, stats=(R["xm"], R.get("xc", S["xc"]), "xp"))
        return out

    def _dcal_rules(self):
        return ["dcal"] + (["dacc", "dsys"] if self.dacc and self.drift != "none" else [])

    def _heads_step(self, data_manager):
        """Evaluate CA modes x inference-scale rules on the current backbone (see docstring)."""
        T, t = self._total_classes, self._cur_task
        Fte, _, Yte = self._extract_both(self._loader(0, T, "test"))
        fc = self._network.fc
        res, info = {}, []
        if t == 0 or fc.scales is None:
            a = self._acc(fc, Fte, Yte)
            names = [f"{m}/{r}" for m in ("xp", "xps")
                     for r in ["heur", "none"] + [f"mu{v:g}" for v in self.heads_mu] + self._dcal_rules()]
            res = {k: a for k in names + [f"abl/{v}/{r}" for v in self._abl_variants() for r in ("heur", "none")]}
        else:
            main_state = copy.deepcopy(fc.state_dict())
            main_mode = "xps" if self.xp_scale else "xp"
            gamma = self._gamma()
            vals = {"dcal": self._dcal_samples(gamma)}
            if self.dacc:
                vals["dacc"] = self._dsim_samples(False)
                vals["dsys"] = self._dsim_samples(True)
            n_old = len(fc.heads) - 1
            for mode in ("xp", "xps"):
                if mode == main_mode and self.ca_source == "xp" and not self.calib:
                    fc.load_state_dict(main_state)
                    fc.update_scale()  # reported head may have inf_scale none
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
                for name, (Fs, Ys) in vals.items():
                    self._set_scales(fc, heur)
                    sc = self._fit_scales(fc, Fs, Ys)
                    self._set_scales(fc, sc + [1.0])
                    res[f"{mode}/{name}"] = self._acc(fc, Fte, Yte)
                    info.append(f"{mode}/{name} scales {[round(v, 3) for v in sc]}")
            if self.abl:
                for v, kw in self._abl_variants().items():
                    fc.load_state_dict(fc.old_state_dict)
                    try:
                        self._ca_loop(fc, self.task_sizes[0], **kw)
                    except Exception as e:  # one broken compensator must not stop the other heads
                        logging.info(f"[HEADS] task {t} abl/{v} failed: {repr(e)[:200]}")
                        res[f"abl/{v}/heur"] = res[f"abl/{v}/none"] = float("nan")
                        continue
                    fc.update_scale()
                    res[f"abl/{v}/heur"] = self._acc(fc, Fte, Yte)
                    self._set_scales(fc, [1.0] * len(fc.scales))
                    res[f"abl/{v}/none"] = self._acc(fc, Fte, Yte)
            fc.load_state_dict(main_state)
            b = self._task_bounds()
            info.append("gamma per task " + str([round(gamma[b[k]].item(), 4) for k in range(t + 1)]))
            if self.dacc:
                for tau in range(t):
                    p = self._age_params(t - tau)
                    info.append(f"dsys task {tau} (age {t - tau}) " + ", ".join(f"{n} {v:.4f}" for n, v in p.items()))
        if self.drift_log:
            try:
                dl = self._drift_log()
                logging.info(f"[DRIFT] task {t} per-std error of stored means: " +
                             " | ".join(f"{k} {v:.4f}" for k, v in dl.items()))
                res.update({f"drift/{k}": v * 100 for k, v in dl.items()})  # x100 so 2 decimals keep 4
            except Exception as e:
                logging.info(f"[DRIFT] failed: {e!r}")
                self.drift_log = False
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
        if self.drift != "none":
            b, t = self._task_bounds(), self._cur_task
            for tau in range(t):
                cl = list(range(b[tau], b[tau + 1]))
                tr_h = torch.stack([torch.diagonal(self._xc[c].double()).sum() for c in cl])
                tr_r = torch.stack([torch.diagonal(rx_c[c].double()).sum() for c in cl])
                st = self._drift_stats(self._xm[cl], tr_h, rx_m[cl], tr_r)
                pr = self._age_params(t - tau)
                logging.info(f"[DIAG] drift error x' task {tau} (age {t - tau}): TRUE " +
                             ", ".join(f"{n} {v:.4f}" for n, v in st.items()) + " | PRED " +
                             ", ".join(f"{n} {v:.4f}" for n, v in pr.items()))
        fc = self._network.fc
        if fc.scales is not None:
            keep = [s.weight.item() for s in fc.scales]
            sc = self._fit_scales(fc, Ftr.to(self._device).float(), Ytr.to(self._device))
            self._set_scales(fc, sc + [1.0])
            logging.info(f"[DIAG] orcal (scales fitted on real train f of all classes, oracle): "
                         f"{self._acc(fc, Fte, Yte):.2f}, scales {[round(v, 3) for v in sc]}")
            self._set_scales(fc, keep)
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

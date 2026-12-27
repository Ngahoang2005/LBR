"""Extra heads for the official SLDC code: our ridge drift map, at f and at x'.

Imported first by main_sldc.py (sldc_official_kaggle.py --ridge adds the import to the run copy). Nothing
in the SLDC training, its compensators or its classifier refinement changes; the extra heads reuse the
same before/after features of the current-task data (SLDC's train loader), the same cached Gaussian
noise and the same train_classifier_with_cached_samples, so they differ from beta_1/beta_2 only in the
drift map (and, for x', in where the Gaussians are stored).

  ridge_f : class Gaussians at f, moved by the ridge map fitted on (f_before, f_after)
  ridge_xp: class Gaussians at x' (CLS token entering blocks[-1].norm2), moved by the ridge map fitted
            on (x'_before, x'_after); classifier samples are pushed to f through the current last-block
            MLP and final norm (the LBR method)

Ridge map (as kaggle/slca/slca_lbr.py _fit_map): centred X, Y; lam = alpha * ||Xc||^2 / d;
A = I + (Xc'Xc + lam I)^-1 Xc'(Yc - Xc); mu <- m_Y + (mu - m_X) A; Sigma <- A' Sigma A. alpha = 1.0
(env RIDGE_ALPHA).
"""
import copy
import logging
import os

import torch
import torch.nn.functional as F

import models.sldc as S
import models.sldc_modules as M

ALPHA = float(os.environ.get("RIDGE_ALPHA", "1.0"))


def fit_map(X, Y, alpha=ALPHA):
    X, Y = X.double(), Y.double()
    m, m2 = X.mean(0), Y.mean(0)
    Xc, Yc = X - m, Y - m2
    d = X.size(1)
    lam = alpha * (Xc ** 2).sum() / d
    I = torch.eye(d, dtype=X.dtype, device=X.device)
    A = I + torch.linalg.solve(Xc.t() @ Xc + lam * I, Xc.t() @ (Yc - Xc))
    return m, m2, A


def transport(stats, X, Y, dev):
    m, m2, A = fit_map(X.to(dev), Y.to(dev))
    res = ((Y.to(dev).double() - (m2 + (X.to(dev).double() - m) @ A)) ** 2).sum(1).mean() / (
        (Y.to(dev).double() - Y.to(dev).double().mean(0)) ** 2).sum(1).mean()
    out = {}
    for c, g in stats.items():
        mu = m2 + (g.mean.to(dev).double() - m) @ A
        cov = A.t() @ g.cov.to(dev).double() @ A
        cov = (cov + cov.t()) / 2
        out[c] = M.GaussianStatistics(mu.float(), cov.float())
    return out, res.item()


def _xp_hook(model, store):
    def hook(mod, inp):
        store.append(inp[0][:, 0].detach().float().cpu())
    return model.blocks[-1].norm2.register_forward_pre_hook(hook)


_orig_init = M.SLDC_Drift_Compensator.__init__


def _init(self, args):
    _orig_init(self, args)
    self.ridge_f_stats, self.ridge_xp_stats = {}, {}
    self.ridge_f_fc = self.ridge_xp_fc = None
    self._xp_cache = None
    self._model_after = None


@torch.no_grad()
def _extract(self, model_before, model_after, data_loader):
    """Same as the official extract_features_before_after, plus x' of both models."""
    model_before, model_after = model_before.to(self.device), model_after.to(self.device)
    model_before.eval(); model_after.eval()
    xb, xa = [], []
    hb, ha = _xp_hook(model_before, xb), _xp_hook(model_after, xa)
    fb, fa, tg, ix = [], [], [], []
    try:
        for idx, inputs, targets in data_loader:
            inputs = inputs.to(self.device)
            fb.append(model_before.forward_features(inputs).cpu())
            fa.append(model_after.forward_features(inputs).cpu())
            tg.append(targets)
            ix.append(idx)
    finally:
        hb.remove(); ha.remove()
    ix = torch.cat(ix)  # same reordering as the official code
    self._xp_cache = (torch.cat(xb)[ix], torch.cat(xa)[ix])
    self._model_after = model_after
    return torch.cat(fb)[ix], torch.cat(fa)[ix], torch.cat(tg)[ix]


_orig_update = M.SLDC_Drift_Compensator.update_stats


def _update(self, task_id, model_before, model_after, data_loader):
    _orig_update(self, task_id, model_before, model_after, data_loader)
    fb, fa, tg = self._ridge_feats
    xb, xa = self._xp_cache
    if task_id > 0:
        self.ridge_f_stats, rf = transport(self.ridge_f_stats, fb, fa, self.device)
        self.ridge_xp_stats, rx = transport(self.ridge_xp_stats, xb, xa, self.device)
        logging.info(f"[RIDGE] task {task_id} alpha {ALPHA}: map residual/var f {rf:.4f}, x' {rx:.4f}")
    self.ridge_f_stats.update(self.compute_class_statistics(fa, tg))
    self.ridge_xp_stats.update(self.compute_class_statistics(xa, tg))


def _extract_keep(self, model_before, model_after, data_loader):
    out = _extract(self, model_before, model_after, data_loader)
    self._ridge_feats = out
    return out


class _Pushed(torch.nn.Module):
    """fc applied to x' samples pushed to f through the current last block MLP and final norm."""
    def __init__(self, fc, vit):
        super().__init__()
        self.fc, self.vit = fc, vit

    def forward(self, x):
        self.vit.eval()
        blk = self.vit.blocks[-1]
        with torch.no_grad():
            f = self.vit.pre_logits(self.vit.norm(x + blk.mlp(blk.norm2(x))))
        return self.fc(f)


_orig_refine = M.SLDC_Drift_Compensator.refine_classifiers


def _refine(self, fc, task_id):
    out = _orig_refine(self, fc, task_id)
    # keep the random stream of the official heads unchanged in later tasks
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    self.ridge_f_fc = self.train_classifier_with_cached_samples(copy.deepcopy(fc), self.ridge_f_stats)
    vit = self._model_after
    vit.eval()
    self.ridge_xp_fc = self.train_classifier_with_cached_samples(_Pushed(copy.deepcopy(fc), vit), self.ridge_xp_stats).fc
    torch.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    return out


_orig_eval = S.SLDC.eval_task


@torch.no_grad()
def _eval(self):
    res = _orig_eval(self)
    comp = self.sldc_compensator
    self._network.eval()
    correct, total = {"ridge_f": 0, "ridge_xp": 0}, 0
    for _, inputs, targets in self.test_loader:
        f = self._network.convnet(inputs.to(self._device))["features"]
        t = targets.to(self._device)
        total += t.numel()
        correct["ridge_f"] += (comp.ridge_f_fc(f).argmax(1) == t).sum().item()
        correct["ridge_xp"] += (comp.ridge_xp_fc(f).argmax(1) == t).sum().item()
    a = {k: 100.0 * v / total for k, v in correct.items()}
    logging.info(f"Task {self._cur_task} Extra Evaluation Results: Ridge F Acc: {a['ridge_f']:.2f}% | "
                 f"Ridge XP Acc: {a['ridge_xp']:.2f}%")
    res.update(a)
    return res


M.SLDC_Drift_Compensator.__init__ = _init
M.SLDC_Drift_Compensator.extract_features_before_after = _extract_keep
M.SLDC_Drift_Compensator.update_stats = _update
M.SLDC_Drift_Compensator.refine_classifiers = _refine
S.SLDC.eval_task = _eval

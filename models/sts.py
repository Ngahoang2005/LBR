"""STS (Self-Tracking Statistics): bu drift cho thong ke lop cu (mean + covariance), thay SDC. Theo bao cao V2.

Mot lan o cuoi moi task, tren mot tang dac trung (f hoac x'):
  1. Dau task: F = vi tri anh train moi qua model cu. Buoc E cua mo hinh tron
       p(v) = sum_c (1 - pi0)/K N(v; mu_c, S_pool) + pi0 N(v; mu0, S0)
     (S_pool = trung binh Sigma_c + ridge tb duong cheo, nhu LDA; (mu0, S0) khop tren chinh anh moi)
     -> responsibility r (n x K), khoi luong N_c. Lop co N_c < min_mass: mau doi khang (chi o tang f, ham ngoai).
  2. Cuoi task: F' = cung tap do qua model moi.
     - Anh xa chung Procrustes: F' ~ m' + (F - m) R, R truc giao, co ve I bang alpha * |Xc|^2 / d;
       alpha chon bang split-half (nua anh moi lop moi khop, nua con lai do sai so).
     - Buoc E bam: r <- (1 - eta) r + eta r_new, r_new la buoc E tren F' voi thong ke da van chuyen tam.
     - Dich rieng tung lop (N_c >= min_mass): d_loc = Dbar_c + (mu_c - xbar_c) B (B = R - I, trong so r),
       co ve d_glob = m' + (mu_c - m) R - mu_c bang n0 mau gia theo n_eff = (sum r)^2 / sum r^2.
     - Van chuyen: mu_c += d_c, Sigma_c <- R^T Sigma_c R.
Tat ca tinh bang float64; khong dung RNG.
"""
import logging

import torch

DEFAULTS = {
    "sts_eta": 0.3, "sts_bg_prior": 0.5, "sts_min_mass": 5.0, "sts_n0": 50.0, "sts_cov": True,
    "sts_alphas": [0.01, 0.1, 1.0, 10.0, 100.0], "sts_estep": "tracked",
    "sts_adv": True, "sts_adv_k": 16, "sts_adv_steps": 10, "sts_adv_step": 2.0 / 255,
}


def sts_config(args):
    cfg = {k: args.get(k, v) for k, v in DEFAULTS.items()}
    assert args.get("sts_freq", "end") == "end", "chi ho tro sts_freq = end"
    cfg["sts_map"] = args.get("sts_map", "procrustes")
    assert cfg["sts_map"] in ("procrustes", "ridge"), cfg["sts_map"]
    assert cfg["sts_estep"] in ("tracked", "fixed"), cfg["sts_estep"]
    return cfg


def ridge_cov(S):
    """S + tb(diag S) I (ridge kieu LDA)."""
    d = S.size(-1)
    return S + torch.diagonal(S).mean() * torch.eye(d, dtype=S.dtype, device=S.device)


def pooled_cov(covs, device, chunk=32):
    """S_pool = ridge(trung binh Sigma_c). covs: K x d x d (CPU)."""
    K, d, _ = covs.shape
    acc = torch.zeros(d, d, dtype=torch.float64, device=device)
    for i in range(0, K, chunk):
        acc += covs[i:i + chunk].to(device, torch.float64).sum(0)
    return ridge_cov(acc / K)


class Mixture:
    """K thanh phan lop (chung S_pool) + 1 thanh phan nen (mu0, S0) khop tren tap do."""

    def __init__(self, mu, S_pool, X_bg, pi0):
        self.mu = mu
        self.L = torch.linalg.cholesky(S_pool)
        self.logdet = 2 * torch.log(torch.diagonal(self.L)).sum()
        self.mu0 = X_bg.mean(0)
        S0 = ridge_cov(torch.cov(X_bg.t()))
        self.L0 = torch.linalg.cholesky(S0)
        self.logdet0 = 2 * torch.log(torch.diagonal(self.L0)).sum()
        self.pi0 = pi0

    def maha(self, X, chunk=64):
        """Khoang cach Mahalanobis binh phuong (n x K) theo S_pool."""
        Z = torch.linalg.solve_triangular(self.L, X.t(), upper=False).t()           # n x d
        M = torch.linalg.solve_triangular(self.L, self.mu.t(), upper=False).t()     # K x d
        return torch.cdist(Z, M) ** 2

    def log_joint(self, X):
        """log p(v, k) (n x (K + 1)); cot cuoi la nen."""
        K = self.mu.size(0)
        lc = -0.5 * (self.maha(X) + self.logdet) + torch.log(torch.tensor((1 - self.pi0) / K, dtype=X.dtype))
        Z0 = torch.linalg.solve_triangular(self.L0, (X - self.mu0).t(), upper=False).t()
        l0 = -0.5 * ((Z0 ** 2).sum(1) + self.logdet0) + torch.log(torch.tensor(self.pi0, dtype=X.dtype))
        return torch.cat([lc, l0[:, None]], 1)

    def resp(self, X):
        """(r lop n x K, chi so thanh phan co xac suat lon nhat, K = nen)."""
        P = torch.softmax(self.log_joint(X), 1)
        return P[:, :-1], P.argmax(1)


def half_split(y):
    """Mat na nua A: trong moi lop, cac anh o vi tri chan (theo thu tu co dinh)."""
    A = torch.zeros(len(y), dtype=torch.bool)
    for c in torch.unique(y):
        idx = torch.nonzero(y == c).squeeze(1)
        A[idx[0::2]] = True
    return A


def procrustes(X, Y, alpha):
    """R truc giao toi da hoa tr(R^T (Xc^T Yc + alpha |Xc|^2/d I)); tra (m, m', R)."""
    m, m2 = X.mean(0), Y.mean(0)
    Xc, Yc = X - m, Y - m2
    d = X.size(1)
    M = Xc.t() @ Yc + alpha * (Xc ** 2).sum() / d * torch.eye(d, dtype=X.dtype, device=X.device)
    U, _, Vh = torch.linalg.svd(M)
    return m, m2, U @ Vh


def ridge_map(X, Y, alpha):
    """Anh xa tuyen tinh co co ve I: A = I + (Xc^T Xc + lam I)^{-1} Xc^T (Yc - Xc), lam = alpha |Xc|^2/d.
    Procrustes la truong hop rieng khi buoc A truc giao. Tra (m, m', A)."""
    m, m2 = X.mean(0), Y.mean(0)
    Xc, Yc = X - m, Y - m2
    d = X.size(1)
    lam = alpha * (Xc ** 2).sum() / d
    G = Xc.t() @ Xc + lam * torch.eye(d, dtype=X.dtype, device=X.device)
    A = torch.eye(d, dtype=X.dtype, device=X.device) + torch.linalg.solve(G, Xc.t() @ (Yc - Xc))
    return m, m2, A


def fit_map(X, Y, alpha, kind):
    return procrustes(X, Y, alpha) if kind == "procrustes" else ridge_map(X, Y, alpha)


def choose_alpha(X, Y, A, alphas, kind="procrustes"):
    """Split-half: khop tren A du doan B va nguoc lai, chon alpha co tong sai so nho nhat."""
    errs = []
    for a in alphas:
        e = 0.0
        for fit, ev in ((A, ~A), (~A, A)):
            m, m2, R = fit_map(X[fit], Y[fit], a, kind)
            e += float(((m2 + (X[ev] - m) @ R - Y[ev]) ** 2).sum())
        errs.append(e)
    i = min(range(len(alphas)), key=lambda j: errs[j])
    return alphas[i], errs


def initial_resp(X, mu, covs, cfg, device):
    """Buoc E dau task tren tap do X (qua model cu). Tra (r, mixture)."""
    mix = Mixture(mu, pooled_cov(covs, device), X, float(cfg["sts_bg_prior"]))
    r, _ = mix.resp(X)
    return r, mix


@torch.no_grad()
def sts_update(X, Y, y_real, n_real, mu, covs, cfg, device, r0=None, tag=""):
    """Bu drift tren mot tang. X, Y: tap do (n x d) qua model cu / moi (n_real anh that dau, sau do mau doi khang);
    y_real: nhan cua anh that; mu: K x d (float64); covs: K x d x d (CPU, float32).
    r0: responsibility dau task (n x K) neu da tinh (co mau doi khang). Tra (mu moi, covs moi, info)."""
    X, Y = X.to(device, torch.float64), Y.to(device, torch.float64)
    mu = torch.as_tensor(mu, dtype=torch.float64).to(device)
    K, d = mu.shape
    if r0 is None:
        r0, _ = initial_resp(X, mu, covs, cfg, device)
    r = r0.to(device, torch.float64)

    A = half_split(y_real).to(device)
    Xr, Yr = X[:n_real], Y[:n_real]
    alpha, errs = choose_alpha(Xr, Yr, A, [float(a) for a in cfg["sts_alphas"]], cfg["sts_map"])
    m, m2, R = fit_map(X, Y, alpha, cfg["sts_map"])
    B = R - torch.eye(d, dtype=R.dtype, device=device)
    n0, min_mass = float(cfg["sts_n0"]), float(cfg["sts_min_mass"])

    def shifts(r):
        d_glob = m2 + (mu - m) @ R - mu
        N = r.sum(0)
        ok = N >= min_mass
        Ns = N.clamp_min(1e-12)
        xbar = (r.t() @ X) / Ns[:, None]
        Dbar = (r.t() @ (Y - X)) / Ns[:, None]
        d_loc = Dbar + (mu - xbar) @ B
        neff = N ** 2 / (r ** 2).sum(0).clamp_min(1e-12)
        w = (neff / (neff + n0))[:, None]
        dc = torch.where(ok[:, None], w * d_loc + (1 - w) * d_glob, d_glob)
        return dc, N, ok, neff

    dc, N, ok, neff = shifts(r)
    if cfg["sts_estep"] == "tracked":
        # buoc E tren F' voi thong ke da van chuyen tam, roi tron voi r cu
        covs_t = torch.einsum("ji,kjl,lm->kim", R.cpu(), covs.double(), R.cpu()).float() if cfg["sts_cov"] else covs
        mix_new = Mixture(mu + dc, pooled_cov(covs_t, device), Y, float(cfg["sts_bg_prior"]))
        r_new, _ = mix_new.resp(Y)
        eta = float(cfg["sts_eta"])
        r = (1 - eta) * r + eta * r_new
        dc, N, ok, neff = shifts(r)

    mu_new = (mu + dc).cpu()
    if cfg["sts_cov"]:
        Rc = R.cpu()
        covs_new = torch.empty_like(covs)
        for i in range(0, K, 32):
            covs_new[i:i + 32] = (Rc.t() @ covs[i:i + 32].double() @ Rc).float()
    else:
        covs_new = covs
    info = {"alpha": alpha, "rot": float(torch.linalg.matrix_norm(B)), "n_ok": int(ok.sum()), "K": K,
            "mass_med": float(N.median()), "neff_med": float(neff.median()),
            "shift": float(dc.norm(dim=1).mean()), "norm_mu": float(mu.norm(dim=1).mean()),
            "n": X.size(0), "n_real": n_real}
    logging.info("[STS%s] " + cfg["sts_map"] + " alpha %g (sai so split-half %s), |R - I|_F %.4f, lop du khoi luong %d / %d (N_c median %.2f, "
                 "n_eff median %.2f), |d_c| tb %.4f, |mu| tb %.2f, tap do %d (%d that)", tag, alpha,
                 " ".join("%.4g" % e for e in errs), info["rot"], info["n_ok"], K, info["mass_med"], info["neff_med"],
                 info["shift"], info["norm_mu"], info["n"], n_real)
    return mu_new, covs_new, info


def adversarial_probes(net, images, F_old, mu, covs, cfg, device, batch=32):
    """Mau doi khang cho lop thieu du lieu (N_c < min_mass) o tang f, qua model cu `net` (eval, dong bang).
    images: anh train moi (n x 3 x H x W, CPU, [0, 1], transform test); F_old: f cua chung qua model cu.
    Voi moi lop thieu: k anh gan mu_c nhat (Mahalanobis S_pool), 10 buoc dau-gradient giam Mahalanobis toi mu_c;
    giu mau ma buoc E gan dung lop c. Tra (anh doi khang CPU half, nhan lop, r0 cua tap do day du, so lop thieu)."""
    X = F_old.to(device, torch.float64)
    mu = torch.as_tensor(mu, dtype=torch.float64).to(device)
    r, mix = initial_resp(X, mu, covs, cfg, device)
    low = torch.nonzero(r.sum(0) < float(cfg["sts_min_mass"])).squeeze(1)
    if len(low) == 0 or not cfg["sts_adv"]:
        return None, None, r, len(low)
    k, steps, step = int(cfg["sts_adv_k"]), int(cfg["sts_adv_steps"]), float(cfg["sts_adv_step"])
    D = mix.maha(X)                                                     # n x K
    k = min(k, X.size(0))
    near = D[:, low].topk(k, dim=0, largest=False).indices.t()          # |low| x k
    Linv = torch.linalg.inv(mix.L).float()                              # S_pool^{-1} = Linv^T Linv
    cls = low[:, None].expand(-1, k).reshape(-1)
    src = near.reshape(-1).cpu()
    was = net.training
    net.eval()
    out = []
    for i in range(0, len(src), batch):
        x = images[src[i:i + batch]].to(device).float()
        target = mu[cls[i:i + batch]].float()
        for _ in range(steps):
            x.requires_grad_(True)
            with torch.enable_grad():
                f = net.extract_vector(x)
                z = (f - target) @ Linv.t()
                loss = (z ** 2).sum()
                g, = torch.autograd.grad(loss, x)
            x = (x.detach() - step * g.sign()).clamp_(0, 1)
        out.append(x.detach().half().cpu())
    net.train(was)
    x_adv = torch.cat(out)
    with torch.no_grad():
        f_adv = torch.cat([net.extract_vector(x_adv[i:i + 64].to(device).float()).double()
                           for i in range(0, len(x_adv), 64)])
        _, arg = mix.resp(f_adv)
    keep = (arg == cls.to(device)).cpu()
    logging.info("[STS f] %d lop thieu khoi luong (< %g): %d mau doi khang, giu %d (buoc E gan dung lop)", len(low),
                 float(cfg["sts_min_mass"]), len(src), int(keep.sum()))
    if keep.sum() == 0:
        return None, None, r, len(low)
    f_keep = f_adv[keep.to(device)]
    r_adv, _ = mix.resp(f_keep)
    return x_adv[keep], f_keep.cpu(), torch.cat([r, r_adv]), len(low)

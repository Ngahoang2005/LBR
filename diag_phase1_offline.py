"""Giai doan 1: so sanh offline cac cach replay / bo phan loai tren dump cua diag_dump (khong anh huong run that).

Moi task t > 0 (backbone co dinh = mang sau khi train task t, truoc CA), cung W0 / kappa / sieu tham so CA / seed:
  noCA      head sau khi train task, chua CA
  Gf        CA bang f ~ N(mu_f, Sigma_f) da luu (replay o f, kieu RSIAT)
  v2        CA bang x' ~ N(mu', Sigma') day qua khoi cuoi                       (a) x' so voi f
  4b        v2 + khop moment voi Gauss o f (run that)
  ens_v2Gf  z-score(head v2) va z-score(head Gf), 0.5/0.5                        (b) ensemble hai head
  ens_age   nhu tren nhung trong so head x' cho lop c = 1 - tuoi_c / t (lop moi 1, lop cu nhat 0)
  mix_rel   moi lop lay mau tu x' (day) voi xac suat w_c = exp(-r_c / median r), con lai tu Gauss f;    (c)
            r_c = |m_push,c - mu_f,c| / |mu_f,c| (do lech giua hai bo nho = do tin cay troi)
  mix_age   nhu tren, w_c = 1 - tuoi_c / t
  pm_half   khop moment mot phan: f = 0.5 f_khop + 0.5 f_day                                           (d)
  pm_age    f = l_c f_khop + (1 - l_c) f_day, l_c = 0.5 + 0.5 tuoi_c / t
  lda       LDA tu thong ke f (mean lop, cov gop + tb duong cheo * I), nhu eval_ens_lda                 (e)
  rp_Gf     random projection (ReLU, M chieu) + ridge, tinh dang dong tu mau Gauss f; lambda chon tren
            mau gia giu lai (khong dung test)
  rp_4b     nhu tren, mau tu replay 4b
  ens_4bL   z(4b) + z(lda)                                                                                (f)
  ens_3     z(v2) + z(Gf) + z(lda)
  ens_4bRP  z(4b) + z(rp_4b)
  orReal    CA bang f THAT cua anh train (can tren cua moi replay)
Ghi tong / lop cu / lop moi cho tung task, TB qua task > 0 va task cuoi; luu JSON.
Dung: python diag_phase1_offline.py <thu muc dump> <file json ra> [--rp-dim 4096] [--skip-oracle]
"""
import argparse
import glob
import json
import math
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from models.lbr import head_from_xprime, moment_match_maps  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"


def vit_of(D):
    v = torch.nn.Module()
    v.blocks = torch.nn.ModuleList([D["blk"]])
    v.norm = D["norm"]
    return v.to(dev).eval()


def chol(S, rel=1e-4):
    out = torch.empty_like(S, device=dev)
    for i in range(0, S.size(0), 32):
        s = S[i:i + 32].to(dev, torch.float64)
        I = torch.eye(s.size(-1), dtype=s.dtype, device=dev)
        j = rel * torch.diagonal(s, dim1=-2, dim2=-1).mean(-1)[:, None, None]
        out[i:i + 32] = torch.linalg.cholesky(s + j * I).float()
    return out


# ------------------------------------------------------------------ bo sinh f gia: f(i, j, B, gen) -> (j-i) x B x d
def gauss(MU, L):
    def s(i, j, B, gen):
        Z = torch.randn(j - i, B, MU.size(1), device=dev, generator=gen)
        return MU[i:j, None, :] + torch.einsum("cij,cnj->cni", L[i:j], Z)
    return s


def push(vit, MU, L):
    g = gauss(MU, L)

    def s(i, j, B, gen):
        X = g(i, j, B, gen)
        with torch.no_grad():
            return head_from_xprime(vit, X.reshape(-1, X.size(-1))).float().reshape(j - i, B, -1)
    return s


def matched(vit, MU, L, MUf, mpf, Tm, lam=None):
    """lam None -> 4b; lam (C,) -> lam_c * f_khop + (1 - lam_c) * f_day."""
    p = push(vit, MU, L)

    def s(i, j, B, gen):
        Fp = p(i, j, B, gen)
        Fm = MUf[i:j, None, :] + torch.bmm(Fp - mpf[i:j, None, :], Tm[i:j])
        if lam is None:
            return Fm
        l = lam[i:j, None, None]
        return l * Fm + (1 - l) * Fp
    return s


def mixture(sa, sb, w):
    """Moi mau cua lop c lay tu sa voi xac suat w_c, con lai tu sb."""
    def s(i, j, B, gen):
        A, Bm = sa(i, j, B, gen), sb(i, j, B, gen)
        u = torch.rand(j - i, B, 1, device=dev, generator=gen) < w[i:j, None, None]
        return torch.where(u, A, Bm)
    return s


def real(Fr, yr, C):
    idx = [torch.nonzero(yr == c).flatten().to(dev) for c in range(C)]
    Fr = Fr.to(dev)

    def s(i, j, B, gen):
        return torch.stack([Fr[idx[c][torch.randint(len(idx[c]), (B,), device=dev, generator=gen)]]
                            for c in range(i, j)])
    return s


def train_ca(W0, sample, kap, a, gen, C, chunk=16):
    """Giong train_ca_push (cung SGD + cosine, kappa, batch, epoch), f gia lay tu sample."""
    d, B = W0.size(1), int(a.get("samples", 256))
    W = W0.clone().to(dev).requires_grad_(True)
    opt = torch.optim.SGD([W], lr=a["init_lr"], momentum=0.9, weight_decay=a["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a["ca_epochs"])
    Y_all = torch.arange(C, device=dev).repeat_interleave(B)
    for _ in range(a["ca_epochs"]):
        with torch.no_grad():
            Fx = torch.empty(C, B, d, device=dev)
            for i in range(0, C, chunk):
                j = min(C, i + chunk)
                Fx[i:j] = sample(i, j, B, gen)
            if kap is not None:
                Fx = Fx + (kap.to(Fx) - 1.0)[:, None, None] * Fx.mean(1, keepdim=True)
            p = torch.randperm(C * B, device=dev, generator=gen)
            X = F.normalize(Fx.reshape(C * B, d)[p], dim=-1)
            Y = Y_all[p]
            del Fx
        for i in range(C):
            x, y = X[i * B:(i + 1) * B], Y[i * B:(i + 1) * B]
            loss = F.cross_entropy(a["scale"] * F.linear(x, F.normalize(W, dim=-1)), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sch.step()
    return W.detach()


# ------------------------------------------------------------------ bo phan loai dang dong
@torch.no_grad()
def lda_logits(MUf, covf, Fte):
    T, d = MUf.shape
    S = torch.zeros(d, d, dtype=torch.float64, device=dev)
    for i in range(0, T, 32):
        S += covf[i:i + 32].to(dev, torch.float64).sum(0)
    S /= T
    S += torch.diagonal(S).mean() * torch.eye(d, dtype=S.dtype, device=dev)
    MU = MUf.to(dev, torch.float64)
    PM = torch.linalg.solve(S, MU.t())
    return Fte.to(dev, torch.float64) @ PM - 0.5 * (MU * PM.t()).sum(1)


@torch.no_grad()
def rp_ridge(sample, C, d, gen, M=4096, n=256, lams=(1e-1, 1e0, 1e1, 1e2, 1e3, 1e4)):
    """RanPAC-kieu: h = ReLU(f R), W = (G + lam I)^-1 Q tu mau gia; lam chon tren mau gia giu lai.
    Tra ham logits(F) -> N x C."""
    R = torch.randn(d, M, device=dev, generator=gen)
    G = torch.zeros(M, M, dtype=torch.float64, device=dev)
    Q = torch.zeros(M, C, dtype=torch.float64, device=dev)
    Hv, yv = [], []
    for i in range(0, C, 16):
        j = min(C, i + 16)
        Fx = sample(i, j, n + 64, gen)                       # (j-i) x (n+64) x d
        H = F.relu(Fx.reshape(-1, d) @ R).reshape(j - i, n + 64, M)
        Ht = H[:, :n].reshape(-1, M).double()
        y = torch.arange(i, j, device=dev).repeat_interleave(n)
        G += Ht.t() @ Ht
        Q.index_add_(1, torch.arange(i, j, device=dev), Ht.t() @ F.one_hot(y - i, j - i).double())
        Hv.append(H[:, n:].reshape(-1, M).half())
        yv.append(torch.arange(i, j, device=dev).repeat_interleave(64))
    Hv, yv = torch.cat(Hv), torch.cat(yv)
    I = torch.eye(M, dtype=torch.float64, device=dev)
    sc = torch.diagonal(G).mean()
    best = None
    for lam in lams:
        W = torch.linalg.solve(G + lam * sc / 1e3 * I, Q).float()
        a = sum(int(((Hv[k:k + 8192].float() @ W).argmax(1) == yv[k:k + 8192]).sum())
                for k in range(0, len(yv), 8192)) / len(yv)
        if best is None or a > best[0]:
            best = (a, lam, W)
    W = best[2]
    return (lambda Fte: F.relu(Fte.to(dev) @ R) @ W), best[1]


# ------------------------------------------------------------------ danh gia
def cos_logits(W, Fte):
    return F.normalize(Fte.to(dev), dim=-1) @ F.normalize(W, dim=-1).t()


def z(L):
    L = L.double()
    return (L - L.mean(1, keepdim=True)) / L.std(1, keepdim=True).clamp_min(1e-12)


def score(L, yte, known):
    p = L.argmax(1).cpu()
    ok = p == yte
    old = yte < known
    f = lambda m: 100 * ok[m].float().mean().item() if m.any() else float("nan")  # noqa: E731
    return f(torch.ones_like(ok)), f(old), f(~old)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("out")
    ap.add_argument("--rp-dim", type=int, default=4096)
    ap.add_argument("--skip-oracle", action="store_true")
    ap.add_argument("--tasks", type=int, nargs="*")
    ap.add_argument("--compress-to", help="luu ban nen (fp16, bo xp_tr tru task cuoi) cua moi dump vao thu muc nay")
    A = ap.parse_args()
    files = sorted(glob.glob(A.dump.rstrip("/") + "/task*.pt"))
    if A.tasks:
        files = [f for f in files if int(f[-5:-3]) in set(A.tasks)]
    per_task = {}
    for f in files:
        t0 = time.time()
        D = torch.load(f, map_location="cpu", weights_only=False)
        if A.compress_to:
            import os
            os.makedirs(A.compress_to, exist_ok=True)
            C = {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() and k in ("covf", "L", "f_tr", "f_te")
                     else v) for k, v in D.items()}
            if f != files[-1]:
                C.pop("xp_tr", None)
            torch.save(C, os.path.join(A.compress_to, os.path.basename(f)))
            del C
        t, T, known, a = D["t"], D["T"], D["known"], D["ca"]
        inc = T // (t + 1)
        vit = vit_of(D)
        W0, MU, L = D["W0"].to(dev), D["MU"].to(dev), D["L"].to(dev)
        kap = None if D["kap"] is None else D["kap"].to(dev)
        MUf, covf = D["MUf"].to(dev), D["covf"]
        Fte, yte = D["f_te"], D["y_te"]
        age = (t - torch.div(torch.arange(T, device=dev), inc, rounding_mode="floor")).float() / t   # 0 moi .. 1 cu nhat
        gen = lambda off=0: torch.Generator(device=dev).manual_seed(t + off)  # noqa: E731
        Lf = chol(covf)
        mpf, Tm = moment_match_maps(vit, MU, L, MUf, covf, gen(777), n_mc=2048)
        r = (mpf - MUf).norm(dim=1) / MUf.norm(dim=1)
        w_rel = torch.exp(-r / r[:known].median().clamp_min(1e-12)) if known else torch.ones(T, device=dev)
        s_Gf, s_v2 = gauss(MUf, Lf), push(vit, MU, L)
        s_4b = matched(vit, MU, L, MUf, mpf, Tm)
        H = {}  # logits
        H["noCA"] = cos_logits(W0, Fte)
        for name, smp in (("Gf", s_Gf), ("v2", s_v2), ("4b", s_4b),
                          ("mix_rel", mixture(s_v2, s_Gf, w_rel)), ("mix_age", mixture(s_v2, s_Gf, 1 - age)),
                          ("pm_half", matched(vit, MU, L, MUf, mpf, Tm, torch.full((T,), 0.5, device=dev))),
                          ("pm_age", matched(vit, MU, L, MUf, mpf, Tm, 0.5 + 0.5 * age))):
            H[name] = cos_logits(train_ca(W0, smp, kap, a, gen(), T), Fte)
        H["ens_v2Gf"] = 0.5 * z(H["v2"]) + 0.5 * z(H["Gf"])
        H["ens_age"] = (1 - age).double() * z(H["v2"]) + age.double() * z(H["Gf"])
        H["lda"] = lda_logits(MUf, covf, Fte)
        rp, lam_g = rp_ridge(s_Gf, T, W0.size(1), gen(31), M=A.rp_dim)
        H["rp_Gf"] = rp(Fte)
        rp, lam_4 = rp_ridge(s_4b, T, W0.size(1), gen(31), M=A.rp_dim)
        H["rp_4b"] = rp(Fte)
        H["ens_4bL"] = 0.5 * z(H["4b"]) + 0.5 * z(H["lda"])
        H["ens_3"] = (z(H["v2"]) + z(H["Gf"]) + z(H["lda"])) / 3
        H["ens_4bRP"] = 0.5 * z(H["4b"]) + 0.5 * z(H["rp_4b"])
        if not A.skip_oracle:
            H["orReal"] = cos_logits(train_ca(W0, real(D["f_tr"], D["y_tr"], T), kap, a, gen(), T), Fte)
        res = {k: score(v, yte, known) for k, v in H.items()}
        res["_info"] = {"T": T, "known": known, "rel_drift_median_old": float(r[:known].median()) if known else 0.0,
                        "w_rel_mean_old": float(w_rel[:known].mean()) if known else 1.0,
                        "rp_lambda": [lam_g, lam_4], "sec": time.time() - t0}
        per_task[t] = res
        print("task %d (T=%d, cu=%d, r_med %.4f, %.0fs)" % (t, T, known, res["_info"]["rel_drift_median_old"],
                                                         res["_info"]["sec"]))
        for k, v in res.items():
            if k != "_info":
                print("   %-9s tong %6.2f  cu %6.2f  moi %6.2f" % ((k,) + v))
        sys.stdout.flush()
        del D, Lf, mpf, Tm, H, MU, L, covf
        if dev == "cuda":
            torch.cuda.empty_cache()
    names = [k for k in next(iter(per_task.values())) if k != "_info"] if per_task else []
    last = max(per_task) if per_task else None
    summ = {n: {"avg_tasks_gt0": sum(per_task[t][n][0] for t in per_task) / len(per_task),
                "last": per_task[last][n][0], "last_old": per_task[last][n][1], "last_new": per_task[last][n][2]}
            for n in names}
    print("\n%-9s %8s %8s %8s %8s" % ("method", "TB t>0", "Last", "cu", "moi"))
    for n in names:
        s = summ[n]
        print("%-9s %8.2f %8.2f %8.2f %8.2f" % (n, s["avg_tasks_gt0"], s["last"], s["last_old"], s["last_new"]))
    json.dump({"per_task": {str(k): v for k, v in per_task.items()}, "summary": summ}, open(A.out, "w"), indent=1)


if __name__ == "__main__":
    main()

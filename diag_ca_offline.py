"""Chan doan offline cho buoc CA (chi doc dump cua diag_dump; khong anh huong ket qua).

Moi task t > 0: chay lai CA voi nhieu nguon dac trung gia, cung W0 / kappa / sieu tham so / seed, do accuracy test
(tong, lop cu, lop moi). Phan ra sai so:
  noCA        : head sau khi train task, chua can chinh
  v2          : x' ~ N(mu', Sigma') da luu, day qua khoi cuoi            (tai lap dung run that)
  4b          : v2 + khop moment voi Gaussian da luu o f                (tai lap dung run that)
  Gf          : f ~ N(mu_f, Sigma_f) da luu (replay truyen thong, kieu RSIAT)
  orGf        : f ~ N(mean, cov) THAT cua lop o mang hien tai          (oracle thong ke, van la Gauss)
  orGx        : x' ~ N(mean, cov) THAT o x', day qua khoi cuoi          (oracle thong ke x')
  orReal      : dac trung f THAT cua anh train (lay mau co hoan lai)    (can tren cua moi replay)
Chenh (orReal - orGf) = sai so do gia dinh Gauss; (orGf - Gf) = sai so thong ke (troi + uoc luong); (noCA -> orReal)
= khoang CA co the lay lai. Dung: python diag_ca_offline.py logs/dump/<prefix> [task ...]
"""
import glob
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from models.lbr import head_from_xprime, moment_match_maps, train_ca_push  # noqa: E402

dev = "cuda"


def vit_of(D):
    v = torch.nn.Module()
    v.blocks = torch.nn.ModuleList([D["blk"]])
    v.norm = D["norm"]
    return v.to(dev).eval()


def chol(S, rel=1e-4):
    S = S.double()
    I = torch.eye(S.size(-1), dtype=S.dtype, device=S.device)
    j = rel * torch.diagonal(S, dim1=-2, dim2=-1).mean(-1)[:, None, None]
    return torch.linalg.cholesky(S + j * I).float()


def class_stats(X, y, T, ridge=1e-3):
    d = X.size(1)
    mu = torch.zeros(T, d, device=dev)
    cov = torch.zeros(T, d, d, device=dev)
    for c in range(T):
        Z = X[y == c].to(dev).double()
        mu[c] = Z.mean(0).float()
        cov[c] = (torch.cov(Z.t()) + ridge * torch.eye(d, device=dev, dtype=torch.float64)).float()
    return mu, cov


def train_generic(W0, sample, kap, a, gen, C):
    """Giong het vong lap train_ca_push nhung f gia lay tu sample(i, j, B, gen) -> (j-i) x B x d."""
    d = W0.size(1)
    B = int(a["samples"])
    W = W0.clone().to(dev).requires_grad_(True)
    opt = torch.optim.SGD([W], lr=a["init_lr"], momentum=0.9, weight_decay=a["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a["ca_epochs"])
    Y_all = torch.arange(C, device=dev).repeat_interleave(B)
    for _ in range(a["ca_epochs"]):
        with torch.no_grad():
            Fx = torch.empty(C, B, d, device=dev)
            for i in range(0, C, 16):
                j = min(C, i + 16)
                Fx[i:j] = sample(i, j, B, gen)
            if kap is not None:
                Fx = Fx + (kap.to(Fx) - 1.0)[:, None, None] * Fx.mean(1, keepdim=True)
            p = torch.randperm(C * B, device=dev, generator=gen)
            X = F.normalize(Fx.reshape(C * B, d)[p], dim=-1)
            Y = Y_all[p]
        for i in range(C):
            x, y = X[i * B:(i + 1) * B], Y[i * B:(i + 1) * B]
            loss = F.cross_entropy(a["scale"] * F.linear(x, F.normalize(W, dim=-1)), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sch.step()
    return W.detach()


def gauss_sampler(MU, L):
    def s(i, j, B, gen):
        Z = torch.randn(j - i, B, MU.size(1), device=dev, generator=gen)
        return MU[i:j, None, :] + torch.einsum("cij,cnj->cni", L[i:j], Z)
    return s


def push_sampler(vit, MU, L):
    g = gauss_sampler(MU, L)

    def s(i, j, B, gen):
        X = g(i, j, B, gen)
        with torch.no_grad():
            return head_from_xprime(vit, X.reshape(-1, X.size(-1))).float().reshape(j - i, B, -1)
    return s


def real_sampler(Fr, yr, C):
    idx = [torch.nonzero(yr == c).flatten().to(dev) for c in range(C)]
    Fr = Fr.to(dev)

    def s(i, j, B, gen):
        out = []
        for c in range(i, j):
            k = torch.randint(len(idx[c]), (B,), device=dev, generator=gen)
            out.append(Fr[idx[c][k]])
        return torch.stack(out)
    return s


@torch.no_grad()
def acc(W, Fte, yte, known):
    p = (F.normalize(Fte.to(dev), dim=-1) @ F.normalize(W, dim=-1).t()).argmax(1).cpu()
    ok = p == yte
    old = yte < known
    return 100 * ok.float().mean().item(), 100 * ok[old].float().mean().item(), 100 * ok[~old].float().mean().item()


def main():
    root = sys.argv[1]
    files = sorted(glob.glob(root + "/task*.pt"))
    if len(sys.argv) > 2:
        files = [f for f in files if int(f[-5:-3]) in {int(a) for a in sys.argv[2:]}]
    names = ["noCA", "v2", "4b", "Gf", "orGf", "orGx", "orReal"]
    tot = {n: [] for n in names}
    for f in files:
        D = torch.load(f, map_location="cpu")
        t, T, known, a = D["t"], D["T"], D["known"], D["ca"]
        vit = vit_of(D)
        W0, MU, L = D["W0"].to(dev), D["MU"].to(dev), D["L"].to(dev)
        kap = None if D["kap"] is None else D["kap"].to(dev)
        MUf, covf = D["MUf"].to(dev), D["covf"]
        Fte, yte = D["f_te"], D["y_te"]
        xtr, ftr, ytr = D["xp_tr"].float(), D["f_tr"], D["y_tr"]
        seed = lambda off=0: torch.Generator(device=dev).manual_seed(t + off)  # noqa: E731
        res = {"noCA": acc(W0, Fte, yte, known)}
        res["v2"] = acc(train_ca_push(vit, W0, MU, L, kap, a, seed()), Fte, yte, known)
        mpf, Tm = moment_match_maps(vit, MU, L, MUf, covf, seed(777), n_mc=2048)
        res["4b"] = acc(train_ca_push(vit, W0, MU, L, kap, a, seed(), match=(MUf, mpf, Tm)), Fte, yte, known)
        del mpf, Tm
        Lf = chol(covf.to(dev))
        res["Gf"] = acc(train_generic(W0, gauss_sampler(MUf, Lf), kap, a, seed(), T), Fte, yte, known)
        mu_t, cov_t = class_stats(ftr, ytr, T)
        res["orGf"] = acc(train_generic(W0, gauss_sampler(mu_t, chol(cov_t)), kap, a, seed(), T), Fte, yte, known)
        mux, covx = class_stats(xtr, ytr, T)
        res["orGx"] = acc(train_generic(W0, push_sampler(vit, mux, chol(covx)), kap, a, seed(), T), Fte, yte, known)
        res["orReal"] = acc(train_generic(W0, real_sampler(ftr, ytr, T), kap, a, seed(), T), Fte, yte, known)
        # sai so thong ke cua lop cu
        o = slice(0, known)
        rel = ((MUf[o] - mu_t[o]).norm(dim=1) / mu_t[o].norm(dim=1)).median().item()
        mpush = torch.stack([head_from_xprime(vit, MU[c] + torch.randn(512, MU.size(1), device=dev, generator=seed(5))
                                              @ L[c].t()).mean(0) for c in range(known)])
        relx = ((mpush - mu_t[o]).norm(dim=1) / mu_t[o].norm(dim=1)).median().item()
        print("task %d (T=%d, cu=%d) | sai so mean lop cu: Gf %.4f, day x' %.4f" % (t, T, known, rel, relx))
        for n in names:
            tot[n].append(res[n][0])
            print("   %-7s tong %6.2f  cu %6.2f  moi %6.2f" % ((n,) + res[n]))
        sys.stdout.flush()
        del D, Lf, mu_t, cov_t, mux, covx
        torch.cuda.empty_cache()
    print("TB qua cac task >0:", "  ".join("%s %.2f" % (n, sum(v) / len(v)) for n, v in tot.items()))


if __name__ == "__main__":
    main()

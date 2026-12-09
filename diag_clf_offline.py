"""Chan doan offline: o backbone co dinh, bo phan loai nao tot nhat? (doc dump cua diag_dump)
  ca4b    : CA 4b (tai lap)
  ncm     : cosine toi mean f da luu
  lda     : Bayes Gauss chia se covariance (pooled tu covariance f da luu + ridge), dang dong
  lda_or  : nhu lda nhung thong ke THAT o mang hien tai (oracle)
  caR30   : CA tren dac trung THAT, 30 epoch (head SGD co bi gioi han boi toi uu khong?)
Dung: python diag_clf_offline.py logs/dump/<prefix>"""
import glob
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from diag_ca_offline import acc, class_stats, real_sampler, train_generic, vit_of  # noqa: E402
from models.lbr import moment_match_maps, train_ca_push  # noqa: E402

dev = "cuda"


def lda_W(mu, covs, n, alpha):
    """Pooled covariance (trong so theo n), ridge alpha * tr/d. Tra (W, b): score = x W^T + b."""
    w = (n / n.sum()).to(covs)
    S = (covs * w[:, None, None]).sum(0).double()
    d = S.size(0)
    S = S + alpha * torch.diagonal(S).mean() * torch.eye(d, device=S.device, dtype=S.dtype)
    P = torch.linalg.inv(S)
    W = (mu.double() @ P)
    b = -0.5 * (W * mu.double()).sum(1)
    return W.float(), b.float()


@torch.no_grad()
def acc_lin(W, b, Fte, yte, known):
    p = (Fte.to(dev) @ W.t() + b).argmax(1).cpu()
    ok = p == yte
    old = yte < known
    return 100 * ok.float().mean().item(), 100 * ok[old].float().mean().item(), 100 * ok[~old].float().mean().item()


def main():
    files = sorted(glob.glob(sys.argv[1] + "/task*.pt"))
    alphas = [0.01, 0.1, 0.3, 1.0]
    names = ["ca4b", "ncm"] + ["lda%g" % a for a in alphas] + ["ldaor%g" % a for a in alphas] + ["caR30"]
    tot = {n: [] for n in names}
    for f in files:
        D = torch.load(f, map_location="cpu")
        t, T, known, a = D["t"], D["T"], D["known"], D["ca"]
        vit = vit_of(D)
        W0, MU, L = D["W0"].to(dev), D["MU"].to(dev), D["L"].to(dev)
        kap = None if D["kap"] is None else D["kap"].to(dev)
        MUf, covf = D["MUf"].to(dev), D["covf"].to(dev)
        Fte, yte, ftr, ytr = D["f_te"], D["y_te"], D["f_tr"], D["y_tr"]
        n = torch.bincount(ytr, minlength=T).float().to(dev)
        g = lambda off=0: torch.Generator(device=dev).manual_seed(t + off)  # noqa: E731
        r = {}
        mpf, Tm = moment_match_maps(vit, MU, L, MUf, covf.cpu(), g(777), n_mc=2048)
        r["ca4b"] = acc(train_ca_push(vit, W0, MU, L, kap, a, g(), match=(MUf, mpf, Tm)), Fte, yte, known)
        del mpf, Tm
        r["ncm"] = acc(MUf, Fte, yte, known)
        mu_t, cov_t = class_stats(ftr, ytr, T)
        for al in alphas:
            r["lda%g" % al] = acc_lin(*lda_W(MUf, covf, n, al), Fte, yte, known)
            r["ldaor%g" % al] = acc_lin(*lda_W(mu_t, cov_t, n, al), Fte, yte, known)
        a30 = dict(a, ca_epochs=30)
        r["caR30"] = acc(train_generic(W0, real_sampler(ftr, ytr, T), kap, a30, g(), T), Fte, yte, known)
        print("task %d:" % t, "  ".join("%s %.2f(%.1f/%.1f)" % ((k,) + v) for k, v in r.items()))
        sys.stdout.flush()
        for k in names:
            tot[k].append(r[k][0])
        del D, mu_t, cov_t
        torch.cuda.empty_cache()
    print("TB task>0:", "  ".join("%s %.2f" % (k, sum(v) / len(v)) for k, v in tot.items()))


if __name__ == "__main__":
    main()

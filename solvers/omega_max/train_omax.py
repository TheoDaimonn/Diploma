"""GRU-регулятор с неполной информацией (видит r, p) на всей области Ω_train = [-166,166] x [-530,530]^2.

Отличия от прогонов на Ω (ячейка direct16 ноутбука):
- симметрия: по знакам p0, r0 в момент t=0 выбирается отражение пары знаков (точная симметрия системы),
  сеть всегда работает в канонической области p >= 0, r >= 0; отражение фиксируется на всю траекторию;
- вход: (t, asinh(p/20), asinh(r/20), u_{k-1}/U_MAX) — различает и малые, и большие состояния,
  предыдущее управление помогает восстанавливать ненаблюдаемое q;
- выход: clip(1.1 * U_MAX * sigmoid(s) * tanh(out), -U_MAX, U_MAX) — u может дойти ровно до U_MAX;
- лосс: mean I / (6|p0| + |q0| + |r0| + 10) — относительный, далекие старты не забивают обучение;
- старты: смесь (равномерно по боксу, логарифмически по радиусу, исходная Ω и бокс H), curriculum по размеру;
  старты в L∞-окрестности 1.0 тестовых точек (с учетом симметрии) отбрасываются.
"""
import importlib.util, json, math, pathlib, sys, time
import numpy as np
import torch
from torch import nn

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("env1", HERE.parents[1] / "envs" / "first-env.py")
env1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(env1)
N_STEPS, T_END, U_MAX, TERM_W = 100, float(env1.T_END), float(env1.U_MAX), float(env1.TERM_W)
H = T_END / N_STEPS
BOX = np.array([166.0, 530.0, 530.0])
OMEGA = (np.array([23.0, 13.0, 13.0]), np.array([25.0, 15.0, 15.0]))
HBOX = (np.array([20.0, 10.0, 10.0]), np.array([28.0, 18.0, 18.0]))
IN_S = 20.0
torch.set_default_dtype(torch.float64)


def sat_rhs(x, u):
    p, q, r = x[:, 0], x[:, 1], x[:, 2]
    return torch.stack([u[:, 0] / 6.0, u[:, 1] - 0.2 * r * p, 0.2 * (u[:, 2] + p * q)], dim=1)


def sat_step(x, u, h=H):
    k1 = sat_rhs(x, u); k2 = sat_rhs(x + h / 2 * k1, u)
    k3 = sat_rhs(x + h / 2 * k2, u); k4 = sat_rhs(x + h * k3, u)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def sym_signs(x0):
    """Отражение (sp, sp*sr, sr): переводит p0, r0 в неотрицательные (точная симметрия системы)."""
    sp = torch.where(x0[:, 0] < 0, -1.0, 1.0)
    sr = torch.where(x0[:, 2] < 0, -1.0, 1.0)
    return torch.stack([sp, sp * sr, sr], dim=1)


def canonical(X):
    """Канонический представитель точек (numpy): p >= 0, r >= 0."""
    X = np.asarray(X, float)
    sp = np.where(X[:, 0] < 0, -1.0, 1.0); sr = np.where(X[:, 2] < 0, -1.0, 1.0)
    return X * np.stack([sp, sp * sr, sr], 1)


class SymGRU(nn.Module):
    def __init__(self, hidden=64, layers=2, init_scale=300.0):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        self.cells = nn.ModuleList([nn.GRUCell(6 if i == 0 else hidden, hidden) for i in range(layers)])
        for c in self.cells:
            for k in range(3):
                nn.init.orthogonal_(c.weight_hh.data[k * hidden:(k + 1) * hidden])
        self.out = nn.Linear(hidden, 3)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        p = init_scale / (1.1 * U_MAX)
        self.s = nn.Parameter(torch.full((3,), math.log(p / (1 - p))))

    def scale(self):
        return 1.1 * U_MAX * torch.sigmoid(self.s)

    def step(self, inp, hs):
        new = []
        x = inp
        for i, c in enumerate(self.cells):
            x = c(x, hs[i]); new.append(x)
        u = torch.clamp(self.scale() * torch.tanh(self.out(x)), -U_MAX, U_MAX)
        return u, new


def rollout(model, x0, keep=False):
    """Закрытый контур в реальных координатах. Сеть видит только (t, p, r) и свое прошлое управление."""
    B = x0.shape[0]
    sx = sym_signs(x0)
    hs = [torch.zeros(B, model.hidden) for _ in range(model.layers)]
    x, u_prev_c = x0, torch.zeros(B, 3)
    cost = torch.zeros(B)
    xs, us = [x0], []
    for k in range(N_STEPS):
        p_c, r_c = sx[:, 0] * x[:, 0], sx[:, 2] * x[:, 2]
        inp = torch.stack([torch.full((B,), k * H), torch.asinh(p_c / IN_S), torch.asinh(r_c / IN_S)], 1)
        inp = torch.cat([inp, u_prev_c / U_MAX], 1)
        u_c, hs = model.step(inp, hs)
        u = sx * u_c
        cost = cost + torch.abs(u).sum(1) * H
        x = sat_step(x, u)
        u_prev_c = u_c
        if keep:
            xs.append(x); us.append(u)
    I = cost + TERM_W * (x * x).sum(1)
    if keep:
        return I, torch.stack(xs, 1), torch.stack(us, 1)
    return I


def i_scale(x0):
    return 6 * x0[:, 0].abs() + x0[:, 1].abs() + x0[:, 2].abs() + 10.0


class Sampler:
    def __init__(self, test_X, seed, excl=1.0):
        self.rng = np.random.default_rng(seed)
        self.test_c = torch.tensor(canonical(test_X)) if test_X is not None else None
        self.excl = excl

    def raw(self, n, cur):
        rng = self.rng
        n1, n2 = int(0.4 * n), int(0.4 * n); n3 = n - n1 - n2
        a = rng.uniform(-BOX, BOX, (n1, 3)) * cur
        lam = np.exp(rng.uniform(np.log(0.01), 0.0, (n2, 1))) * cur
        b = rng.uniform(-BOX, BOX, (n2, 3)) * lam
        c1 = rng.uniform(*OMEGA, (n3 // 2, 3)); c2 = rng.uniform(*HBOX, (n3 - n3 // 2, 3))
        c = np.concatenate([c1, c2]) * rng.choice([-1.0, 1.0], size=(n3, 3))   # любые знаки
        return np.concatenate([a, b, c])

    def __call__(self, n, cur):
        out = []
        while sum(len(o) for o in out) < n:
            X = self.raw(n, cur)
            if self.test_c is not None:
                d = (torch.tensor(canonical(X))[:, None, :] - self.test_c[None]).abs().amax(-1).amin(1)
                X = X[(d > self.excl).numpy()]
            out.append(X)
        X = np.concatenate(out)[:n]
        return torch.tensor(X[self.rng.permutation(n)])


def make_val(seed=7, n=128):
    rng = np.random.default_rng(seed)
    groups = {f"lam{l}": rng.uniform(-BOX, BOX, (n, 3)) * l for l in (0.03, 0.1, 0.3, 0.6, 1.0)}
    groups["omega"] = rng.uniform(*OMEGA, (n, 3)); groups["hbox"] = rng.uniform(*HBOX, (n, 3))
    return groups


def evaluate(model, groups):
    model.eval()
    res = {}
    with torch.no_grad():
        for g, X in groups.items():
            x0 = torch.tensor(X)
            I = rollout(model, x0)
            res[g] = dict(I=float(I.mean()), rel=float((I / i_scale(x0)).mean()))
    model.train()
    res["sel"] = float(np.mean([v["rel"] for k, v in res.items() if k != "sel"]))
    return res


def train(out_dir, epochs=150000, batch=256, lr=1e-3, lr_min=1e-6, warmup=2000, cur_frac=0.3, cur0=0.1,
          hidden=64, scale_mult=10.0, clip=1.0, ckpt_every=1000, val_every=2000, seed=0,
          init_from=None, loss_kind="rel"):
    """init_from — путь к best.pt для продолжения с готовых весов (новый оптимизатор и цикл lr);
    loss_kind: 'rel' — mean I / (6|p0|+|q0|+|r0|+10), 'log' — mean log I (масштабно-инвариантная относительная ошибка)."""
    out_dir = pathlib.Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    test = np.load(HERE / "test_set.npz")
    torch.manual_seed(seed)
    model = SymGRU(hidden=hidden)
    opt = torch.optim.Adam([{"params": [p for n, p in model.named_parameters() if n != "s"], "mult": 1.0},
                            {"params": [model.s], "mult": scale_mult}], lr=lr)
    sampler = Sampler(test["X"], seed)
    val = make_val()
    ck = out_dir / "ckpt.pt"
    start, log, best = 0, [], {"sel": np.inf, "epoch": 0, "state": None}
    if ck.exists():
        d = torch.load(ck, weights_only=False)
        model.load_state_dict(d["model"]); opt.load_state_dict(d["opt"])
        start, log, best = d["epoch"], d["log"], d["best"]
        sampler.rng = np.random.default_rng(seed + start)
        print(f"возобновление с эпохи {start}", flush=True)
    elif init_from is not None:
        model.load_state_dict(torch.load(init_from, weights_only=False)["model"])
        print(f"старт с весов {init_from}", flush=True)
    t0 = time.time()
    for ep in range(start, epochs):
        cur_lr = lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * ep / epochs))
        if ep < warmup:
            cur_lr = lr * (ep + 1) / warmup
        for gr in opt.param_groups:
            gr["lr"] = cur_lr * gr["mult"]
        cur = min(1.0, cur0 + (1 - cur0) * ep / (cur_frac * epochs))
        x0 = sampler(batch, cur)
        I = rollout(model, x0)
        loss = torch.log(I).mean() if loss_kind == "log" else (I / i_scale(x0)).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if (ep + 1) % val_every == 0 or ep + 1 == epochs:
            v = evaluate(model, val)
            v.update(epoch=ep + 1, loss=float(loss), lr=cur_lr, cur=cur, scale=model.scale().tolist())
            log.append(v)
            if v["sel"] < best["sel"]:
                best = {"sel": v["sel"], "epoch": ep + 1, "state": {k: t.clone() for k, t in model.state_dict().items()}}
            print(f"эпоха {ep + 1}: вал rel = {v['sel']:.3f} | Ω I = {v['omega']['I']:.1f} | H-бокс I = {v['hbox']['I']:.1f} | "
                  f"весь бокс rel = {v['lam1.0']['rel']:.3f} | масштаб = {[round(s) for s in v['scale']]} | "
                  f"cur = {cur:.2f} | lr = {cur_lr:.1e} | {time.time() - t0:.0f} с", flush=True)
        if (ep + 1) % ckpt_every == 0 or ep + 1 == epochs:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "log": log, "best": best}, ck)
    model.load_state_dict(best["state"])
    cfg = dict(epochs=epochs, batch=batch, lr=lr, lr_min=lr_min, warmup=warmup, cur_frac=cur_frac, cur0=cur0,
               hidden=hidden, scale_mult=scale_mult, clip=clip, seed=seed, box=BOX.tolist(), best_epoch=best["epoch"],
               init_from=None if init_from is None else str(init_from), loss_kind=loss_kind)
    torch.save({"model": model.state_dict(), "config": cfg, "log": log}, out_dir / "best.pt")
    print(f"готово: лучшая эпоха {best['epoch']}, вал rel = {best['sel']:.3f}", flush=True)
    return model


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 150000
    out = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "run1")
    train(out, epochs=epochs)

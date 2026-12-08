"""Entrenamiento del piloto del embudo. Una corrida = (plan, tipo, tarea, arquitectura, tamano, semilla, LR).

Uso:
  PY=/private/tmp/claude-501/s/407049703035/scratchpad/venv_np2/bin/python
  OMP_NUM_THREADS=1 $PY train.py --worker syn,lmS,lr,lmL   # dos de estos en paralelo (cola dinamica)
  OMP_NUM_THREADS=1 $PY train.py --plan syn --shard 0 --nshards 2   # alternativa: reparto estatico
  $PY train.py --plan calib                                          # calibracion de tareas

Cada corrida agrega una fila a results/runs.csv (reanudable: saltea las corridas ya hechas).
Diseno pareado: con la misma semilla, todas las arquitecturas ven los mismos datos en el mismo orden.
"""
import argparse
import csv
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch
import torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data import TASKS, LMData, synth_batch  # noqa: E402
from mixers import ARCHS, LM  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
OUT = os.path.join(HERE, "results", "runs.csv")
FIELDS = ["plan", "kind", "task", "arch", "size", "D", "L", "seed", "lr", "tokens", "steps", "B", "T",
          "n_params", "n_params_nonemb", "train_loss_end", "metric_mid", "metric_end", "loss_mid", "loss_end",
          "bpb_end", "diverged", "wall_s", "device"]

# tamanos: (D, L)
SIZES = {"syn": (64, 2), "S": (128, 2), "L": (128, 4)}
# costo relativo por token (medido en MPS, D=64..192), solo para repartir trabajo entre procesos
COST = {"attn": 1.0, "linattn": 1.0, "gla": 1.1, "deltanet": 2.0, "gdn": 2.0, "mamba": 4.0, "hyena": 1.0,
        "retnet": 1.05}

SYN_TOKENS, SYN_TOK_STEP, SYN_LR = 1_000_000, 1024, 3e-3
LM_TOKENS, LM_B, LM_T = 1_500_000, 8, 256
LR_S, LR_L = 2e-3, 2e-3  # L tiene el mismo ancho que S: mismo LR
LR_GRID = [2e-3, 4e-3, 8e-3]  # x2; 1e-3 se omitio por presupuesto (ver INFORME)
SWEEP_ARCHS = ["attn", "gdn", "mamba"]


def jobs_for(plan):
    J = []
    if plan in ("calib", "calib2"):
        for task in (TASKS if plan == "calib" else ["mqar", "selcopy"]):
            for a in ["attn", "linattn", "gdn", "mamba"]:
                J.append(dict(plan=plan, kind="syn", task=task, arch=a, size="syn", seed=0, lr=SYN_LR))
    if plan in ("main", "syn"):
        for seed in (0, 1, 2):
            for task in TASKS:
                for a in ARCHS:
                    J.append(dict(plan="main", kind="syn", task=task, arch=a, size="syn", seed=seed, lr=SYN_LR))
    if plan in ("main", "lmS"):
        for seed in (0, 1):  # la 3.a semilla (2) se corto por presupuesto: ver INFORME
            for a in ARCHS:
                J.append(dict(plan="main", kind="lm", task="tinystories", arch=a, size="S", seed=seed, lr=LR_S))
    if plan in ("main", "lmL"):
        for seed in (0, 1):
            for a in ARCHS:
                J.append(dict(plan="main", kind="lm", task="tinystories", arch=a, size="L", seed=seed, lr=LR_L))
    if plan in ("main", "lr"):
        for a in SWEEP_ARCHS:
            for lr in LR_GRID:
                if lr != LR_S and not (a == "mamba" and lr == 8e-3):  # mamba 8e-3 omitido por presupuesto
                    J.append(dict(plan="main", kind="lm", task="tinystories", arch=a, size="S", seed=0, lr=lr))
        # agregado durante la corrida: el optimo de attn quedo en el borde (8e-3); se extiende un punto
        J.append(dict(plan="main", kind="lm", task="tinystories", arch="attn", size="S", seed=0, lr=1.6e-2))
    if plan == "seed3L":  # tercera semilla del tamano grande, si alcanza el tiempo
        for a in ARCHS:
            J.append(dict(plan="main", kind="lm", task="tinystories", arch=a, size="L", seed=2, lr=LR_L))
    return J


def job_key(j):
    return (j["plan"], j["kind"], j["task"], j["arch"], j["size"], str(j["seed"]), f"{float(j['lr']):.6g}")


def done_keys():
    if not os.path.exists(OUT):
        return set()
    with open(OUT) as f:
        return {(r["plan"], r["kind"], r["task"], r["arch"], r["size"], r["seed"], f"{float(r['lr']):.6g}")
                for r in csv.DictReader(f)}


def shard(J, i, n):
    """Reparto greedy por costo estimado (deterministico)."""
    def cost(j):
        D, L = SIZES[j["size"]]
        tok = SYN_TOKENS if j["kind"] == "syn" else LM_TOKENS
        return COST[j["arch"]] * tok * D * D * L
    order = sorted(range(len(J)), key=lambda k: -cost(J[k]))
    load, assign = [0.0] * n, {}
    for k in order:
        s = min(range(n), key=lambda t: load[t])
        assign[k] = s
        load[s] += cost(J[k])
    return [J[k] for k in range(len(J)) if assign[k] == i]


def lr_at(step, total, peak):
    w = max(1, int(0.1 * total))
    if step < w:
        return peak * (step + 1) / w
    p = (step - w) / max(1, total - w)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def eval_syn(model, task, n=2048, bs=256):
    g = torch.Generator().manual_seed(12345)
    x, y = synth_batch(task, n, g)
    V = TASKS[task][0]
    correct = tot = 0
    loss_sum = 0.0
    model.eval()
    for i in range(0, n, bs):
        xb, yb = x[i:i + bs].to(DEV), y[i:i + bs].to(DEV)
        logits = model(xb)
        m = yb != -100
        loss_sum += F.cross_entropy(logits.view(-1, V), yb.view(-1), ignore_index=-100, reduction="sum").item()
        correct += ((logits.argmax(-1) == yb) & m).sum().item()
        tot += m.sum().item()
    model.train()
    return correct / tot, loss_sum / tot


@torch.no_grad()
def eval_lm(model, data, bs=32):
    x, y = data.val_windows()
    loss_sum, tot = 0.0, 0
    model.eval()
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs].to(DEV), y[i:i + bs].to(DEV)
        logits = model(xb)
        loss_sum += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction="sum").item()
        tot += yb.numel()
    model.train()
    return loss_sum / tot


_LMDATA = {}


def run(j):
    D, L = SIZES[j["size"]]
    seed = int(j["seed"])
    if j["kind"] == "syn":
        V, T = TASKS[j["task"]]
        B, tokens = SYN_TOK_STEP // T, SYN_TOKENS
    else:
        if "lm" not in _LMDATA:
            _LMDATA["lm"] = LMData(T=LM_T)
        data = _LMDATA["lm"]
        V, T, B, tokens = 2048, LM_T, LM_B, LM_TOKENS
    steps = tokens // (B * T)
    torch.manual_seed(seed)
    model = LM(j["arch"], V, D, L).to(DEV)
    decay = [p for n_, p in model.named_parameters() if p.dim() >= 2 and "A_log" not in n_]
    nodecay = [p for n_, p in model.named_parameters() if not (p.dim() >= 2 and "A_log" not in n_)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=j["lr"], betas=(0.9, 0.95), fused=(DEV == "mps"))
    g = torch.Generator().manual_seed(1000 + seed)
    t0 = time.time()
    tail, diverged = [], 0
    metric_mid = loss_mid = float("nan")
    for step in range(steps):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step, steps, j["lr"])
        if j["kind"] == "syn":
            x, y = synth_batch(j["task"], B, g)
        else:
            x, y = data.batch(B, g)
        x, y = x.to(DEV), y.to(DEV)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, V), y.view(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step >= int(0.95 * steps) or step % 50 == 0:
            lv = loss.item()
            if not math.isfinite(lv):
                diverged = 1
                break
            if step >= int(0.95 * steps):
                tail.append(lv)
        if step == steps // 2 - 1:
            if j["kind"] == "syn":
                metric_mid, loss_mid = eval_syn(model, j["task"])
            else:
                loss_mid = eval_lm(model, data)
                metric_mid = loss_mid
    if diverged:
        m_end = l_end = bpb = float("nan")
    elif j["kind"] == "syn":
        m_end, l_end = eval_syn(model, j["task"])
        bpb = float("nan")
    else:
        l_end = eval_lm(model, data)
        m_end = l_end
        bpb = l_end / math.log(2) / data.bytes_per_token
    if DEV == "mps":
        torch.mps.synchronize()
    row = dict(j, D=D, L=L, tokens=tokens, steps=steps, B=B, T=T, n_params=model.n_params(False),
               n_params_nonemb=model.n_params(True), train_loss_end=(sum(tail) / len(tail)) if tail else float("nan"),
               metric_mid=metric_mid, metric_end=m_end, loss_mid=loss_mid, loss_end=l_end, bpb_end=bpb,
               diverged=diverged, wall_s=round(time.time() - t0, 2), device=DEV)
    return row


def append_row(row):
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k_: row.get(k_) for k_ in FIELDS})


def worker(plans, max_minutes):
    """Cola dinamica: cada trabajador toma la proxima corrida no hecha ni reclamada (con flock)."""
    import fcntl
    J = [j for p in plans for j in jobs_for(p)]
    claims = os.path.join(os.path.dirname(OUT), "claims.txt")
    t_start, k = time.time(), 0
    while (time.time() - t_start) / 60 < max_minutes:
        with open(claims + ".lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            done = done_keys()
            claimed = set(open(claims).read().splitlines()) if os.path.exists(claims) else set()
            pend = [j for j in J if job_key(j) not in done and "|".join(job_key(j)) not in claimed]
            if not pend:
                break
            j = pend[0]
            with open(claims, "a") as f:
                f.write("|".join(job_key(j)) + "\n")
        row = run(j)
        append_row(row)
        k += 1
        print(f"[w{os.getpid()} {k}] {j['kind']} {j['task']:11s} {j['size']} {j['arch']:9s} s{j['seed']} "
              f"lr={j['lr']:.0e} mid={row['metric_mid']:.4f} end={row['metric_end']:.4f} {row['wall_s']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="main")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--worker", default=None, help="lista de planes separados por coma: modo cola dinamica")
    ap.add_argument("--max-minutes", type=float, default=1e9)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if args.worker:
        worker(args.worker.split(","), args.max_minutes)
        return
    J = shard(jobs_for(args.plan), args.shard, args.nshards)
    done = done_keys()
    J = [j for j in J if job_key(j) not in done]
    print(f"[shard {args.shard}/{args.nshards}] {len(J)} corridas pendientes en {DEV}", flush=True)
    t_start = time.time()
    for k, j in enumerate(J):
        if (time.time() - t_start) / 60 > args.max_minutes:
            print("tope de tiempo alcanzado", flush=True)
            break
        row = run(j)
        append_row(row)
        print(f"[{k + 1}/{len(J)}] {j['kind']} {j['task']:11s} {j['size']} {j['arch']:9s} s{j['seed']} lr={j['lr']:.0e} "
              f"mid={row['metric_mid']:.4f} end={row['metric_end']:.4f} {row['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

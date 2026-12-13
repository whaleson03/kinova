"""Pretrain the external-torque estimator on simulated data (GPU).

    python -m train.pretrain --data data/v1 --out runs/pretrain_s0
    python -m train.pretrain --data data/smoke --out runs/smoke --steps 300 --device cpu     # quick test

Loss: MSE of tau_ext (scaled per joint by its std) + BCE of the contact flag.
Writes to --out: model.pt (weights, normalization, config), metrics.jsonl (one line per evaluation).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from train.data import Windows, load, split
from train.model import TCN


@torch.no_grad()
def evaluate(model, val: Windows, e, t, batch=8192) -> dict:
    model.eval()
    se, n, se_free, n_free = 0.0, 0, 0.0, 0
    tp = fp = fn = 0
    for i in range(0, len(e), batch):
        x, y, c = val.gather(e[i:i + batch], t[i:i + batch])
        tau, logit = model(x)
        err2 = (tau - y) ** 2
        se += err2.sum(0)
        n += len(y)
        free = c < 0.5
        se_free += err2[free].sum(0)
        n_free += int(free.sum())
        pred = logit > 0
        tp += int((pred & (c > 0.5)).sum())
        fp += int((pred & (c < 0.5)).sum())
        fn += int((~pred & (c > 0.5)).sum())
    model.train()
    rmse = torch.sqrt(se / max(n, 1)).cpu().numpy()
    rmse_free = torch.sqrt(se_free / max(n_free, 1)).cpu().numpy()
    return dict(rmse=rmse.round(4).tolist(), rmse_mean=float(rmse.mean()),
                rmse_no_contact=rmse_free.round(4).tolist(), rmse_no_contact_mean=float(rmse_free.mean()),
                contact_precision=tp / max(tp + fp, 1), contact_recall=tp / max(tp + fn, 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with shard_*.npz from sim.generate")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-episodes", type=int, default=None, help="use only the first N episodes (data ablation)")
    ap.add_argument("--window", type=int, default=100, help="input window in samples (100 = 0.2 s at 500 Hz)")
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--contact-weight", type=float, default=0.2)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-windows", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    d = load(args.data, args.max_episodes)
    tr_idx, va_idx = split(d["episode"])
    if len(va_idx) == 0:                                   # tiny datasets: hold out the last episode
        tr_idx, va_idx = np.arange(len(d["episode"]) - 1), np.array([len(d["episode"]) - 1])
    print(f"loaded {len(d['episode'])} episodes ({len(tr_idx)} train / {len(va_idx)} val), "
          f"T={d['x'].shape[1]}, {time.time() - t0:.0f}s", flush=True)

    model = TCN(ch=args.channels).to(dev)
    xs = d["x"][tr_idx[: min(len(tr_idx), 500)]].reshape(-1, d["x"].shape[-1])
    model.x_mean.copy_(torch.as_tensor(xs.mean(0)[:, None]))
    model.x_std.copy_(torch.as_tensor(xs.std(0)[:, None] + 1e-3))
    ys = d["y"][tr_idx[: min(len(tr_idx), 500)]].reshape(-1, 7)
    model.y_std.copy_(torch.as_tensor(ys.std(0) + 1e-2))
    pos = float(d["c"][tr_idx].mean())

    train = Windows(d, tr_idx, args.window, dev)
    val = Windows(d, va_idx, args.window, dev)
    del d
    g = torch.Generator(device=dev).manual_seed(1234)
    ve = torch.randint(0, val.E, (args.eval_windows,), device=dev, generator=g)
    vt = torch.randint(args.window - 1, val.T, (args.eval_windows,), device=dev, generator=g)
    print(f"model {sum(p.numel() for p in model.parameters()) / 1e3:.0f}k params, contact fraction {pos:.3f}, "
          f"device {dev}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-3), device=dev))
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev.type == "cuda" else dict(device_type="cpu",
                                                                                          enabled=False)
    log = open(out / "metrics.jsonl", "a")
    best = math.inf
    t0 = time.time()
    for step in range(1, args.steps + 1):
        x, y, c = train.sample(args.batch)
        with torch.autocast(**amp):
            tau, logit = model(x)
        loss_tau = (((tau.float() - y) / model.y_std) ** 2).mean()
        loss_c = bce(logit.float(), c)
        loss = loss_tau + args.contact_weight * loss_c
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0 or step == 1:
            print(f"step {step:6d}  loss_tau {loss_tau.item():.4f}  loss_contact {loss_c.item():.4f}  "
                  f"{(time.time() - t0) / step * 1000:.1f} ms/step", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate(model, val, ve, vt)
            m.update(step=step, loss_tau=loss_tau.item(), time_s=round(time.time() - t0, 1))
            log.write(json.dumps(m) + "\n")
            log.flush()
            print(f"eval {step}: tau_ext RMSE {m['rmse_mean']:.3f} N m (no contact {m['rmse_no_contact_mean']:.3f}), "
                  f"contact P {m['contact_precision']:.2f} R {m['contact_recall']:.2f}  per joint {m['rmse']}",
                  flush=True)
            if m["rmse_mean"] < best:
                best = m["rmse_mean"]
                torch.save(dict(model=model.state_dict(), config=vars(args), metrics=m), out / "model.pt")
    print(f"done in {time.time() - t0:.0f}s, best val RMSE {best:.3f} N m -> {out / 'model.pt'}")


if __name__ == "__main__":
    main()

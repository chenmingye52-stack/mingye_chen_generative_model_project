"""Train a diffusion-style posterior:  python train_diff.py fm|edm [steps] [batch]
Same simulator, preprocessing ("het" pipeline), embedding net and number of
simulations as train.py het; only the density estimator differs."""
import sys, time, json, copy, numpy as np, torch, os
import npe, diffusion as df
kind = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 15000
B = int(sys.argv[3]) if len(sys.argv) > 3 else 512
torch.set_num_threads(int(os.environ.get("NTHREADS", 2))); torch.manual_seed(0)
LR = float(os.environ.get("LR", 5e-4)); K = 4
rng = np.random.default_rng(321 if kind == "fm" else 654)
model = df.DiffPE(npe.n_inputs("het"), kind)
ema = copy.deepcopy(model).eval()                      # exponential moving average of the weights (used for inference)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.03)
vrng = np.random.default_rng(999)                      # same validation simulations as train.py
val = [npe.simulate_batch(1000, "het", vrng) for _ in range(2)]
log = []; t0 = time.time(); run = 0.0
for step in range(1, steps + 1):
    x, c, z = npe.simulate_batch(B, "het", rng)
    loss = model.loss(z, x, c, K)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step(); sched.step()
    d = min(0.999, (1 + step) / (10 + step))
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(d).add_(pm, alpha=1 - d)
    run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
    if step % 250 == 0 or step == steps:
        row = dict(step=step, train=run, time=time.time() - t0)
        if step % 1500 == 0 or step == steps:           # comparable metric: validation -log q via the ODE (300 events)
            x, c, z = val[0]
            row["val"] = float(-ema.log_prob(z[:300], ema.ctx(x[:300], c[:300]), n_steps=32).mean())
        log.append(row); print(json.dumps(row), flush=True)
        torch.save(ema.state_dict(), f"model_{kind}.pt")
        json.dump(log, open(f"trainlog_{kind}.json", "w"))

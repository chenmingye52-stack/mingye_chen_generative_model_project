"""Train an NPE model:  python train.py het|raw [steps] [batch]"""
import sys, time, json, numpy as np, torch, os
import npe
mode = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 9000
B = int(sys.argv[3]) if len(sys.argv) > 3 else 512
torch.set_num_threads(int(os.environ.get("NTHREADS", 2))); torch.manual_seed(0)
rng = np.random.default_rng(123 if mode == "het" else 456)
model = npe.NPE(npe.n_inputs(mode))
RESUME = os.environ.get("RESUME")           # continue from model_{mode}.pt with a lower learning rate
LR = float(os.environ.get("LR", 1e-3))
old_log = []
if RESUME:
    model.load_state_dict(torch.load(f"model_{mode}.pt")); old_log = json.load(open(f"trainlog_{mode}.json"))
    rng = np.random.default_rng(int(RESUME) + (0 if mode == "het" else 1))
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.03)
vrng = np.random.default_rng(999)
val = [npe.simulate_batch(1000, mode, vrng) for _ in range(2)]
log = list(old_log); s0 = log[-1]["step"] if log else 0; tprev = log[-1]["time"] if log else 0
t0 = time.time(); run = 0.0
for step in range(1, steps + 1):
    x, c, z = npe.simulate_batch(B, mode, rng)
    loss = -model.log_prob(z, x, c).mean()
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step(); sched.step()
    run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
    if step % 250 == 0 or step == steps:
        model.eval()
        with torch.no_grad():
            vl = np.mean([-model.log_prob(z, x, c).mean().item() for x, c, z in val])
        model.train()
        log.append(dict(step=s0 + step, train=run, val=vl, time=tprev + time.time() - t0))
        print(json.dumps(log[-1]), flush=True)
        torch.save(model.state_dict(), f"model_{mode}.pt")
        json.dump(log, open(f"trainlog_{mode}.json", "w"))

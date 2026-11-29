"""Train the wrist-camera perception net (cap_net.py) on Modal; evaluate it on held-out launches (other seeds =
other camera jitter and states). Rehearsal only: weights come back to data/cap/ and are deleted at the end.

  env -u PYTHONPATH .venv/bin/modal volume create rc-cap
  env -u PYTHONPATH .venv/bin/modal volume put rc-cap data/cap/percep /percep
  env -u PYTHONPATH .venv/bin/modal run isaac_standin/cap/modal_cap_train.py --test-seeds 909 --epochs 20
  env -u PYTHONPATH .venv/bin/modal volume delete rc-cap --yes
"""
import io
import json
import os
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
VOL = modal.Volume.from_name("rc-cap", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.7.0", "torchvision==0.22.0", "opencv-python-headless==4.11.0.86", "numpy<2.3")
    .run_commands("python -c \"import torchvision; torchvision.models.resnet18(weights='IMAGENET1K_V1')\"")
    .add_local_file(HERE / "cap_net.py", "/rc/cap_net.py")
)
app = modal.App("rc-cap-train", image=image)

LABEL_KEYS = ["part_rel", "part_psi", "part_vis", "part_dist", "pocket_rel", "pocket_psi", "pocket_vis", "pocket_dist",
              "seated", "in_hand", "tcp_z", "closure", "phase", "seed", "env", "step"]


def _decode(buf):
    import cv2
    import numpy as np
    return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]


def load_shards(paths):
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    imgs, labs = [], {k: [] for k in LABEL_KEYS}
    pool = ThreadPoolExecutor(16)
    for p in paths:
        z = np.load(p)
        jp, offs = z["jpeg"], z["offs"]
        bufs = [jp[offs[i]:offs[i + 1]].tobytes() for i in range(len(offs) - 1)]
        imgs.append(np.stack(list(pool.map(_decode, bufs))))
        for k in LABEL_KEYS:
            labs[k].append(z[k])
    return np.concatenate(imgs), {k: np.concatenate(v) for k, v in labs.items()}


@app.function(volumes={"/vol": VOL}, gpu="H100", cpu=16, memory=65536, timeout=2 * 3600)
def train(test_seeds: str, epochs: int = 20, batch: int = 256, lr: float = 5e-4, part: str = "square"):
    import sys
    import numpy as np
    import torch
    import torch.nn.functional as Fn
    sys.path.insert(0, "/rc")
    from cap_net import CapNet, I_PV, I_PP, I_PC, I_KV, I_KP, I_KC, I_SEAT, I_HAND, POS_SCALE

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    tests = {int(s) for s in test_seeds.split(",") if s}
    shards = sorted(Path("/vol/percep").glob("shard_*.npz"))
    tr_p = [p for p in shards if int(p.name.split("_s")[1].split("_")[0]) not in tests]
    te_p = [p for p in shards if int(p.name.split("_s")[1].split("_")[0]) in tests]
    Xtr, Ltr = load_shards(tr_p)
    Xte, Lte = load_shards(te_p)
    t_load = time.time() - t0
    print(f"train {len(Xtr)} imgs from {len(tr_p)} shards, test {len(Xte)} from {len(te_p)}; load {t_load:.0f}s",
          flush=True)
    dev = "cuda"

    def lab_tensor(L):
        T = lambda k: torch.from_numpy(np.asarray(L[k], np.float32))  # noqa: E731
        return torch.cat([T("part_rel"), T("part_psi")[:, None], T("part_vis")[:, None], T("pocket_rel"),
                          T("pocket_psi")[:, None], T("pocket_vis")[:, None], T("seated")[:, None],
                          T("in_hand")[:, None], T("tcp_z")[:, None], T("closure")[:, None]], 1)

    Xg = torch.from_numpy(Xtr).to(dev)
    Yg = lab_tensor(Ltr).to(dev)
    model = CapNet(pretrained=True).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = len(Xg) // batch
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.05)
    yaw_w = 1.0 if part == "square" else 0.0

    def loss_fn(out, y):
        pv, kv = y[:, 4], y[:, 9]
        l_vis = Fn.binary_cross_entropy_with_logits(out[:, I_PV], pv) + \
            Fn.binary_cross_entropy_with_logits(out[:, I_KV], kv)
        l_cls = Fn.binary_cross_entropy_with_logits(out[:, I_SEAT], y[:, 10]) + \
            0.5 * Fn.binary_cross_entropy_with_logits(out[:, I_HAND], y[:, 11])
        # positions in cm, masked by visibility
        ep = (out[:, I_PP] * POS_SCALE * 100 - y[:, 0:3] * 100).abs().sum(-1)
        ek = (out[:, I_KP] * POS_SCALE * 100 - y[:, 5:8] * 100).abs().sum(-1)
        l_pos = (ep * pv).sum() / pv.sum().clamp_min(1) + (ek * kv).sum() / kv.sum().clamp_min(1)
        cp = torch.stack([torch.cos(4 * y[:, 3]), torch.sin(4 * y[:, 3])], -1)
        ck = torch.stack([torch.cos(4 * y[:, 8]), torch.sin(4 * y[:, 8])], -1)
        yp = ((out[:, I_PC] - cp) ** 2).sum(-1)
        yk = ((out[:, I_KC] - ck) ** 2).sum(-1)
        l_yaw = yaw_w * (yp * pv).sum() / pv.sum().clamp_min(1) + (yk * kv).sum() / kv.sum().clamp_min(1)
        return l_pos + l_vis + l_cls + l_yaw, dict(pos=l_pos.item(), vis=l_vis.item(), cls=l_cls.item(),
                                                   yaw=l_yaw.item())

    def augment(x):
        x = x.float()
        n = x.shape[0]
        g = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.75, 1.25)
        sh = torch.empty(n, 1, 1, 3, device=dev).uniform_(-15, 15)
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        ctr = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
        x = (x - mean) * ctr + mean
        x = x * g + sh + torch.randn_like(x) * 3.0
        return x.clamp(0, 255)

    curve = []
    t_tr = time.time()
    step = 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xg), device=dev)
        agg = {}
        for i in range(steps_per_epoch):
            idx = perm[i * batch:(i + 1) * batch]
            y = Yg[idx]
            out = model(augment(Xg[idx]), y[:, 12:14])
            loss, parts = loss_fn(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
        rec = {k: round(v / steps_per_epoch, 4) for k, v in agg.items()}
        rec.update(epoch=ep + 1, wall_s=round(time.time() - t_tr, 1))
        curve.append(rec)
        print(rec, flush=True)
    t_train = time.time() - t_tr

    # ---- held-out evaluation
    model.eval()
    preds = []
    Xt = torch.from_numpy(Xte)
    Yt = lab_tensor(Lte)
    t_inf = time.time()
    with torch.no_grad():
        for i in range(0, len(Xt), 512):
            x = Xt[i:i + 512].to(dev)
            y = Yt[i:i + 512].to(dev)
            preds.append(model(x, y[:, 12:14]).float().cpu())
    torch.cuda.synchronize()
    inf_ms_per_img = (time.time() - t_inf) / max(1, len(Xt)) * 1000
    P = torch.cat(preds).numpy()
    buf = io.BytesIO()
    torch.save({"model": model.state_dict()}, buf)
    gpu = torch.cuda.get_device_name(0)
    return dict(weights=buf.getvalue(), preds=P, test_labels={k: np.asarray(v) for k, v in Lte.items()},
                summary=dict(gpu=gpu, n_train=len(Xtr), n_test=len(Xte), train_shards=[p.name for p in tr_p],
                             test_shards=[p.name for p in te_p], epochs=epochs, batch=batch, lr=lr, load_s=round(t_load),
                             train_s=round(t_train), total_s=round(time.time() - t0),
                             infer_ms_per_img_b512=round(inf_ms_per_img, 3), curve=curve))


@app.function(cpu=1, timeout=600)
def ping():
    import sys
    sys.path.insert(0, "/rc")
    import torch
    from cap_net import CapNet
    m = CapNet(pretrained=True)
    return dict(torch=torch.__version__, params_M=round(sum(p.numel() for p in m.parameters()) / 1e6, 2))


@app.local_entrypoint()
def main(test_seeds: str = "909", epochs: int = 20, batch: int = 256, lr: float = 5e-4, part: str = "square",
         out: str = "data/cap/capnet.pt"):
    import numpy as np
    t = time.time()
    r = train.remote(test_seeds, epochs, batch, lr, part)
    wall = time.time() - t
    os.makedirs(os.path.dirname(ROOT / out), exist_ok=True)
    (ROOT / out).write_bytes(r["weights"])
    np.savez(ROOT / out.replace(".pt", "_testpreds.npz"), preds=r["preds"], **r["test_labels"])
    s = r["summary"]
    s["client_wall_s"] = round(wall)
    os.makedirs(HERE / "results", exist_ok=True)
    name = Path(out).stem
    (HERE / "results" / f"train_{name}.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "curve"}, indent=1))

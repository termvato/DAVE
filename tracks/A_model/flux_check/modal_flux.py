"""FLUX 3 Action feasibility check inside the judged image (Track A). Inference only, no training.

The FLUX 3 Action Hub repos (droid, so101, base) are gated ("auto") and our HF account has not accepted the gate
(403 on 28 Nov), and no HF token may go to Modal. So this builds the DROID policy with the exact architecture of
LeRobot 0.7.0's flux3 policy and RANDOM weights:
  * DiT: default JointSingleSeqParams (hidden 3072, 5 double + 28 single blocks), video/video_cond + action streams
  * Video VAE: default ViTNormInferenceParams, random init (needs NATTEN; forced to the flex-fna backend)
  * Text encoder: Qwen/Qwen3-VL-4B-Instruct (public; the base repo's text_encoder is "an unmodified copy" per card)
  * Config: DROID reference settings from lerobot v0.7.0 tests/policies/flux3/helpers.py (frame conditioning,
    camera_layout="droid", canvas 544x736, 8-dim state/action, chunk 32 at 15 Hz)
Latency and memory do not depend on weight values, so they transfer; the action values are meaningless.

  env -u PYTHONPATH .venv/bin/modal run tracks/A_model/flux_check/modal_flux.py::bench
  env -u PYTHONPATH .venv/bin/modal run tracks/A_model/flux_check/modal_flux.py::bench --compile
"""
import json
import time

import modal

JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
VOL = modal.Volume.from_name("rc-rehearsal", create_if_missing=True)
image = (
    modal.Image.from_registry(JUDGED).entrypoint([])
    .env({"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0", "HF_HOME": "/vol/hf_flux",
          "F3_NATTEN_BACKEND": "flex-fna", "TOKENIZERS_PARALLELISM": "false"})
)
app = modal.App("rc-a-flux-check")
TEXT_ENCODER = "Qwen/Qwen3-VL-4B-Instruct"
CAMS = ["observation.images.wrist", "observation.images.left", "observation.images.right"]


def _smi_poller(stop, peak):
    import subprocess
    while not stop.is_set():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.strip().splitlines()
            peak[0] = max(peak[0], int(out[0]))
        except Exception:
            pass
        stop.wait(0.2)


def _head_mismatch_demo():
    """Tiny-DiT CPU demo of what an 8-dim (DROID) checkpoint does when loaded into a 7-dim (UR12e 6 + gripper) policy."""
    import tempfile

    import torch
    from safetensors.torch import save_file
    from torch import nn

    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.flux3 import Flux3Config, Flux3Policy

    class FakeVAE:
        module = nn.Identity()

    class Tiny(Flux3Policy):
        def _build_video_vae(self, config):
            return FakeVAE()

        def _build_text_encoder(self, config):
            return nn.Identity()

    def cfg(dim):
        inputs = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 360, 640)) for k in CAMS}
        inputs["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(dim,))
        return Flux3Config(**_droid_kwargs(), input_features=inputs,
                           output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(dim,))},
                           dit_config={"hidden_size": 64, "num_heads": 2, "depth": 1, "depth_single_blocks": 1,
                                       "axes_dim": [8, 8, 8, 8], "context_in_dim": 32},
                           dtype=torch.float32, device="cpu")

    out = {}
    p8 = Tiny(cfg(8))
    f = tempfile.mktemp(suffix=".safetensors")
    save_file({k: v.contiguous() for k, v in p8.state_dict().items()}, f)
    for strict in (True, False):
        try:
            Flux3Policy._load_as_safetensor(Tiny(cfg(7)), f, "cpu", strict)
            out[f"strict={strict}"] = "loaded (embodiment heads re-initialised fresh, trunk kept)"
        except Exception as e:  # noqa: BLE001
            out[f"strict={strict}"] = f"{type(e).__name__}: {str(e)[:300]}"
    out["head_keys"] = sorted(k for k in p8.state_dict() if k.startswith(("dit.emb_in.action", "dit.final_layer.action")))
    return out


def _droid_kwargs():
    # FRAME_REFERENCE_SETTINGS + droid_config() from lerobot v0.7.0 tests/policies/flux3/helpers.py (inference fields)
    return dict(conditioning="frame", condition_on_past_actions=False, action_representation="absolute",
                text_fixed_length=None, video_position_fps=None, history_snapshots=1, separate_timesteps=False,
                conditioning_noise_max=0.0, loss_reduction="joint_tokens", gradient_checkpointing=False,
                n_obs_steps=1, chunk_size=32, n_action_steps=32, fps=15.0, gripper_flip_dims=[-1],
                camera_keys=CAMS, camera_layout="droid", canvas_hw=(544, 736), text_encoder_id=TEXT_ENCODER,
                video_vae_id=None, trunk_weights=None)


@app.function(image=image, volumes={"/vol": VOL}, gpu=["RTX-PRO-6000", "H100", "A100-80GB"], cpu=8,
              memory=98304, timeout=3600)
def run(compile: bool = False, n_calls: int = 10, state_dim: int = 8, flex_compile: bool = True,
        vae_mode: str = "reference"):
    import logging
    import os
    import threading

    import torch

    logging.basicConfig(level=logging.INFO)
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "natten_env": os.environ.get("F3_NATTEN_BACKEND"), "state_dim": state_dim}
    try:
        import natten
        import lerobot
        import transformers
        res.update(natten=natten.__version__, lerobot=lerobot.__version__, transformers=transformers.__version__)
    except Exception as e:  # noqa: BLE001
        res["import_err"] = repr(e)
    stop, smi = threading.Event(), [0]
    threading.Thread(target=_smi_poller, args=(stop, smi), daemon=True).start()

    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.flux3 import Flux3Config, Flux3Policy
    from lerobot.policies.flux3.f3 import build_action_dit, video_vae as vv
    from lerobot.policies.flux3.f3.text_encoder import load_text_encoder

    t = {}
    res["flex_compile"] = flex_compile
    if flex_compile:
        # Run 1 (eager flex-fna) asked for a 9448 GiB dense block mask in the VAE's na3d. NATTEN can build the
        # block mask (and run flex attention) under torch.compile instead; it is opt-in and flagged "unverified".
        import natten
        natten.allow_flex_compile()
        _orig = vv._natten_attention_kwargs

        def _patched(q, k, v):
            kw = _orig(q, k, v)
            kw["torch_compile"] = True
            return kw

        vv._natten_attention_kwargs = _patched

    class GpuBuilt(Flux3Policy):  # build the random DiT straight on the GPU (CPU init of ~5B params is slow)
        def _build_dit(self, config):
            t0 = time.time()
            m = build_action_dit(self.dit_params, None, modality=self.modality, device="cuda", dtype=self.dtype_)
            torch.cuda.synchronize(); t["dit_build_s"] = round(time.time() - t0, 1)
            return m

        def _build_video_vae(self, config):
            t0 = time.time(); m = super()._build_video_vae(config); t["vae_build_s"] = round(time.time() - t0, 1)
            return m

        def _build_text_encoder(self, config):
            t0 = time.time(); m = load_text_encoder(config.text_encoder_id, device="cpu")
            t["qwen_load_s"] = round(time.time() - t0, 1)
            return m

    inputs = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 360, 640)) for k in CAMS}
    inputs["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(state_dim,))
    cfg = Flux3Config(**_droid_kwargs(), input_features=inputs,
                      output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(state_dim,))},
                      dtype=torch.bfloat16, device="cuda")
    t0 = time.time()
    policy = GpuBuilt(cfg)
    t1 = time.time()
    policy.to("cuda").eval()
    torch.cuda.synchronize()
    t["to_cuda_s"] = round(time.time() - t1, 1)
    t["construct_total_s"] = round(time.time() - t0, 1)
    VOL.commit()  # keep the Qwen download cached for the next run
    res["timings"] = t
    res["params_B"] = {"dit": round(sum(p.numel() for p in policy.dit.parameters()) / 1e9, 3),
                       "vae": round(sum(p.numel() for p in policy.frozen.video_vae.module.parameters()) / 1e9, 3),
                       "qwen": round(sum(p.numel() for p in policy.frozen.text_encoder.parameters()) / 1e9, 3)}
    res["static_alloc_GiB"] = round(torch.cuda.memory_allocated() / 2**30, 2)

    g = torch.Generator().manual_seed(0)
    batch = {k: torch.rand(1, 3, 360, 640, generator=g).cuda() for k in CAMS}
    batch["observation.state"] = torch.rand(1, state_dim, generator=g).cuda()
    batch["task"] = ["Put the bolt in the tray."]

    def timed(n):
        ms = []
        for _ in range(n):
            torch.cuda.synchronize(); a = time.time()
            out = policy.predict_action_chunk(batch)
            torch.cuda.synchronize(); ms.append(round((time.time() - a) * 1000, 1))
        return ms, out

    # VAE encode alone (one 544x736 canvas, T=1)
    from lerobot.policies.flux3.f3 import packing
    res["vae_mode"] = vae_mode
    if vae_mode == "single":
        # Reference DROID inference repeats the frame to a 45-frame chunk (1.13M VAE tokens at 544x736) and keeps
        # the first latent; encode_task encodes the single frame (T=1, the na2d path, as SO-101 snapshots do).
        policy.frozen.video_vae.encode = policy.frozen.video_vae.encode_task
    torch.cuda.reset_peak_memory_stats()
    cams = policy._cameras(batch)[:, :, :1]
    canvas = packing.materialize_video(cams[0], None, "cuda", layout=cfg.camera_layout, canvas_hw=cfg.canvas_hw)
    enc = []
    try:
        for _ in range(6):
            torch.cuda.synchronize(); a = time.time()
            packed = policy.packer.pack_video(cfg, policy.frozen.video_vae, canvas[None], targets=False)
            torch.cuda.synchronize(); enc.append(round((time.time() - a) * 1000, 1))
        res["vae_encode_ms"] = enc
        res["vae_peak_alloc_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        res["packed_shapes"] = {k: list(v.shape) for k, v in packed.items() if hasattr(v, "shape")}
    except Exception as e:  # noqa: BLE001
        # Measure the rest with a shape-faithful fake VAE (as in lerobot's tests): /32 spatial, /4 temporal, 96 ch
        res["vae_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        import torch.nn.functional as F
        from torch import nn

        class FakeVAE:
            module = nn.Identity()
            proj = torch.randn(96, 3).cuda() * 0.1

            def encode(self, video, **kw):
                b, c, tt, h, w = video.shape
                x = video.float()[:, :, ::4]
                tp = x.shape[2]
                x = F.avg_pool2d(x.transpose(1, 2).reshape(-1, c, h, w), 32)
                x = torch.einsum("nchw,oc->nohw", x, self.proj)
                return x.reshape(b, tp, 96, h // 32, w // 32).transpose(1, 2).to(torch.bfloat16)

            encode_task = encode

        policy.frozen.video_vae = FakeVAE()
        torch.cuda.empty_cache()
        res["NOTE"] = "VAE failed; variant latencies below EXCLUDE the real VAE encode (fake VAE)"
    res["natten_backend_used"] = dict(vv._natten_backends)

    variants = [("base_4step_cfg4/1", 4, 4.0, 1.0), ("gd-like_4step_noCFG", 4, 1.0, 1.0),
                ("2step_noCFG", 2, 1.0, 1.0), ("sd-like_1step_noCFG", 1, 1.0, 1.0)]
    res["variants"] = {}
    for name, steps, gv, ga in variants:
        policy.config.num_inference_steps, policy.config.guidance_scale = steps, gv
        policy.config.guidance_scale_action = ga
        torch.cuda.reset_peak_memory_stats()
        a = time.time(); first, out = timed(1); warm_s = round(time.time() - a, 1)
        ms, out = timed(n_calls)
        s = sorted(ms)
        res["variants"][name] = {"first_call_s": warm_s, "ms": ms, "median_ms": s[len(s) // 2], "max_ms": s[-1],
                                 "peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                                 "out_shape": list(out.shape), "finite": bool(torch.isfinite(out).all())}
        print(name, res["variants"][name], flush=True)

    if compile:
        policy.config.compile_model = True
        policy._compiled_dit = None
        for name, steps, gv, ga in [("gd-like_4step_noCFG+compileDiT", 4, 1.0, 1.0),
                                    ("sd-like_1step_noCFG+compileDiT", 1, 1.0, 1.0)]:
            policy.config.num_inference_steps, policy.config.guidance_scale = steps, gv
            policy.config.guidance_scale_action = ga
            torch.cuda.reset_peak_memory_stats()
            try:
                a = time.time(); timed(1); warm_s = round(time.time() - a, 1)
                ms, out = timed(n_calls)
                s = sorted(ms)
                res["variants"][name] = {"first_call_incl_compile_s": warm_s, "ms": ms, "median_ms": s[len(s) // 2],
                                         "max_ms": s[-1],
                                         "peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            except Exception as e:  # noqa: BLE001
                res["variants"][name] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
            print(name, res["variants"][name], flush=True)

    stop.set(); time.sleep(0.3)
    res["nvidia_smi_peak_MiB"] = smi[0]
    try:
        res["head_mismatch_demo"] = _head_mismatch_demo()
    except Exception as e:  # noqa: BLE001
        res["head_mismatch_demo"] = f"demo failed: {type(e).__name__}: {str(e)[:300]}"
    print("RESULT " + json.dumps(res), flush=True)
    return res


@app.local_entrypoint()
def bench(compile: bool = False, n_calls: int = 10, state_dim: int = 8, flex_compile: bool = True,
          vae_mode: str = "reference"):
    from pathlib import Path

    t0 = time.time()
    res = run.remote(compile=compile, n_calls=n_calls, state_dim=state_dim, flex_compile=flex_compile,
                     vae_mode=vae_mode)
    res["wall_s_local"] = round(time.time() - t0, 1)
    out = Path(__file__).parent / f"result_{'compile' if compile else 'eager'}_dim{state_dim}_flexc{int(flex_compile)}_{vae_mode}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


@app.function(image=image, gpu="RTX-PRO-6000", cpu=8, memory=65536, timeout=1800)  # 160x160 eager needs ~85 GiB
def vae_equiv(h: int = 160, w: int = 160):
    """Random-init VAE, flex-fna eager: is encode(frame repeated to 45)[first latent] == encode_task(frame, T=1)?

    Small canvas so the eager 45-frame path fits. The encoder is causal in time, so they should match if the
    single-frame path is a faithful substitute for the reference conditioning encode.
    """
    import torch

    from lerobot.policies.flux3.f3.video_vae import load_video_vae

    torch.manual_seed(0)
    vae = load_video_vae(None, device="cuda")
    frame = torch.rand(1, 3, 1, h, w, device="cuda").to(torch.bfloat16)
    ref = vae.encode(frame)[:, :, :1].float()          # wrapper: repeats to the 45-frame chunk, keeps first latent
    one = vae.encode_task(frame)[:, :, :1].float()     # T=1, no chunking
    d = (ref - one).abs()
    res = {"gpu": torch.cuda.get_device_name(0), "shape_ref": list(ref.shape), "shape_one": list(one.shape),
           "max_abs_diff": d.max().item(), "mean_abs_diff": d.mean().item(), "ref_abs_mean": ref.abs().mean().item(),
           "rel_diff": (d.norm() / ref.norm()).item(), "finite": bool(torch.isfinite(ref).all() and torch.isfinite(one).all())}
    print("RESULT " + json.dumps(res), flush=True)
    return res


@app.local_entrypoint()
def equiv(h: int = 160, w: int = 160):
    print(json.dumps(vae_equiv.remote(h=h, w=w), indent=1))

# 18: Isaac stand-in on Modal (28 Nov 2026, 00:00 to 00:50)

Owner: Isaac-on-Modal agent. Modal spend: about 0.65 dollars (Modal billing 0.55 at 00:44 plus the last H100 run).
No volume created, no account, key or login used. Code: `modal_isaac.py`, `isaac_standin/modal/`.
All numbers are [measured] unless tagged. The owner accepted the Omniverse licence for these runs (via the coordinator).

## 1. Bottom line

- **Good news.** Isaac Sim 5.1 + Isaac Lab v2.3.2 builds and runs headless on Modal from NVIDIA's public container,
  with no NGC login.
  - **Physics only (no cameras):** the stand-in gives exactly the laptop's result, 96/96.
    - Precision: xy 1.85 mm, yaw 0.14 deg, 9.81 s mean episode, identical to laptop run A2 at the same seed.
    - It scales to 1024 envs in one L40S container: 1024/1024 at 234,000 episodes/h, with 2.5 GB of GPU memory.
  - **Vulkan works inside Modal's gVisor sandbox:** graphics libraries are mounted, and `vulkaninfo` sees the L40S.
  - **Isaac Sim 6.2 renders camera images on a Modal L40S** (render smoke test passes, picture checked).
- **The limit.** Camera rendering with **Isaac Sim 5.1** (our stand-in, and what the laptop runs) **crashes on
  Modal**, on every GPU type.
  - Symptom: a segfault in `librtx.scenedb.plugin.so` when the RTX renderer starts, 17 to 19 s after launch.
  - Cause, with high confidence: Modal's host driver 620.70.06 is too new for Isaac Sim 5.1.
    - NVIDIA validates 5.1 on 580.65.06, and staff confirm the same scenedb crash on R590+ drivers (forum,
      Jun 2026).
    - The laptop runs 580.173.02 and works.
    - Isaac Sim 6.2 renders on the same Modal machine, so gVisor is not the cause.
  - Modal users cannot change the driver: the docs say the kernel driver is "not something you can inspect or
    change yourself".
- **Two findings for the event:**
  - **H100 cannot render Isaac RTX on Modal.** Isaac Sim 6.2 rendering on a Modal H100 died with a GPU crash
    (`VK ERROR_DEVICE_LOST`). NVIDIA's requirements page says "GPUs without RT Cores (A100, H100) are not supported".
  - **So the scoring setup must differ from what we assumed.** The brief says submissions are scored on H100s on
    Modal. [inference, not checked] So either the scoring sim renders somewhere else, or it does not use Isaac RTX
    cameras, or it is not Isaac Sim 5.1. Ask the organisers (section 7).
- **Recommendation for Saturday.**
  - Keep the camera referee and camera data generation on the laptop, unless the event sim is Isaac Sim 6.x.
  - Use Modal for physics-only sweeps, training and policy serving.
  - If the event sim is Isaac Sim 6.x / Isaac Lab 3.0, Modal L40S camera containers become viable. The stand-in must
    first be ported to Isaac Lab 3.0 (not done).
  - NVIDIA Brev, or any VM with an R580 driver, should run 5.1 cameras [inference, not checked]. It needs Vato's
    account.

## 2. What was run and what happened

| # | Test | Result |
|---|---|---|
| 1 | Anonymous pull of `nvcr.io/nvidia/isaac-sim:5.1.0` | Works without login. 7.6 GB compressed, Ubuntu 24.04, user `isaac-sim`, entrypoint `runheadless.sh`, env sets `NVIDIA_DRIVER_CAPABILITIES=all` |
| 2 | GPU stack check, no simulator (`modal_isaac.py::check`) | L40S, driver 620.70.06; `NVIDIA_DRIVER_CAPABILITIES=all` honoured; `/etc/vulkan/icd.d/nvidia_icd.json`, `libGLX_nvidia`, `libnvidia-glcore`, `libnvidia-rtcore`, `libnvoptix`, `libEGL_nvidia` mounted; `vulkaninfo` lists "NVIDIA L40S", API 1.4.357; kernel `4.19.0-gvisor` |
| 3 | Same check on A10G, L4, H100, A100-40GB | All report driver 620.70.06 and Vulkan sees the GPU |
| 4 | Stand-in, no cameras, 32 envs x 3 batches, L40S | **96/96**, grasp 96, xy 1.85 mm, yaw 0.14 deg, 9.81 s; same as laptop A2 to the digit |
| 5 | Stand-in with `--cameras`, 32 envs, L40S | **Segfault** in `librtx.scenedb.plugin.so` while creating the RTX Hydra engine (py-spy: `SimulationApp.__init__` -> `create_new_stage` -> viewport `__enable_hydra_engine`) |
| 6 | Same, 4 envs, with `--rendering_mode performance`, and with `--/ngx/enabled=false --/rtx/verifyDriverVersion/enabled=false --/rtx/post/dlss/execMode=0 --/renderer/multiGpu/enabled=false` | Same crash, same frames, every time |
| 7 | Bare Isaac Sim 5.1 render smoke test (no Isaac Lab; `isaac_standin/modal/render_smoke.py`) | Same crash during `SimulationApp` start-up: the problem is Isaac Sim 5.1's renderer, not our script |
| 8 | Same smoke test on `isaac-sim:6.2.0`, L40S | **Renders**: 224x224 RGB of a lit cube, mean 226, std 13 (`isaac_standin/modal/out/smoke62.png`) |
| 9 | Same smoke test on 6.2.0, H100 | GPU crash, `VkResult: ERROR_DEVICE_LOST` |
| 10 | Isaac Lab v2.3.2 installed on the 6.2.0 container | Builds after workarounds, but `isaaclab_assets` fails to import: `No module named 'omni.physics.tensors.impl'`. Lab 2.3.2 needs Sim 5.x; Lab v3.0.0 targets Sim 6.2 (its README and docker/.env.base) |
| 11 | Stand-in, no cameras, 64 / 128 / 256 envs (one container), and 1024 envs | All episodes succeed: 128/128, 256/256, 512/512, 1024/1024; xy 1.82 to 1.87 mm |

## 3. Measured numbers

**Throughput, physics only, L40S (Modal), stand-in default settings.** Laptop rows are from 14.

| Envs | Episodes | Success | Episodes/h | Batch wall (s) | Peak GPU mem (container) |
|---|---|---|---|---|---|
| 32 | 96 | 96 | 11,400 | 10.8, 9.8, 9.2 | 2.1 GB |
| 64 | 128 | 128 | 25,900 | 9.1, 8.3 | 2.1 GB |
| 128 | 256 | 256 | 49,500 | 9.6, 8.6 | 2.2 GB |
| 256 | 512 | 512 | 89,200 | 10.3, 9.7 | 2.2 GB |
| 1024 | 1024 | 1024 | 234,400 | 15.2 | 2.5 GB |
| laptop 32 (A2) | 96 | 96 | 15,900 | 7.7, 7.1, 6.6 | n/a |
| laptop 64 (I) | 192 | 192 | 27,400 | | n/a |

- Per batch, Modal is about 30 % slower than the laptop at 32 envs. [inference] Per-step CPU overhead, possibly from
  gVisor.
- Batch time hardly grows with env count, so use many envs per container.
- At the container price below, 1,000 physics-only episodes cost about 1 cent.

**With cameras:** no Modal number for the stand-in (it crashes). The laptop reference stays at 7,060 3-camera
episodes/h at 64 envs.

**Cold start:**

| Step | Time |
|---|---|
| `.remote()` call to function entry, image cached | 3.4 to 6.1 s |
| Same, first use of a freshly built 10.6 GB image (6.2) | 141 s |
| Isaac launch to first sim step, first launch in a new container | 25.5 s |
| Isaac launch to first sim step, later launches in the same container | 11.7 to 17.0 s |
| Total, call to first sim step, physics only | about 30 s |
| Isaac Sim 6.2 render smoke, cold container | 110 s: 39 s app start + 69 s first-frame shader compile |
| Isaac Sim 6.2 render smoke, second run in the same container | 28 s: 10 frames in 1.4 s |

The shader cache is per container. Without persisting it (Volume, or baking it into the image on a GPU build), every
camera container pays about 70 s extra.

**Image build:**
- Base layer pull plus apt: about 1 min.
- Isaac Lab install: 2 to 3 min.
- A full rebuild takes about 2.5 to 3 min (builds measured at 122 to 173 s).
- Base image: 7.6 GB compressed (5.1), 10.6 GB (6.2).

**Cost per L40S container hour** (Modal pricing page, 28 Nov):
- GPU 1.95 dollars + 8 CPU cores 0.38 + 32 GiB memory 0.26 = about 2.6 dollars per hour.
- L4 is 0.80 dollars per hour for the GPU and A10 1.10, but they render the same 5.1 crash.

## 4. Image recipe (in `modal_isaac.py::lab_image`)

```python
modal.Image.from_registry("nvcr.io/nvidia/isaac-sim:5.1.0", add_python="3.11")   # anonymous pull
  .entrypoint([])
  .env({ISAACSIM_ROOT_PATH=/isaac-sim, ISAACLAB_PATH=/workspace/isaaclab, ...})
  .apt_install(build-essential cmake git libglib2.0-0 ncurses-term wget vulkan-tools pciutils)
  git clone --depth 1 --branch v2.3.2 IsaacLab; ln -s /isaac-sim _isaac_sim
  isaaclab.sh -p -m pip install toml
  isaaclab.sh -p -m pip install --no-build-isolation flatdict==4.0.1
  isaaclab.sh -p tools/install_deps.py apt source
  pin packaging to the installed version in /etc/pip_constraints.txt
  PIP_CONSTRAINT=/etc/pip_constraints.txt isaaclab.sh --install none
  + isaac_standin scripts mounted at run time (/rc/isaac_standin)
```

Gotchas, each hit and fixed tonight:
1. **flatdict will not build.** `flatdict==4.0.1` (an isaaclab dependency) ships only an sdist whose setup.py imports
   `pkg_resources`. In pip's isolated build env (newest setuptools) the core `isaaclab` install fails silently, and
   the next extensions still install. Fix: build it without isolation first. On Sim 6.2, install `setuptools<81`
   first.
2. **Never let pip change `packaging` in Kit python.** The isaaclab deps upgrade it 23.0 to 26.x, and pinning it lower
   on 6.2 downgrades it. Either way Kit's own pip breaks for every later install
   (`pip._vendor.packaging._structures` / `_manylinux` missing). Fix: a constraints file that pins the installed
   version.
3. **`isaaclab.sh -p` prints terminal escape codes on stdout.** Do not redirect its output into config files without
   filtering.
4. **Pass the EULA variables.** `ACCEPT_EULA=Y`, `OMNI_KIT_ACCEPT_EULA=YES` and `PRIVACY_CONSENT=Y` are set only in
   the run functions. The stand-in already ends with `os._exit(0)`, so the `app.close()` hang does not matter.
5. **Modal builds every image in the app on any `modal run`.** A broken experimental image blocks all functions. Keep
   experiments in a separate app file.

## 5. Exact commands

```bash
# from the project folder
env -u PYTHONPATH .venv/bin/modal run modal_isaac.py::check --gpu L40S        # GPU/Vulkan check, no simulator
env -u PYTHONPATH .venv/bin/modal run modal_isaac.py::main --gpu L40S --tag T \
    --runs "nocam256:--num_envs 256 --num_batches 2;nocam1024:--num_envs 1024 --num_batches 1"
env -u PYTHONPATH .venv/bin/modal run modal_isaac.py::smoke --version 62 --repeat 2 --gpu L40S   # 6.2 render test
```

- Each `--runs` entry launches `standin_gen.py --headless <args>` once, one after the other in the same container.
- Each run writes `isaac_standin/modal/out/<tag>_<run>.json` (stats, timings, peak GPU memory) and `.log` (full Kit
  log).
- A run with `--save_dir` also gets a contact sheet PNG. The stand-in's other flags (`--bank_in`, `--policy_url`,
  `--style` and so on) pass through unchanged.

## 6. Options for Saturday, ranked

1. **Laptop for the camera referee and camera data (Isaac Sim 5.1), Modal for the rest.**
   - Proven numbers: laptop 7k 3-camera episodes/h.
   - On Modal:
     - Physics-only expert and physics sweeps: 234k episodes/h per L40S.
     - Training and policy serving, which already work.
   - Limit: one laptop, heat. Already seen in 16: the A1 run was stopped for laptop heat.
2. **If the event sim is Isaac Sim 6.x / Isaac Lab 3.0: Modal L40S for camera data and the referee.**
   - Rendering is proven on 6.2 under Modal.
   - Needed first:
     - Port `standin_gen.py` to Isaac Lab 3.0. The migration guide lists quaternion order, `ProxyArray` data access
       and actuator API changes; it is not a drop-in.
     - Persist the shader cache.
     - Measure camera throughput.
   - Use L40S, L4 or A10G, never H100 or A100: they have no RT cores.
3. **NVIDIA Brev, or another cloud VM with root and an R580 driver (L40S, L4 or A10G), for Isaac Sim 5.1 cameras.**
   - [inference, not checked] It should behave like the laptop, since 580 works there and NVIDIA validates 5.1 on
     580.65.06.
   - Needs an account and a login, which is Vato's to do. Running our image there is a `docker run` of the same
     recipe.
4. **Not viable:**
   - Isaac Sim 5.1 cameras on Modal (driver 620, cannot be changed by users).
   - Isaac Lab 2.3.2 on Isaac Sim 6.2.
   - Any Isaac RTX rendering on H100 or A100.

## 7. Questions for the organisers (`[CHECK]`, for Vato or the coordinator)

- Which Isaac Sim and Isaac Lab versions does the scoring sim use?
- Which GPU renders the cameras during scoring? H100 cannot run Isaac RTX: NVIDIA docs, and our Modal test.
- Is the scoring sim inside the same Modal container as the policy, or separate?

The answers decide between options 1, 2 and 3. If the event sim is 6.x, the stand-in must move to Isaac Lab 3.0
anyway, to match their physics and rendering.

## 8. Sources

- NVIDIA forum, "Isaac Sim 5.1.0 crashes on startup ... segfaulting in librtx.scenedb.plugin.so", staff replies 2
  and 16 Jun 2026: R590 driver branch "has known incompatibilities with the Omniverse RTX renderer", 5.1.0 validated
  on 580.65.06.
  https://forums.developer.nvidia.com/t/isaac-sim-5-1-0-crashes-on-startup-with-rtx-4090-on-ubuntu-24-04-4-segfaulting-in-librtx-scenedb-plugin-so-after-iommu-was-disabled/371957
- Isaac Sim requirements (latest, 6.x), read 28 Nov 2026:
  - "GPUs without RT Cores (A100, H100) are not supported".
  - Linux driver tested 595.58.03.
  - https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html
- Modal CUDA guide, read 28 Nov 2026:
  - The driver is preinstalled, and the kernel driver is "not something you can inspect or change yourself".
  - The page says 610.57.04; we measured 620.70.06.
  - https://modal.com/docs/guide/cuda
- gVisor GPU guide:
  - nvproxy supports the `graphics` capability (Vulkan) when the host allows it.
  - https://gvisor.dev/docs/user_guide/gpu
- Modal pricing, read 28 Nov 2026:
  - L40S 1.9512, A10 1.1016, L4 0.7992, H100 3.9492 dollars/h; CPU 0.047 dollars per core-hour; memory 0.008 dollars
    per GiB-hour.
  - https://modal.com/pricing
- Isaac Lab v3.0.0: README branch table and `docker/.env.base` (`ISAACSIM_VERSION=6.2.0`); migration skill
  `skills/user/migrate-2x-to-3x/SKILL.md`.
- Raw evidence: `isaac_standin/modal/out/`:
  - `gpucheck_*.json`.
  - `L40S_r1_*`, `L40S_r2_*`, `L40S_r3_*` (physics runs).
  - `L40S_dbg1_*.log` (camera crash logs, backtraces).
  - `smoke51.json`, `smoke62*.json`, `smoke62.png`.
  - `S62_r1_*` (Lab 2.3.2 on Sim 6.2).

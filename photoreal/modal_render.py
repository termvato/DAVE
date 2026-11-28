"""Headless WebGPU rendering on a Modal GPU (Linux, NVIDIA, Vulkan): the same page and render.mjs as on a Mac.

    modal run photoreal/modal_render.py                 # L4, diagnostics + 3 cameras x 4 variations
    modal run photoreal/modal_render.py --gpu H100 --random 16

Prints vulkaninfo and Chrome's backend, fails if Chrome falls back from WebGPU, and writes the PNGs to
photoreal/web/out/modal/. Needs `modal token new` once and the exported scene in web/assets/scene.
"""
from pathlib import Path

import modal

WEB = Path(__file__).resolve().parent / "web"
# Chrome finds the NVIDIA Vulkan driver through this ICD file; Modal mounts the driver libraries. libEGL_nvidia, not
# libGLX_nvidia: without an X server the GLX one fails ("Could not get vkCreateInstance") and Vulkan falls back to
# llvmpipe on the CPU (checked on an L4, 28 Nov). Modal mounts its own /etc/vulkan/icd.d/nvidia_icd.json (GLX), so
# ours lives in /opt and VK_ICD_FILENAMES selects it. remote.py render is the maintained version of this.
ICD = '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.3"}}'
CHROME_ARGS = "--use-vulkan=native --use-angle=vulkan --disable-vulkan-surface --enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "ca-certificates", "libvulkan1", "vulkan-tools", "mesa-vulkan-drivers")
    .run_commands("curl -fsSL https://deb.nodesource.com/setup_22.x | bash -", "apt-get install -y nodejs")
    .run_commands("mkdir -p /opt/vulkan", f"echo '{ICD}' > /opt/vulkan/nvidia_egl_icd.json")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "CHROME_ARGS": CHROME_ARGS, "VK_ICD_FILENAMES": "/opt/vulkan/nvidia_egl_icd.json"})
    .add_local_file(WEB / "package.json", "/web/package.json", copy=True)
    .add_local_file(WEB / "package-lock.json", "/web/package-lock.json", copy=True)
    .run_commands("cd /web && npm ci && npx playwright install --with-deps chromium")
    .add_local_dir(WEB, "/web", ignore=["node_modules", "out"])
)
app = modal.App("rc-photoreal-render", image=image)


def _run(random: int) -> dict[str, bytes]:
    import subprocess

    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
    print(subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True).stdout[-1500:])
    subprocess.run(["node", "render.mjs", "/tmp/out", "--random", str(random), "--samples", "12"], cwd="/web", check=True)
    return {p.name: p.read_bytes() for p in Path("/tmp/out").iterdir()}


@app.function(gpu="L4", timeout=900)
def render_l4(random: int) -> dict[str, bytes]:
    return _run(random)


@app.function(gpu="H100", timeout=900)
def render_h100(random: int) -> dict[str, bytes]:
    return _run(random)


@app.local_entrypoint()
def main(gpu: str = "L4", random: int = 3):
    files = (render_h100 if gpu == "H100" else render_l4).remote(random)
    out = WEB / "out" / "modal"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    print(f"{len(files)} files -> {out}")

"""Download the CC0 Poly Haven textures the modelled venue uses into web/assets/venue/ (gitignored).

    python3 fetch_venue_assets.py

Each entry: Poly Haven asset id -> maps used. Licence: CC0 (https://polyhaven.com/license).
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / "web" / "assets" / "venue"
RES = "2k"
TEXTURES = {
    "laminate_floor_02": ("Diffuse", "nor_gl", "Rough"),   # pale oak planks (venue floor)
    "painted_plaster_wall": ("Diffuse", "nor_gl", "Rough"),  # white walls
    "concrete_floor_painted": ("Diffuse", "nor_gl", "Rough"),  # dark exposed ceiling slab
}


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "photoreal-asset-fetch/1.0"})  # the API refuses Python's default agent
    return urllib.request.urlopen(req).read()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for asset, maps in TEXTURES.items():
        files = json.loads(get(f"https://api.polyhaven.com/files/{asset}"))
        for m in maps:
            url = files[m][RES]["jpg"]["url"]
            dest = OUT / f"{asset}_{m.lower()}.jpg"
            if not dest.exists():
                dest.write_bytes(get(url))
            print(dest.name, url)
    (OUT / "VENDORED.md").write_text("Poly Haven textures, CC0 (https://polyhaven.com/license), fetched by "
                                     "photoreal/fetch_venue_assets.py: " + ", ".join(TEXTURES) + "\n")


if __name__ == "__main__":
    main()

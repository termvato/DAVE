"""Episode world memory (RCP_EPMEM, track MV): one belief per part for the current repetition only.

Each belief: part type, last position, how often and when it was last seen, status (table / ghost). Reset on every
new episode id; nothing is kept across repetitions or tasks (contest rule).
"""
from __future__ import annotations

import numpy as np

from . import geometry as G


def _shape(pid: str) -> str:
    return G.KIT.get(pid, {}).get("shape", pid)


class EpisodeMemory:
    def __init__(self, ep) -> None:
        self.ep = ep
        self.beliefs: list[dict] = []
        self.ghosts: list[dict] = []

    def ghost(self, pid: str, pos, step: int) -> None:
        self.ghosts.append(dict(shape=_shape(pid), xy=np.asarray(pos, float)[:2].copy(), step=step))

    def is_ghost(self, part, r: float = 0.03) -> bool:
        return any(g["shape"] == _shape(part.part_id) and np.linalg.norm(g["xy"] - part.pos[:2]) < r
                   for g in self.ghosts)

    def revive(self, part, r: float = 0.03) -> bool:
        """Drop the (not yet revived) ghost at this part's place; True if one was dropped."""
        for g in self.ghosts:
            if (g["shape"] == _shape(part.part_id) and np.linalg.norm(g["xy"] - part.pos[:2]) < r
                    and not g.get("revived")):
                g["revived"] = True
                g["xy"] = np.array([1e3, 1e3])  # inactive
                return True
        return False

    def observe(self, parts: dict, step: int) -> None:
        """Fuse a survey's table parts into the beliefs (same shape within 3 cm = same part)."""
        for n, p in parts.items():
            if p.extra.get("on_fixture"):
                continue
            best = None
            for b in self.beliefs:
                if b["shape"] == _shape(p.part_id):
                    d = float(np.linalg.norm(b["xy"] - p.pos[:2]))
                    if d < 0.03 and (best is None or d < best[0]):
                        best = (d, b)
            if best is None:
                self.beliefs.append(dict(shape=_shape(p.part_id), pid=p.part_id, xy=p.pos[:2].copy(), seen=1,
                                         last=step))
            else:
                b = best[1]
                b["xy"], b["seen"], b["last"] = p.pos[:2].copy(), b["seen"] + 1, step

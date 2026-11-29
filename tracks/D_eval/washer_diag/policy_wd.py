"""Dev-only entry point: the build's own CodePolicy with the washer diagnostics (wdiag.py) installed after load.
diag_modal.py copies this file and wdiag.py into a build's rcpolicy/ and points manifest.json here."""
from __future__ import annotations

from .policy import CodePolicy as _Base


class CodePolicy(_Base):
    def load(self) -> None:
        super().load()
        from . import wdiag

        wdiag.install(self)

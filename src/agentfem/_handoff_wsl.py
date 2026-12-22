# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Direct transport to an explicitly selected, installed WSL2 distribution."""
from __future__ import annotations

from pathlib import Path
import os
import shutil

from ._handoff_files import copy_files, local, portable_names, relative
from ._handoff_ssh import Target


class WSLTarget(Target):
    """Use Windows' WSL bridge with the same POSIX worker and receipt as SSH."""

    _transport = "WSL2"

    def __post_init__(self):
        if self.config is not None:
            raise ValueError("AFM-WSL2-TARGET: no SSH config required")
        super().__post_init__()
        relative(self.host)
        if self.root.split("/")[1] == "mnt":
            raise ValueError("AFM-WSL2-TARGET: use a Linux workspace outside /mnt")
        relative(self.root[1:])

    def _command(self):
        if os.name != "nt":
            raise ValueError("AFM-WSL2-HOST: select the distribution from native Windows")
        return [str(Path(os.environ["SystemRoot"]) / "System32" / "wsl.exe"),
                "--distribution", self.host, "--cd", "/", "--exec",
                *self._worker_command(), "--wsl2"]

    def _directory(self, remote):
        if not remote.startswith(self.root + "/"):
            raise ValueError("AFM-WSL2-PATH: outside the configured workspace")
        share = Path(f"//wsl.localhost/{self.host}/")
        return local(share, remote[1:])

    def _transfer(self, direction, folder, remote, names):
        directory = self._directory(remote)
        if direction == "put":
            copy_files(folder, directory, names)
            return
        if direction != "get":
            raise ValueError("AFM-WSL2-TRANSFER: expected get or put")
        for name in portable_names(names):
            dest = local(folder, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            # _payload only retains prefixes verified against the selected run.
            with local(directory, name).open("rb") as src, dest.open("ab") as out:
                src.seek(out.tell())
                shutil.copyfileobj(src, out)

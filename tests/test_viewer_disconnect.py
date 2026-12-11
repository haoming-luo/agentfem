"""A viewer belongs to its connected tabs, not to the terminal or an IP."""

import asyncio
import os
import re
import sys

import pytest


def test_two_tabs_keep_the_viewer_alive_until_the_last_disconnects(tmp_path):
    aiohttp = pytest.importorskip("aiohttp")
    pytest.importorskip("pyvista")
    pytest.importorskip("trame_vtk")
    pytest.importorskip("trame_vuetify")

    async def exercise():
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-u", "-m", "agentfem.viewer", str(tmp_path),
            "--no-browser", "--port", "0", "--idle-timeout", "3",
            env={**os.environ, "PYVISTA_OFF_SCREEN": "true"},
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        async def endpoint():
            lines = []
            while line := await proc.stdout.readline():
                lines.append(line.decode(errors="replace"))
                match = re.search(r"http://(?:localhost|127\.0\.0\.1):(\d+)",lines[-1])
                if match:
                    return f"http://127.0.0.1:{match[1]}/ws"
            pytest.fail("Viewer exited before listening: "+"".join(lines)[-2000:])
        try:
            url = await asyncio.wait_for(endpoint(), 60)
            async with aiohttp.ClientSession() as client:
                async with client.ws_connect(url) as first, client.ws_connect(url) as second:
                    await first.close()
                    await asyncio.sleep(4)
                    assert proc.returncode is None and not second.closed
                assert await asyncio.wait_for(proc.wait(), 12) == 0
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
    asyncio.run(exercise())

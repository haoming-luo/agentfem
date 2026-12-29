# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Complete a staging copy of an authenticated AgentFEM kit on the packaging host."""
import argparse
from pathlib import Path
import runpy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fetch-missing", action="store_true", help="Fetch missing locked archives on the builder")
    options = parser.parse_args()
    prepare = runpy.run_path(str(Path(__file__).with_name("prepare.py")))
    prepare["complete_offline_kit"](options.kit, options.cache, fetch_missing=options.fetch_missing)

# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Run under mpirun -n 2. Each rank exercises the same controller."""

from types import SimpleNamespace

import pytest

MPI = pytest.importorskip("mpi4py.MPI")
from validation.portability import verify_matrix_free_mpi as control


COMM = MPI.COMM_WORLD
pytestmark = pytest.mark.skipif(COMM.size != 2, reason="Requires two MPI ranks")


def _run(**options):
    values = dict(element="tet4", device="cpu", n=2, loads=3, fail_rank=None, host_staging=False)
    report = control.qualify(COMM, SimpleNamespace(**(values | options)))
    # A fresh collective proves every worker exited its command loop.
    assert COMM.allgather(report) == [report, report]
    return report


@pytest.mark.parametrize("element", ["tet4", "hex8"])
def test_two_rank_matrix_free_control(element):
    result = _run(element=element)
    assert result["status"] == "passed"
    assert sum(part["cells"] for part in result["ranks"]) == result["cells"]
    assert result["extra_interface_nodes"] == 15
    assert max(result["max_abs"].values()) < 1.e-9
    assert max(result["residual_norm"]) < 1.e-9


@pytest.mark.parametrize("rank", [0, 1])
def test_cancel_reduction_on_one_local_exception(rank):
    result = _run(fail_rank=rank)
    assert result["status"] == "failed"
    assert f"rank {rank}" in result["detail"] and "injected local action" in result["detail"]


def test_worker_setup_error_and_owner_verification_error(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("local control fault")

    with monkeypatch.context() as patch:
        if COMM.rank == 1:
            patch.setattr(control, "_prepare", fail)
        setup = _run()
        assert setup["status"] == "failed" and "rank 1" in setup["detail"]
    monkeypatch.setattr(control, "_error", fail)
    comparison = _run()
    assert comparison["status"] == "failed" and "local control fault" in comparison["detail"]

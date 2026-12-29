# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed trial-domain failures; only an owning Procedure may choose to retry."""


class MaterialReturnError(RuntimeError):
    """A valid trial failed the local constitutive convergence test.

    The caller may retry a smaller increment, never accept the failed row.
    Batch adapters map point_id back to the input order as they unwind.
    """

    def __init__(self, message, replay, *, point_id=None):
        import json
        super().__init__(message + " Replay: " + json.dumps(replay, separators=(",", ":")))
        self.replay = replay
        self.point_id = point_id


class RecoverableTrialError(ValueError):
    """A provisional evaluation is outside a supported provider's domain.

    This is not permission to skip points or accept an invalid state. Outside
    a trial/backtracking boundary the exception remains an ordinary failure.
    Unsupported features and invalid input must not use this exception.
    """

    def __init__(
        self, message: str, *, code: str, provider: str, status: str,
        point_id: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.provider = str(provider)
        self.status = str(status)
        self.point_id = None if point_id is None else int(point_id)

    def details(self) -> dict[str, str | int | None]:
        return dict(code=self.code, provider=self.provider, status=self.status,
                    point_id=self.point_id, recovery="reduce_provisional_step")

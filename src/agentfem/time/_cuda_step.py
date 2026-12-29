# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional graph replay for a fixed-shape, single-device explicit increment."""


class WindowGraphs:
    """Two bounded captures, one per transaction bank of a single operator.

    Replay writes directly into the selected spare bank. Never use the graph
    associated with the current accepted bank. The owner stages the motion
    prefix and resets its cursor before every call. A different dt or storage
    invalidates the corresponding slot. Observers run uncaptured.
    """

    def __init__(self, stats):
        self._slots = {}
        self.stats = stats
        stats.update(graph_captures=0, graph_hits=0, graph_replays=0, graph_slots=0)

    def clear(self):
        self._slots.clear()
        self.stats["graph_slots"] = 0

    def run(self, torch, state, increment, count, observe, *, dt, motion=()):
        key = id(state[0])
        signature = (dt, tuple(map(id, state[:-1])), tuple(map(id, motion)))
        entry = self._slots.get(key)
        try:
            if entry is None or entry[0] != signature:
                if count <= 3:
                    return replay_window(torch, state, increment, count, observe)
                if len(self._slots) == 2 and entry is None:
                    self.clear()
                self._slots.pop(key, None)
                # Release an obsolete graph pool before allocating its replacement.
                del entry
                graph, result = _capture(torch, state, increment, count, observe)
                self._slots[key] = (signature, graph, result, state, motion)
                self.stats["graph_captures"] += 1
                self.stats["graph_slots"] = len(self._slots)
                self.stats["graph_replays"] += count - 3
                return result

            _, graph, result, bound, _ = entry
            # Only the batch flag is a new tensor. The staged motion and
            # cursor are already at the addresses held by the graph.
            bound[-1].copy_(state[-1])
            for i in range(count):
                graph.replay()
                observe(i, result)
            state[-1].copy_(bound[-1])
            self.stats["graph_hits"] += 1
            self.stats["graph_replays"] += count
            return result
        except BaseException:
            self.clear()
            raise


def replay_window(torch, state, increment, count, observe):
    """Advance private state once, without retaining the capture."""
    return _capture(torch, state, increment, count, observe)[1]


def _capture(torch, state, increment, count, observe):
    """All input fields are disjoint. Observers must copy retained data."""
    cuda = torch.cuda
    stream = cuda.Stream()
    stream.wait_stream(cuda.current_stream())
    graph = None
    try:
        with cuda.stream(stream):
            def update():
                updated, result = increment(state)
                for target, source in zip(state, updated, strict=True):
                    if target is not source:
                        target.copy_(source)
                return result

            # Warm up using the first real increments. Capture records work
            # without executing it. Only a replay advances the state.
            warm = min(count, 3)
            for i in range(warm):
                result = update()
                observe(i, result)
            if count > warm:
                graph = cuda.CUDAGraph()
                with cuda.graph(graph, stream=stream):
                    result = update()
                for i in range(warm, count):
                    graph.replay()
                    observe(i, result)
    finally:
        # No cross-stream allocations may be reclaimed before completion.
        stream.synchronize()
    return graph, result

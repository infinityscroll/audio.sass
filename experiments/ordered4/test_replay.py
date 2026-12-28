"""CPU checks of the replay gates; no model, CUDA, or private input."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch
from experiments.ordered4 import replay

VOICE = Path(__file__).resolve().parents[2] / "results/tile4/proof/voice"


def _sequence(doc, bad_field=None):
    """Tiny fixtures, real strict(). Exercise all calls, not encoder arithmetic."""
    zero = torch.zeros(1, dtype=torch.bfloat16)
    layers = [NS(keys=zero, values=zero) for _ in range(32)]
    padding = NS(layers={name: NS(cache=zero) for name in ("conv1", "conv2")})
    pos = torch.arange(4)[None]
    cache = NS(positions=pos, kv=zero.new_zeros(32), work=zero.clone())
    state = NS(
        cache=cache,
        padding=padding,
        kv=cache.kv,
        positions=pos,
        mutable_tensors=lambda: (cache.kv, cache.work, pos),
        ordered=lambda i: (zero, zero),
    )
    actual = NS(cache=state, last_hidden_state=zero.clone(), pooler_output=zero.clone())
    graph = Mock(
        _graph=NS(raw_cuda_graph_exec=lambda: 1),
        _host=zero,
        _state=state,
        _captured=actual,
        variant="v1",
    )

    def encoded(model, i, previous):
        return NS(
            cache=NS(get_seq_length=lambda: 156 + 4 * i, layers=layers),
            last_hidden_state=zero,
            pooler_output=zero,
            padding_cache=padding,
        )

    def submit(i, previous):
        state.seen = 156 + 4 * i
        torch.arange(state.seen, state.seen + 4, out=pos.view(-1))
        graph.stats.return_value = dict(
            backend="ordered4",
            variant="v1",
            kind="experimental:ordered4:v1",
            native={"flags": ["-I/private/build"], "selected": "v1"},
            failed=False,
            captures=1,
            setup_replays=1,
            setup_device_cursor_check=True,
            eager_prefills=1,
            prefix_positions=156,
            replays=i,
            staged_continuations=i,
            blocking_h2d_continuations=i,
            fill_replays=min(i, 149),
            eager_fill_ticks=0,
            cuda_cast_continuations=0,
            encoder_positions=state.seen,
        )
        if i == 1:
            if bad_field == "hidden":
                actual.last_hidden_state.neg_()  # signed zero: numerically equal, bits differ
            elif bad_field == "V31":
                layers[31].values = -zero
            elif bad_field == "work":
                cache.work = cache.work.clone()
            elif bad_field == "graph":
                graph._graph.raw_cuda_graph_exec = lambda: 2
            elif bad_field == "fill":
                graph.stats.return_value["fill_replays"] = 0
            elif bad_field == "program":
                graph.stats.return_value["native"]["selected"] = "v2"
        return actual

    graph.side_effect = submit
    fake = NS(encoded=encoded, chunk=lambda proc, source, index: index + 1)
    with patch.dict(sys.modules, {"vox.incremental": fake}):
        replay._sequence(NS(model=None, proc=None), graph, replay._binding(graph), None, 480, doc)
    return graph.call_count


class ReplayGates(unittest.TestCase):
    def test_prefix_and_480_continuations(self):
        doc = {}
        self.assertEqual(_sequence(doc), 481)
        self.assertEqual((doc["through_row"], doc["encoder"]["fill_replays"]), (2076, 149))

    def test_signed_zero_failure_saved_immediately_and_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence"
            argv = ["replay", "--build", tmp, "--out", str(path), "--variant", "v1"]
            with (
                patch.object(sys, "argv", argv),
                patch.object(replay, "run", lambda a, d: _sequence(d, "hidden")),
            ):
                with self.assertRaisesRegex(AssertionError, "strict BF16"):
                    replay.main()
                with self.assertRaises(FileExistsError):
                    replay.main()
            raw = (path / "proof.json").read_text()
            self.assertNotIn("/private/", raw)
            doc = json.loads(raw)
            self.assertEqual((doc["status"], doc["through_row"]), ("FAIL", 156))
            err = doc["first_mismatch"]
            self.assertEqual(
                (err["field"], err["decision"], err["bit_mismatches"]), ("hidden", 1, 1)
            )

    def test_negative_state_and_storage(self):
        for key, message in [
            ("V31", "V31"),
            ("work", "moved"),
            ("graph", "moved"),
            ("fill", "coverage"),
            ("program", "coverage"),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, message):
                _sequence({}, key)
        storage = torch.zeros(8)
        hidden = torch.empty_strided((1, 4, 1280), (5120, 1, 4), dtype=torch.bfloat16)
        replay._spans([storage[:4], storage[4:], hidden])
        with self.assertRaisesRegex(AssertionError, "non-dense"):
            replay._spans([storage[::2]])
        with self.assertRaisesRegex(AssertionError, "alias"):
            replay._spans([storage[:5], storage[4:]])

    def test_archived_application_and_negative_controls(self):
        paced = json.loads((VOICE / "tile4.json").read_text())
        eager = json.loads((VOICE / "eager.json").read_text())
        layout = NS(bounds=lambda i: (None, 9000 if not i else 10440 + 1280 * (i - 1)))
        replay._compare(eager, paced)
        receipt = replay._receipt(paced, layout)
        self.assertEqual(
            (receipt["decisions"], receipt["drain_decisions"], receipt["pre_eof_commits"]),
            (49, 17, 6),
        )
        self.assertNotIn(paced["final_text"], json.dumps(receipt))
        for key in ("ids", "stop_reason", "final_text"):
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                replay._compare(eager, dict(paced, **{key: paced[key][:-1]}))
        late = deepcopy(paced)
        for event in late["events"]:
            event["received_ns"] = late["final_ns"]
        with self.assertRaisesRegex(AssertionError, "pre-EOF"):
            replay._receipt(late, layout)
        paced["packets"][4]["due_ns"] -= 1
        with self.assertRaisesRegex(AssertionError, "packet clock"):
            replay._receipt(paced, layout)


if __name__ == "__main__":
    unittest.main()

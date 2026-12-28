"""Explicit v1 adapter for the pinned Voxtral source export. No automatic fallback."""

from pathlib import Path


class OrderedLive:
    """One retained graph, one stream and one active session, with the original text decoder."""

    audio = "experimental:ordered4:v1"
    mode = "full"

    def __init__(self, owner, graph):
        self._owner, self._graph = owner, graph
        self.layout, self.proc, self.frontend = owner.layout, owner.proc, owner.frontend

    def diagnostics(self):
        from copy import deepcopy

        return deepcopy(self._graph.stats())

    def create_streaming_session(
        self, language=None, use_prompt=False, *, on_text=None, on_tick=None, capacity=32000
    ):
        import torch

        if torch.cuda.current_stream() != self._graph._stream:
            raise RuntimeError("use the CUDA stream that owns this engine")
        session = self._owner.create_streaming_session(
            language, use_prompt, on_text=on_text, on_tick=on_tick, capacity=capacity
        )
        try:
            if session.backend.audio_graph is not None or session.backend.native is None:
                raise RuntimeError("unexpected original graph or missing decoder")
            self._graph.reset()
            session.backend.audio_graph = self._graph
            if session.backend.audio_stats()["kind"] != self.audio:
                raise RuntimeError("Ordered4 not installed")
            return session
        except BaseException:
            session.close()
            raise


def load(build, *, frontend="cached"):
    """Use a trusted local build with the measured SM120 code. Returns a resident engine."""
    import torch
    from audio_sass.evidence import pinned_vox, PRO, required
    from .driver import describe
    from .replay import ordered_graph

    if frontend not in ("processor", "cached"):
        raise ValueError("use the processor or cached CPU frontend")
    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() != PRO
    ):
        raise RuntimeError(
            "the v1 client is development-only: one RTX PRO 6000 Blackwell Server Edition"
        )
    if str(torch.__version__) != "2.15.0+cu132":
        raise RuntimeError("the experimental adapter requires torch 2.15.0+cu132")
    image = describe((Path(build) / "ordered.cubin").read_bytes())
    required(
        image["image_sha256"] == "cf0a33aabd8154d2d12e7c672cc33bb9da7089da840a9459d45991efa0a8d2a7",
        "not the measured v1 image; rebuild with the pinned compiler",
    )
    pinned_vox()
    from vox.online import LiveTranscriber
    from vox.doctor import check_settings, check_plan
    import os
    import _vox

    check_settings(os.environ, role="development")
    check_plan(_vox.Plan(3).info(), role="development")
    with torch.inference_mode():
        # Ask the base engine not to allocate a second audio graph. The only
        # public session constructor above installs our graph before any PCM.
        owner = LiveTranscriber(audio="eager", delay_ms=480, decoder="full", frontend=frontend)
        graph = ordered_graph(owner.model, Path(build), "v1")
        required(
            graph.stats()["native"]["image_sha256"] == image["image_sha256"], "loaded image differs"
        )
        return OrderedLive(owner, graph)

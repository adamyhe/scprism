"""Device capability checks and small shared tensor helpers.

Split out of ``torch_backend.py``. These are the leaves of the dependency graph
-- everything else in the Torch backends uses them and they use nothing local --
which is why they move first. ``torch_backend`` re-exports the names it had, so
import sites are unchanged.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from ._torch_optional import _TORCH_AVAILABLE, torch


def _cuda_arch_supported(major: int, minor: int) -> bool:
    """Best-effort check that this compute capability has compiled kernels.

    Returns True (assume compatible) whenever the architecture list can't be
    parsed as CUDA ``sm_XY`` strings — e.g. ROCm builds use a different
    naming scheme (``gfxNNN``) — since this exists to catch one specific,
    well-documented failure mode (older NVIDIA GPUs, such as Pascal-era
    cards, being dropped from newer PyTorch wheels entirely), not to serve
    as an exhaustive compatibility oracle.
    """
    try:
        arch_list = torch.cuda.get_arch_list()
    except Exception:
        return True
    compiled: list[tuple[int, int]] = []
    for arch in arch_list:
        if not arch.startswith("sm_"):
            continue
        digits = arch[3:]
        if len(digits) >= 2 and digits.isdigit():
            compiled.append((int(digits[:-1]), int(digits[-1])))
    if not compiled:
        return True
    return (major, minor) >= min(compiled)


def cuda_is_available() -> bool:
    """Return whether CUDA (including ROCm, which reuses the CUDA API) is
    available *and usable*.

    Beyond ``torch.cuda.is_available()``, also checks that the installed
    PyTorch build has compiled kernels for the detected GPU's compute
    capability. Older GPUs (e.g. Pascal-era cards such as the Tesla P100)
    are sometimes dropped from newer PyTorch wheels entirely, and
    ``torch.cuda.is_available()`` alone doesn't catch that — it returns
    True right up until the first tensor op crashes with "no kernel image
    is available for execution on the device". Suppresses PyTorch driver
    probe warnings.
    """
    if not _TORCH_AVAILABLE:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if not torch.cuda.is_available():
                return False
            major, minor = torch.cuda.get_device_capability()
            return _cuda_arch_supported(major, minor)
        except Exception:
            return False


def _validate_cuda_device(device: "torch.device") -> None:
    """Raise a clear error for an explicitly requested CUDA device whose
    compute capability isn't supported by the installed PyTorch build,
    instead of failing later, deep inside a tensor op, with a raw CUDA
    kernel error.
    """
    if device.type != "cuda":
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            index = device.index if device.index is not None else torch.cuda.current_device()
            major, minor = torch.cuda.get_device_capability(index)
            if _cuda_arch_supported(major, minor):
                return
            name = torch.cuda.get_device_name(index)
            arch_list = ", ".join(torch.cuda.get_arch_list())
        except Exception:
            return
    raise ValueError(
        f"device='cuda' was requested, but {name} (compute capability "
        f"sm_{major}{minor}) is not supported by the installed PyTorch "
        f"build, which only has kernels for: {arch_list}. Install a "
        "PyTorch build that supports this GPU — see README.md's \"Torch "
        'install issues" section for a Pascal-era example — or use a '
        "different device."
    )


def mps_is_available() -> bool:
    """Return whether an Apple GPU is available through the MPS backend."""
    if not _TORCH_AVAILABLE:
        return False
    try:
        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


def _default_check_every(device: "torch.device") -> int:
    """How often the deterministic fixed points read their convergence flag.

    Results do not depend on it (see ``_StopRule``): it only trades a
    device->host sync per iteration against up to ``n - 1`` discarded
    iterations of device work. CPU has no sync to avoid, so it checks every
    iteration; on a GPU the sync costs more than a discarded iteration.
    """
    return 1 if device.type == "cpu" else 10



if _TORCH_AVAILABLE:
    def _broadcast_phi_T(phi: "torch.Tensor") -> "torch.Tensor":
        """Transpose phi's last two dims for (N, G, K)-shaped broadcasting.

        ``phi`` is either a single reference shared by all samples, shape
        ``(K, G)``, or a per-sample reference, shape ``(N, K, G)`` — used by
        tumor-mode final inference, where each sample has its own malignant
        row stacked against the shared non-malignant rows. The (K, G) case
        gets a leading size-1 dim so it broadcasts the same way a per-sample
        (N, K, G) reference does.
        """
        phi_T = phi.transpose(-2, -1)
        return phi_T.unsqueeze(0) if phi_T.ndim == 2 else phi_T

    # A *fixed* working-set budget for one chunk, so the default chunk size is
    # deterministic. Two measured reasons, both on an RTX 3080:
    #
    # 1. **Small chunks are faster on real data, not slower.** ``_live_gene_index``
    #    is chunk-local, so a smaller chunk has more never-detected genes to drop
    #    and does strictly less work. On a real Visium HD slide the optimum is
    #    500-1,000 spots and filling VRAM is far worse: +52% at chunk=16,000 on
    #    8 um, +124% on 2 um. Sizing to *available* memory optimized the wrong
    #    thing. (On synthetic dense counts, where nothing is droppable, the curve
    #    is flat from 2,000 to 16,000 -- which is why an earlier sweep concluded
    #    chunking did not pay here.)
    # 2. **Free VRAM is not a property of the problem.** Deriving the chunk size
    #    from it made the result depend on whatever else was resident, so two
    #    runs of the same command could pick different chunks and differ at
    #    ~5e-7 (float32). That drift is scientifically irrelevant -- the argmax
    #    cell type never changed for any of 20,000 spots, and float32-vs-float64
    #    at a fixed chunk differs 2.3x more -- but it defeats bitwise-reproducible
    #    reruns, which regression tests want.
    #
    # 256 MiB lands at ~737 spots at the Visium HD reference shape (G=18,132,
    # K=73, float32; 364 KB/spot), inside the measured 500-1,000 optimum, and
    # fits on any CUDA device. The penalty curve is asymmetric -- too small costs
    # ~10-13%, too large 52-124% -- so erring small is the right default.
    def _denom_floor(dtype: "torch.dtype") -> float:
        """Smallest safe floor for a denominator that is about to be divided by.

        The historical floor here is 1e-40, which is *subnormal* in float32
        (whose smallest normal is 1.18e-38). MPS flushes subnormal operands in
        division, so on float32 there ``0.0 / clamp(0.0, min=1e-40)`` evaluates
        as ``0/0 = NaN`` rather than the 0 that CPU and CUDA give -- measured
        directly, and the reason the guard in ``_zero_mass_genes`` is not
        sufficient on its own. Clamping to the dtype's smallest normal instead
        keeps the zero case at 0 on every device, and leaves float64 (where
        1e-40 is an ordinary normal number) on exactly its previous behaviour.
        """
        return max(1e-40, torch.finfo(dtype).tiny)

    class _StopRule:
        """Stop a fixed point at the first iteration with ``max|dtheta| < tol``,
        reading that decision back to the host only every ``sync_every``
        iterations.

        Reading a GPU scalar into a Python ``if`` forces a device->host sync,
        and with it the CPU can no longer queue iterations ahead of the GPU. At
        the 169-sample GBM cell-state scale (G=16,145, K=73, float32, 150
        iterations) that measured 66.8 ms checking every iteration against
        40.6 ms with no check on an RTX 3080 -- the iteration is short enough
        that launch latency is exposed -- and 280-590 ms against 177 ms on MPS,
        where the sync itself is ~1.0 ms. (An earlier CUDA measurement,
        ``benchmarks/benchmark_deterministic_sync_overhead.py``, found it in
        the noise; that does not hold at this size.)

        Skipping checks used to mean overshooting the stopping iteration. This
        keeps the decision exact instead: the converged flag lives on the
        device, and once it is set every later iteration's update is discarded
        with ``torch.where``, so the state the loop ends with is the state at
        the first converging iteration -- bitwise the same as checking every
        iteration, for any ``sync_every``. The price is up to ``sync_every - 1``
        discarded iterations of GPU work plus a few (N, K) ops per iteration.

        ``tol <= 0`` never stops and never syncs. ``sync_every == 1`` is the
        plain every-iteration check, with no ``where``.

        Usage, once per iteration, after computing the update::

            state, done = stop(i, theta, theta_prev, (eta, theta), (eta_prev, theta_prev))
            eta, theta = state
            if done:
                break
        """

        def __init__(self, tol: float, sync_every: int) -> None:
            if sync_every < 1:
                raise ValueError("check_every must be >= 1")
            self.tol = float(tol)
            self.sync_every = int(sync_every)
            self._done: "torch.Tensor | None" = None

        def __call__(
            self,
            iteration: int,
            theta: "torch.Tensor",
            theta_prev: "torch.Tensor",
            new: "tuple[torch.Tensor, ...]",
            old: "tuple[torch.Tensor, ...]",
        ) -> "tuple[tuple[torch.Tensor, ...], bool]":
            if self.tol <= 0.0:
                return new, False
            converged = (theta - theta_prev).abs().max() < self.tol
            if self.sync_every == 1:
                return new, bool(converged)
            if self._done is None:
                self._done = converged
            else:
                new = tuple(torch.where(self._done, o, n) for n, o in zip(new, old))
                self._done = self._done | converged
            if (iteration + 1) % self.sync_every != 0:
                return new, False
            return new, bool(self._done)

    _GRAPH_WARMUP_STREAMS: "dict[int, torch.cuda.Stream]" = {}

    def _cuda_graphs_usable(t: "torch.Tensor") -> bool:
        """CUDA graphs are used on NVIDIA CUDA only: ROCm's hipGraph path is
        untested here, as with the Triton kernels. Never capture while Dynamo
        is tracing a ``torch.compile`` graph."""
        if not (t.is_cuda and torch.version.hip is None):
            return False
        compiler = getattr(torch, "compiler", None)
        if compiler is not None and hasattr(compiler, "is_compiling") and compiler.is_compiling():
            return False
        return True

    def _warmup_stream(device: "torch.device") -> "torch.cuda.Stream":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        stream = _GRAPH_WARMUP_STREAMS.get(idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            _GRAPH_WARMUP_STREAMS[idx] = stream
        return stream

    def _iterate_fixed_point(
        step: "Any",
        state: "tuple[torch.Tensor, ...]",
        max_iter: int,
        tol: float,
        check_every: int,
        graphable: bool = True,
    ) -> "tuple[torch.Tensor, ...]":
        """Iterate ``state = step(state)`` with ``_StopRule``'s exact stop.

        ``state[-1]`` is the iterate the convergence test compares (theta).
        ``step`` must not modify its input tensors in place.

        On NVIDIA CUDA, with ``check_every > 1`` and ``graphable`` (the caller
        says ``step`` is capture-safe: no host syncs, no compiled or Triton
        code), each block of ``check_every`` iterations -- step, convergence
        flag and freeze -- is captured once as a CUDA graph and replayed,
        reading the flag after each replay. The loop is launch-bound at bulk
        scale: at the 169-sample GBM cell-state shape (K=73, float32, 150
        iterations) it measured 73-85 ms eager and ~40 ms graphed on an
        RTX 3080, capture included. The replayed kernels are the eager ones, so
        the result is bitwise the same either way; this is a speed choice, not
        a numerical one. ``check_every=1`` always runs eagerly.
        """
        # Require at least two replays so capture + one warmup iteration can
        # amortize against eager execution.
        use_graph = graphable and check_every > 1 and max_iter >= 2 * check_every
        if not (use_graph and _cuda_graphs_usable(state[-1])):
            stop = _StopRule(tol, check_every)
            for i in range(max_iter):
                new = step(state)
                state, done = stop(i, new[-1], state[-1], new, state)
                if done:
                    break
            return state

        check = tol > 0.0

        def body(st, done):
            new = step(st)
            if not check:
                return new, done
            converged = (new[-1] - st[-1]).abs().amax() < tol
            new = tuple(torch.where(done, o, n) for n, o in zip(new, st))
            return new, done | converged

        static = tuple(t.clone() for t in state)
        done = torch.zeros((), dtype=torch.bool, device=state[-1].device)
        # Warm up on a cached side stream before capture, as torch.cuda.graph
        # requires (cuBLAS handles and workspaces are created lazily on first use).
        side = _warmup_stream(state[-1].device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            body(tuple(t.clone() for t in static), done.clone())
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            st, d = static, done
            for _ in range(check_every):
                st, d = body(st, d)
            for dst, src in zip(static, st):
                dst.copy_(src)
            if check:
                done.copy_(d)

        it = 0
        while it + check_every <= max_iter:
            graph.replay()
            it += check_every
            if check and bool(done):
                return static
        st, d = static, done
        for _ in range(max_iter - it):  # the tail that does not fill a block
            st, d = body(st, d)
        return st


    def _conditional_free_setup(
        X: "torch.Tensor",
        phi: "torch.Tensor",
        theta_fixed: "torch.Tensor",
        fixed_mask: "torch.Tensor",
    ) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor]":
        if phi.ndim != 2:
            raise ValueError("phi must be 2-D")
        K, G = phi.shape
        if X.ndim != 2 or X.shape[1] != G:
            raise ValueError("X must have shape (N, G) matching phi columns")
        if theta_fixed.shape != (X.shape[0], K):
            raise ValueError("theta_fixed must have shape (N, K)")
        if fixed_mask.shape != (K,):
            raise ValueError("fixed_mask length must match phi rows")
        if not bool((~fixed_mask).any().item()):
            raise ValueError("at least one free theta entry is required")
        if bool((theta_fixed[:, fixed_mask] < 0).any().item()):
            raise ValueError("fixed theta entries must be non-negative")
        tau = 1.0 - theta_fixed[:, fixed_mask].sum(dim=1)
        if bool((tau < -1e-8).any().item()):
            raise ValueError("fixed theta entries sum to more than one")
        tau = tau.clamp(min=0.0)
        free_idx = torch.nonzero(~fixed_mask, as_tuple=False).flatten()
        return fixed_mask, free_idx, tau

    def _numpy_dtype(dtype: "torch.dtype") -> "np.dtype":
        """The numpy dtype matching a torch compute dtype.

        Used so a theta-only pass returns what it actually computed. On CUDA and
        MPS the fixed point runs in float32, and casting the result up to
        float64 on the way out **adds no information** -- it doubles the array
        for padding. At the Visium HD 2 um shape ``theta``+``theta_cv`` are
        12.4 GB as float64 against 6.2 GB at the compute dtype, and the copy
        itself measured 5.7 s of a 24.2 s call.
        """
        return np.dtype(torch.empty(0, dtype=dtype).numpy().dtype)

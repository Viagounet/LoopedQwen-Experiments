"""Loop configuration for a looped (recurrent-depth) Qwen3.5 text model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Union

AlphaSpec = Union[float, Sequence[float]]

#: Qwen3.5 text stack = 6 x (3 x Gated DeltaNet + 1 x Gated Attention).
QWEN35_PATTERN_PERIOD = 4


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class LoopConfig:
    """Which contiguous window of decoder layers to loop, how often, and how damped.

    The window ``[start_layer, start_layer + num_layers)`` is applied ``iterations``
    times. Iteration ``k`` (1-based) uses the damped update
    ``h <- h + alphas[k-1] * (F(h) - h)``, where ``F`` is one sequential pass through
    the window. ``alpha`` may be a scalar (same value for every iteration, including
    the first) or one value per iteration, e.g. ``(1.0, 0.5, 0.5)`` to keep the first
    pass identical to the original model.

    ``pattern_period`` enforces alignment on the hybrid layer motif (4 for Qwen3.5);
    set it to ``None`` to disable the check.
    """

    start_layer: int
    num_layers: int = QWEN35_PATTERN_PERIOD
    iterations: int = 2
    alpha: AlphaSpec = 0.5
    pattern_period: int | None = QWEN35_PATTERN_PERIOD

    def __post_init__(self) -> None:
        if not _is_int(self.start_layer) or self.start_layer < 0:
            raise ValueError(f"start_layer must be an int >= 0, got {self.start_layer!r}")
        if not _is_int(self.num_layers) or self.num_layers < 1:
            raise ValueError(f"num_layers must be an int >= 1, got {self.num_layers!r}")
        if not _is_int(self.iterations) or self.iterations < 1:
            raise ValueError(f"iterations must be an int >= 1, got {self.iterations!r}")

        if _is_number(self.alpha):
            alphas: tuple[float, ...] = (float(self.alpha),) * self.iterations
            object.__setattr__(self, "alpha", float(self.alpha))
        elif isinstance(self.alpha, (str, bytes)) or not isinstance(self.alpha, Sequence):
            raise TypeError(f"alpha must be a float or a sequence of floats, got {self.alpha!r}")
        else:
            if not all(_is_number(a) for a in self.alpha):
                raise TypeError(f"alpha entries must be numbers, got {self.alpha!r}")
            alphas = tuple(float(a) for a in self.alpha)
            if len(alphas) != self.iterations:
                raise ValueError(
                    f"per-iteration alpha has {len(alphas)} entries but iterations={self.iterations}"
                )
            object.__setattr__(self, "alpha", alphas)
        for a in alphas:
            if not 0.0 < a <= 1.0:
                raise ValueError(f"each alpha must be in (0, 1], got {a}")

        if self.pattern_period is not None:
            p = self.pattern_period
            if not _is_int(p) or p < 1:
                raise ValueError(f"pattern_period must be an int >= 1 or None, got {p!r}")
            if self.start_layer % p != 0:
                raise ValueError(
                    f"start_layer={self.start_layer} is not aligned on the {p}-layer motif "
                    f"(use a multiple of {p}, or pattern_period=None to disable the check)"
                )
            if self.num_layers % p != 0:
                raise ValueError(
                    f"num_layers={self.num_layers} must be a multiple of the {p}-layer motif"
                )

    @property
    def end_layer(self) -> int:
        """Exclusive end index of the looped window."""
        return self.start_layer + self.num_layers

    @property
    def window(self) -> range:
        """Indices of the looped layers."""
        return range(self.start_layer, self.end_layer)

    @property
    def alphas(self) -> tuple[float, ...]:
        """One damping coefficient per iteration."""
        if isinstance(self.alpha, tuple):
            return self.alpha
        return (float(self.alpha),) * self.iterations

    @property
    def is_identity(self) -> bool:
        """True when the config reproduces the original forward exactly (K=1, alpha=1)."""
        return self.iterations == 1 and self.alphas == (1.0,)

    def label(self) -> str:
        """Short human-readable identifier, e.g. ``L12-15_K2_a0.5``."""
        a = self.alpha if isinstance(self.alpha, float) else "/".join(f"{x:g}" for x in self.alpha)
        return f"L{self.start_layer}-{self.end_layer - 1}_K{self.iterations}_a{a}"

    @classmethod
    def from_window(cls, window: str, iterations: int, alpha: AlphaSpec, **kwargs: object) -> "LoopConfig":
        """Build from an inclusive window string such as ``"12-15"``."""
        try:
            first, last = (int(x) for x in window.split("-"))
        except ValueError as exc:
            raise ValueError(f"window must look like 'START-END' (inclusive), got {window!r}") from exc
        if last < first:
            raise ValueError(f"window end < start in {window!r}")
        return cls(start_layer=first, num_layers=last - first + 1, iterations=iterations, alpha=alpha, **kwargs)  # type: ignore[arg-type]

"""R's random draws, for the places where Seurat's answer depends on which ones it got.

SCTransform estimates its model on a random sample of cells and genes, module scores
have random control genes, JackStraw permutes and a sketch is a draw of cells, so
matching Seurat means drawing the same ones. :class:`RRandom` is R's default generator and its
``sample()``; :func:`density_at` is the kernel density that weights the genes.

Sources: Matsumoto & Nishimura (1998), *ACM TOMACS* 8:3-30, for the Mersenne Twister;
R's help pages ``?RNG`` and ``?sample`` for the seeding and for sampling by rejection;
Knuth, *The Art of Computer Programming*, vol. 3, section 5.2.3, for heapsort; Silverman
(1982), *Applied Statistics* 31:93-99 (AS 176), and Wand & Jones (1995), *Kernel
Smoothing*, appendix D, for the binned density; and R's output for the rest.
"""
from __future__ import annotations

import numpy as np

_WORD = 2 ** 32


class RRandom:
    """The stream R gives after ``set.seed(seed)``, or with ``None`` another each time."""

    def __init__(self, seed: int | None) -> None:
        if seed is None:
            seed = int(np.random.default_rng().integers(_WORD))
        # A linear congruential generator fills the Mersenne Twister's 624 words, after
        # 50 warm-up steps and one word that stands for the position in the block.
        word = int(seed) % _WORD
        words = []
        for _ in range(50 + 1 + 624):
            word = (69069 * word + 1) % _WORD
            words.append(word)
        self._twister = np.random.MT19937()
        self._twister.state = {
            "bit_generator": "MT19937",
            "state": {"key": np.array(words[51:], dtype=np.uint32), "pos": 624},
        }

    def uniform(self) -> float:
        """One draw of ``runif(1)``."""
        word = int(self._twister.random_raw())
        return word / _WORD if word else 0.5 / (_WORD - 1)

    def uniforms(self, size: int) -> np.ndarray:
        """``runif(size)``."""
        words = self._twister.random_raw(size).astype(float)
        return np.where(words > 0, words / _WORD, 0.5 / (_WORD - 1))

    def normals(self, size: int) -> np.ndarray:
        """``rnorm(size)``: the normal quantile of a uniform of 27 + 32 bits, two draws."""
        from scipy.special import ndtri

        draws = self.uniforms(2 * size).reshape(size, 2)
        return ndtri((np.floor(draws[:, 0] * 2 ** 27) + draws[:, 1]) / 2 ** 27)

    def index(self, n: int) -> int:
        """An integer in ``[0, n)``, all equally likely: random bits, redrawn when too large."""
        bits = (n - 1).bit_length()
        while True:
            value = 0
            for _ in range(bits // 16 + 1):
                value = (value << 16) + int(self.uniform() * 65536)
            value &= (1 << bits) - 1
            if value < n:
                return value

    def indices(self, n: int, size: int) -> np.ndarray:
        """``sample(n, size, replace = TRUE) - 1``: :meth:`index`, ``size`` times."""
        bits = (n - 1).bit_length()
        pieces = bits // 16 + 1
        out = np.empty(0, dtype=np.int64)
        while len(out) < size:
            wanted = size - len(out)     # never more accepted than wanted: no draw is wasted
            draws = np.floor(self.uniforms(wanted * pieces) * 65536).astype(np.int64)
            value = np.zeros(wanted, dtype=np.int64)
            for piece in draws.reshape(wanted, pieces).T:
                value = (value << 16) + piece
            value &= (1 << bits) - 1
            out = np.concatenate([out, value[value < n]])
        return out

    def choices(self, prob, size: int) -> np.ndarray:
        """``sample(length(prob), size, replace = TRUE, prob = prob) - 1``, for a short
        ``prob``: R takes another way with more than 200."""
        p = np.asarray(prob, dtype=float)
        p = p / p.sum()
        order = _decreasing_order(p)
        edges = np.add.accumulate(p[order])[:-1]
        return order[np.searchsorted(edges, self.uniforms(size), side="left")]

    def sample(self, n: int, size: int) -> np.ndarray:
        """``sample(n, size) - 1``: ``size`` of ``0..n-1`` without replacement."""
        pool = list(range(n))
        picked = np.empty(size, dtype=np.intp)
        for i in range(size):
            j = self.index(len(pool))
            picked[i] = pool[j]
            pool[j] = pool[-1]
            pool.pop()
        return picked

    def sample_prob(self, prob, size: int) -> np.ndarray:
        """``sample(length(prob), size, prob = prob) - 1``, without replacement."""
        p = np.asarray(prob, dtype=float)
        if np.count_nonzero(p > 0) < size:
            raise ValueError(f"too few positive probabilities: {np.count_nonzero(p > 0)} "
                             f"for a sample of {size}")
        p = p / np.add.accumulate(p[p > 0])[-1]
        order = _decreasing_order(p)
        p = p[order]
        left, total = p.size, 1.0
        picked = np.empty(size, dtype=np.intp)
        block = 4096
        for i, u in enumerate(self.uniforms(size).tolist()):
            target, mass, j = total * u, 0.0, left - 1
            for start in range(0, left, block):      # the likely ones come first
                part = p[start:min(start + block, left)].copy()
                part[0] += mass
                sums = np.add.accumulate(part)
                if sums[-1] >= target:
                    j = start + int(np.searchsorted(sums, target))
                    break
                mass = sums[-1]
            picked[i] = order[j]
            total -= p[j]
            p[j:left - 1] = p[j + 1:left].copy()
            order[j:left - 1] = order[j + 1:left].copy()
            left -= 1
        return picked


def _decreasing_order(values: np.ndarray) -> np.ndarray:
    """Indices that put ``values`` in decreasing order, by heapsort.

    Heapsort is not stable, and the order it leaves equal values in decides which of
    them a draw picks, so ``np.argsort`` would not do.
    """
    heap = [(v, i) for i, v in enumerate(values.tolist())]   # smallest value at the root

    def place(item, hole: int, size: int) -> None:
        """Sift ``item`` down from ``hole`` in the first ``size`` places."""
        while (child := 2 * hole + 1) < size:
            if child + 1 < size and heap[child + 1][0] < heap[child][0]:
                child += 1
            if item[0] <= heap[child][0]:
                break
            heap[hole] = heap[child]
            hole = child
        heap[hole] = item

    for start in range(len(heap) // 2 - 1, -1, -1):
        place(heap[start], start, len(heap))
    for last in range(len(heap) - 1, 0, -1):
        item, heap[last] = heap[last], heap[0]
        place(item, 0, last)
    return np.array([i for _, i in heap], dtype=np.intp)


def density_curve(x, bandwidth: float, start: float, stop: float,
                  points: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """``(places, density)`` of ``x`` at ``points`` places from ``start`` to ``stop``, which
    lie outside the values: a Gaussian kernel density through a grid, as R's ``density``.

    Each observation is shared between its two neighbouring grid points in proportion to
    its distance from them, the grid is convolved with the kernel by FFT, padded to twice
    its length so that nothing wraps round, and the result is interpolated onto the
    ``points`` values R returns. The answer agrees with R's to about 1e-13 relative, the
    rounding of two different FFTs.
    """
    x = np.asarray(x, dtype=float)
    low, high = start - 4 * bandwidth, stop + 4 * bandwidth
    spacing = (high - low) / (points - 1)

    place = (x - low) / spacing
    cell = np.floor(place).astype(np.intp)
    share = place - cell
    mass = (np.bincount(cell, 1 - share, 2 * points)
            + np.bincount(cell + 1, share, 2 * points)) / x.size

    steps = np.arange(2 * points)
    distance = spacing * np.minimum(steps, 2 * points - steps)
    kernel = np.exp(-0.5 * (distance / bandwidth) ** 2) / (bandwidth * np.sqrt(2 * np.pi))
    smooth = np.fft.irfft(np.fft.rfft(mass) * np.fft.rfft(kernel), 2 * points)[:points]

    returned = np.linspace(start, stop, points)
    return returned, np.interp(returned, np.linspace(low, high, points), np.maximum(smooth, 0))


def density_at(x, bandwidth: float, points: int = 512) -> np.ndarray:
    """The density of ``x`` at each ``x``, as R's ``approx`` reads it off ``density``."""
    x = np.asarray(x, dtype=float)
    returned, curve = density_curve(x, bandwidth, x.min() - 3 * bandwidth,
                                    x.max() + 3 * bandwidth, points)
    return np.interp(x, returned, curve)

"""R's random draws, for the places where Seurat's answer depends on which ones it got.

SCTransform estimates its model on a random sample of cells and genes, so matching
Seurat means drawing the same ones. :class:`RRandom` is R's default generator and its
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
    """The stream R gives after ``set.seed(seed)``."""

    def __init__(self, seed: int) -> None:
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
        p = p / np.add.accumulate(p[p > 0])[-1]
        order = _decreasing_order(p)
        p = p[order]
        left, total = p.size, 1.0
        picked = np.empty(size, dtype=np.intp)
        for i in range(size):
            target = total * self.uniform()
            j = min(int(np.searchsorted(np.add.accumulate(p[:left]), target)), left - 1)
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


def density_at(x, bandwidth: float, points: int = 512) -> np.ndarray:
    """Gaussian kernel density of ``x`` at each ``x``, through a grid as R's ``density``.

    Each observation is shared between its two neighbouring grid points in proportion to
    its distance from them, the grid is convolved with the kernel by FFT, padded to twice
    its length so that nothing wraps round, and the result is interpolated twice: onto
    the ``points`` values R returns, and from those onto ``x``. The answer agrees with
    R's to about 1e-13 relative, the rounding of two different FFTs.
    """
    x = np.asarray(x, dtype=float)
    low, high = x.min() - 7 * bandwidth, x.max() + 7 * bandwidth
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

    returned = np.linspace(x.min() - 3 * bandwidth, x.max() + 3 * bandwidth, points)
    curve = np.interp(returned, np.linspace(low, high, points), np.maximum(smooth, 0))
    return np.interp(x, returned, curve)

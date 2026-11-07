"""EOT target: deterministic per clip (claimed evasions re-verify), counts K queries per score."""
from __future__ import annotations

import numpy as np

from phantom import clips, transforms
from phantom.attacks import Target
from phantom.readout import Readout
from phantom.tests import toys


def test_eot_target_is_deterministic_per_clip_and_counts_queries():
    pipe = toys.LinearToy(shape=(11, 3, 512, 512), seed=0)      # transforms return 512^2 clips
    x0_u8 = toys.mid_gray_clip(shape=(11, 3, 512, 512), seed=0)
    t = Target(pipe, Readout.identity(), 0.0, x0_u8)
    eot = transforms.EotTarget(t, "canon", k=2, seed=0)
    x = t.x0
    a, b = eot.score(x), eot.score(x)
    assert a == b and eot.queries == 4
    assert eot.verify(x)[0] == a and eot.queries == 4
    assert 0.0 <= eot.evasion_rate(x, n=3) <= 1.0

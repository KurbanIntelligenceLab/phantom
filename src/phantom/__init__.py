"""phantom: the evaluation harness of the paper "Phantom Robustness".

Modules (data flow top to bottom; contracts in each module docstring):
    config        every protocol constant (paper/PLAN.md section 4.1)
    clips         canonical clip I/O: probe, 8 fps resampling to a [T,H,W,3] uint8 tensor
    codec         the canonical H.264 stage S (VidAudit recipe): encode, motion field, round trip
    temporalspec  the 13 TemporalSpec statistics: official extractor + exact torch port
    pipelines     the official detectors as pipelines f = h . phi . S . Q (realized + differentiable)
    readout       the official readout as an affine map, thresholds at a fixed FPR
    attacks/      attack families and the cost-to-evade sweep
    tests/        plain-assert tests: python -m phantom.tests.run_tests

Detectors, the canonical H.264 recipe and the readout are the official VidAudit implementation
(third_party/vidaudit, github.com/KurbanIntelligenceLab/vidaudit), called rather than re-implemented;
phantom adds the realized/differentiable split, the protocol and the attacks.
"""

__version__ = "0.1.0"

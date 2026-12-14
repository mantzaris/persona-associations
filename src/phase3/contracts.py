"""Exercise fitting, inference and forecast contracts on acquired development data only."""

from .common import *
from .inference import block, model_fits
from . import analyze, geometry, memory, theory, secondary, state_space


def run(opts, device):
    m = "qwen"
    dev = block(m, range(6))
    val = block(m, range(6, 8))
    w, info = model_fits(dev, val, m)
    w.update(geometry.fit(dev))
    out, rows = analyze.statistics(m, val, w, info)
    s = analyze.structure(val, w)
    g, gr = geometry.evaluate(val, w)
    f = analyze.norms(val, m)
    assert len(rows) == 6 and len(gr) == 8 and len(s["cue_sensitivity"]) == 18
    for kind in ("ordinary", "perspective"):
        fits = memory.fit(m, kind, [0])
        time, checks, _ = memory.evaluate(m, kind, [0], fits)
        assert len(checks) == 1
        state = state_space.fit(m, kind)
        error, traces = state_space.evaluate(m, kind, [1], state)
        assert len(traces) > 0 and error["rollout_transition"]["mean"] >= 0
    theory.synthetic()
    fixture = tensor([[0.12, 0.13, 0.2], [0.08, 0.2, 0.2], [0.33, 0.15, 0.27]])
    graph = secondary.graphmetrics(fixture)
    assert graph["rank"].shape == (3,) and theory.explain(fixture, fixture)["tv_lower_mean"] == 0
    put(
        CACHE / "development_contracts.json",
        dict(
            ok=True,
            development=list(range(8)),
            demos=list(out),
            finite_graph=bool(graph["rank"].isfinite().all()),
        ),
    )
    print("Development data contracts passed", flush=True)

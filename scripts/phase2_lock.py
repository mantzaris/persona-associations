"""Append measured development decisions before committing the prospective protocol."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/"results/ada_associations_v2"
f=json.loads((out/"freeze.json").read_text())
p=root/"plan/Phase_2_Protocol.md"
marker="## Frozen development decisions"
if marker in p.read_text():raise SystemExit("Development decisions already recorded")
if any((out/"observations/qwen").glob("E*.json")):raise SystemExit("Evaluation has already begun")
lines=["",marker,"","The selected anchors are 3 (triangle sides, answer 3) and 5 (the meaning of a pair, answer 2). The exact prompts are in the source registry. The calibration rate is the fraction of development families that matched across all six histories.","","| Subject | Eligible development families | Expected 95% half-width | Detectable D at 80% power | Open contrast reliability | Closed contrast reliability | Open / closed gate |","|---|---:|---:|---:|---:|---:|---|"]
assert f["anchors"]==[3,5],f["anchors"]
for name,model in f["models"].items():
    b=model["budget"];q=model["quality"]
    rho=lambda k:"undefined" if q[k] is None else f"{q[k]:.3f}"
    lines.append(f"| {name} | {model['eligible_development']} | {b['expected_95_halfwidth']:.5f} | {b['approximate_80pct_detectable']:.5f} | {rho('open_rho')} | {rho('closed_rho')} | {q['open_passes']} / {q['closed_passes']} |")
lines+=["","Both anchors matched 48/48 development histories in each subject. Calibration diagnostics include 23 attempted questions. Supplied corrective anchors that repeated the answer remain identifiable. We retain all 32 evaluation families regardless of whether the expected confidence width meets the practical threshold.",""]
for name,model in f["models"].items():
    q=model["quality"];base=model["best_baseline"]
    lines.append(f"- {name} had {100*q['order_flip']:.1f}% generated closed-choice order flips, {100*q['free_agree']:.1f}% unrestricted rewrite agreement and {100*q['open_mass']:.2f}% captured open target mass. The strongest grouped-development baselines were {base[0]} for open and {base[1]} for closed.")
lines+=["","The complete signed and unconstrained coefficients, chosen penalties, endpoint calibration, individual temporal model parameters, resource pilot observations and registry hashes are machine-readable in \`results/ada_associations_v2/freeze.json\`. This protocol is fixed at the main-branch commit that first introduced it. Later observations belong in the research log.",""]
with p.open("a") as stream:stream.write("\n".join(lines).replace("\\\x60","\x60"))

"""Reproduce the numerical results with python -m research.run."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from . import heat, pendulum, reference, selection, trajectories, well
from .laws.data import LAWS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def write_json(name, data):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
                           + "\n", encoding="utf-8")


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def catalogue(records):
    """Keep the original equation IDs, assumptions and permanent source URLs."""
    table = []
    for key, law in LAWS.items():
        stats = selection.aggregate([r for r in records if r["family"] == key])
        row = dict(project=law.topic, author=law.author, id=key, model=law.title,
                   equation=law.formula, assumptions=law.notes, features=" | ".join(law.terms),
                   columns=len(law.terms), full_rank=stats["full_rank"],
                   max_clean_error=stats["clean_max"], active_cuts=stats["active_cuts"],
                   distinct_active_cuts=stats["covered"], active_terms=stats["active_terms"])
        for method in selection.METHODS:
            for arm in selection.ARMS:
                row[f"{method}_{arm}"] = stats["methods"][method][arm]["exact"]
        row["source"] = law.source
        table.append(row)
    write_csv("catalog.csv", table)
    lines = ["# Equations from eleven course projects", "",
             "Each row summarizes ten test trials. Entries count exact support recoveries "
             "under repetition → deletion at the same states. Coverage counts the distinct "
             "active terms disabled at least once, divided by the number of active terms. "
             "Each model links to the source used to construct the local experiment.",
             "", "[Full equations, assumptions, features and URLs](catalog.csv)"]
    topic = None
    for row in table:
        if row["project"] != topic:
            topic = row["project"]
            lines += ["", f"## {topic}. {row['author']}", "",
                      "| Source | Equation | Coverage | Ridge | Lasso | STLSQ |",
                      "|:--|:--|--:|--:|--:|--:|"]
        formula = row["equation"].replace("|", "&#124;")
        lines.append(f"| [{row['model']}]({row['source']}) | {formula} | "
                     f"{row['distinct_active_cuts']}/{row['active_terms']} | "
                     f"{row['ridge_repeat']} → {row['ridge_cut']} | "
                     f"{row['lasso_repeat']} → {row['lasso_cut']} | "
                     f"{row['stlsq_repeat']} → {row['stlsq_cut']} |")
    (OUT / "catalog.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def synthetic():
    thresholds, counts = selection.calibrate()
    records = selection.evaluate(thresholds)
    report = selection.aggregate(records)
    report.update(thresholds=thresholds, grids={k: v.tolist() for k, v in selection.GRIDS.items()},
                  validation=counts)
    report["without_elasticity"] = selection.aggregate(
        [r for r in records if LAWS[r["family"]].topic != 7])
    report["well"] = well.compare(thresholds)[0]
    report["pendulum"] = pendulum.compare(records)[2]
    write_json("selection.json", report)
    catalogue(records)
    with (OUT / "trials.jsonl").open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    return report


def offset_curve(cutoff):
    """Reuse the test trajectories at a range of calibration error levels."""
    levels = (0., .005, .01, .02, .03, .04, .05, .06, .08, .10)
    data = trajectories.evaluate(cutoff, settings=levels, methods=("weak", "wsindy", "time", "both"))
    rows = [dict(seed=r["seed"], offset=r["condition"], method=r["method"],
                 exact=r["exact"], forecast_error=r["forecast_error"]) for r in data]
    write_csv("offsets.csv", rows)


def fields():
    cutoff, validation = trajectories.calibrate()
    records = trajectories.evaluate(cutoff)
    write_csv("fields.csv", records)
    # This extension followed the failure of the constant correction under drift.
    # Hold the "time" cutoff fixed and use an independent seed block.
    extended = {**cutoff, "affine": cutoff["time"]}
    drift = trajectories.evaluate(extended, split="drift_check", methods=("wsindy", "time", "affine"),
                                  settings=("one", "shift", "drift"))
    write_csv("drift.csv", drift)
    # Apply the uncentered method's threshold unchanged. These controls do
    # not participate in threshold selection or the main paired comparison.
    fixed = {name: cutoff[base] for name, base in trajectories.CENTERED.items()}
    centered = trajectories.evaluate(fixed, methods=tuple(fixed), settings=("one", "shift"))
    write_csv("centered.csv", centered)
    energy = trajectories.offset_diagnostics()
    write_csv("energy.csv", energy)
    mesh = trajectories.mesh_comparison(cutoff["wsindy"])
    write_csv("mesh.csv", mesh)
    comparisons = {}
    for condition in trajectories.CONDITIONS:
        comparisons[condition] = {
            m: trajectories.paired_contrast(records, condition, m)
            for m in trajectories.ADJUSTMENTS
        }
    report = dict(thresholds=cutoff, validation=validation, grid=selection.GRID.tolist(),
                  scores=trajectories.aggregate(records), drift_check=trajectories.aggregate(drift),
                  centered=trajectories.aggregate(centered),
                  mesh=trajectories.mesh_scores(mesh),
                  offset_energy={m: float(np.median([row[m] for row in energy]))
                                 for m in ("fd", "weak", "wsindy", "space")},
                  drift_contrast=trajectories.paired_contrast(drift, "drift", "affine", "time"),
                  contrasts_against_wsindy=comparisons,
                  sensitivity=trajectories.sensitivity(cutoff))
    write_json("fields.json", report)
    offset_curve(cutoff)
    return report


def heat_study():
    scores = {}
    for pair in heat.PAIRS:
        _, curves, result = heat.study(pair)
        result["gradients"] = heat.gradient_coverage(pair)
        scores[pair.material] = result
        # The notebook can inspect every solution without rerunning the optimizer.
        np.savez_compressed(OUT / f"{pair.material.lower()}.npz", **curves)
        print(pair.material, result["linear_both"]["rmse_C"], result["network_both"]["rmse_C"],
              flush=True)
    write_json("heat.json", scores)
    return scores


def hashes():
    """Fingerprint code, input records and output tables. Do not rely on mtimes."""
    files = sorted((ROOT / "research").rglob("*.py")) + sorted((ROOT / "data").glob("*"))
    files += sorted(p for p in OUT.iterdir() if p.name != "manifest.json" and not p.name.startswith("."))
    return {f.relative_to(ROOT).as_posix(): sha256(f.read_bytes()).hexdigest()
            for f in files if f.is_file()}


def verify():
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    actual = hashes()
    expected = manifest["sha256"]
    return sorted(p for p in set(actual) | set(expected) if actual.get(p) != expected.get(p))


def main():
    print("Paired pointwise measurements", flush=True)
    print(synthetic()["thresholds"], flush=True)
    print("Weak SINDy reference equations", flush=True)
    write_json("reference.json", dict(rk45=reference.check(),
                                      dop853=reference.check(("DOP853", 1e-12, 1e-14))))
    print("Four heat equations on a sensor grid", flush=True)
    print(fields()["thresholds"], flush=True)
    print("Measured rods. Interior RMSE in degrees Celsius (linear, network)", flush=True)
    heat_study()
    write_json("manifest.json", dict(python=platform.python_version(), numpy=np.__version__,
                                     scipy=scipy.__version__, sha256=hashes()))


if __name__ == "__main__":
    main()

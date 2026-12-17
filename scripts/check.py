"""Check the released tables, solver outputs, notebook and relative links offline."""
import ast
import csv
import json
import re
import shutil
import subprocess
from urllib.parse import unquote, urlsplit

import nbformat
import numpy as np
from numpy.testing import assert_allclose

from research import heat, selection, trajectories
from research.run import ROOT, verify
from .tables import RESULTS, read


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(name):
    with (RESULTS / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_trials():
    records = [json.loads(row) for row in (RESULTS / "trials.jsonl").read_text().splitlines()]
    summary = selection.aggregate(records)
    expected = read("selection.json")
    require(all(value == expected[k] for k, value in summary.items()), "Inconsistent local scores")
    catalog = csv_rows("catalog.csv")
    require(len(records) == 440 and len(catalog) == 44, "Incomplete catalogue")
    report = read("fields.json")
    for filename, tag in (("fields.csv", "scores"), ("drift.csv", "drift_check"),
                          ("centered.csv", "centered")):
        rows = csv_rows(filename)
        seen = set()
        for row in rows:
            key = row["condition"], row["method"], row["seed"]
            require(key not in seen, f"Duplicate trial in {filename}: {key}")
            seen.add(key)
            row["exact"] = int(row["exact"])
            for k in ("alpha_error", "forecast_error", "a_hat"):
                row[k] = float(row[k])
            truth = [float(row[k]) != 0. for k in ("alpha", "kappa", "eta")] + [False]
            found = [float(row[k]) != 0. for k in ("a_hat", "k_hat", "eta_hat", "c_hat")]
            require(row["exact"] == (truth == found), f"Inconsistent support for {key}")
        require(trajectories.aggregate(rows) == report[tag], f"Inconsistent summary for {filename}")
        require(len(seen) == 256 * sum(map(len, report[tag].values())), f"Missing cases in {filename}")
    # Reuse of the same white noise makes the projection test a paired identity.
    by_seed = {}
    sweep = csv_rows("offsets.csv")
    require(len(sweep) == 10240, "Incomplete offset sweep")
    for r in sweep:
        if r["method"] in ("time", "both"):
            by_seed.setdefault((r["seed"], r["method"]), []).append(
                [float(r["exact"]), float(r["forecast_error"])])
    require(len(by_seed) == 512, "Incomplete projected trajectories")
    for series in by_seed.values():
        require(len(series) == 10, "Incomplete offset sequence")
        assert_allclose(np.ptp(series, axis=0), 0, atol=1e-10)
    energy = csv_rows("energy.csv")
    for key, value in report["offset_energy"].items():
        assert_allclose(np.median([float(x[key]) for x in energy]), value)
    mesh = csv_rows("mesh.csv")
    for row in mesh:
        row["nodes"], row["exact"] = int(row["nodes"]), int(row["exact"])
        for k in ("true_beta_error", "fitted_beta_error", "solver_gap", "alpha_error"):
            row[k] = float(row[k])
    require(len(mesh) == 768 and trajectories.mesh_scores(mesh) == report["mesh"],
            "Inconsistent solver comparison")
    assert_allclose(report["mesh"]["8"]["fitted_beta_error"],
                    report["scores"]["clean"]["wsindy"]["forecast_median"])
    return [row["source"] for row in catalog]


def check_rods():
    scores = read("heat.json")
    for pair in heat.PAIRS:
        record = heat.load(pair.test)[1]
        with np.load(RESULTS / (pair.material.lower() + ".npz"), allow_pickle=False) as archive:
            for name in archive.files:
                estimates = archive[name]
                expected = scores[pair.material][name]
                require(estimates.shape == record.shape, f"Shape mismatch for {name}")
                assert_allclose(estimates[:, [0, -1]], record[:, [0, -1]], atol=1e-12)
                if name != "chord":
                    assert_allclose(estimates[0], record[0], atol=1e-12)
                for key, value in heat.score(estimates, record).items():
                    assert_allclose(value, expected[key], rtol=1e-12)


def check_offset_example():
    """Compare the two offline profiles with CH3–CH5 in the calibration file."""
    source = (ROOT / "docs" / "sensor-offset.html").read_text(encoding="utf-8")
    match = re.search(r'<script id="measurements" type="application/json">(.*?)</script>',
                      source, flags=re.S)
    require(match is not None, "Missing offset example measurements")
    sample = json.loads(match.group(1))
    pair = heat.PAIRS[0]
    time, temperatures = heat.load(pair.train)
    require(sample["h"] == pair.h, "Unexpected sensor spacing")
    require(sample["time"] == [560, 570], "Unexpected times in the offset example")
    selected = np.isin(time, sample["time"])
    assert_allclose(sample["temperatures"], temperatures[selected, 2:5], rtol=0, atol=0)


def check_links(markdown, directory):
    for target in re.findall(r"\]\(([^)]+)\)", markdown):
        link = urlsplit(target)
        if link.scheme or not link.path:
            continue
        path = (directory / unquote(link.path)).resolve()
        require(path.is_relative_to(ROOT) and path.exists(), f"Missing project link {target}")


def check_notebook():
    book = nbformat.read(ROOT / "study.ipynb", as_version=4)
    nbformat.validate(book)
    count = plots = 0
    for cell in book.cells:
        if cell.cell_type == "markdown":
            check_links(cell.source, ROOT)
        if cell.cell_type != "code":
            continue
        count += 1
        require(cell.execution_count == count, "Execute all cells in a fresh kernel")
        for node in ast.walk(ast.parse(cell.source)):
            require(not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)),
                    "Place definitions in the research module")
        for output in cell.outputs:
            require(output.output_type != "error" and output.get("name") != "stderr",
                    f"Unexpected kernel output in cell {count}")
            plots += "image/png" in output.get("data", {})
    require(plots == 9, f"Expected nine inline plots, found {plots}")
    for path in (ROOT / "README.md", RESULTS / "catalog.md", *(ROOT / "docs").glob("*.md")):
        check_links(path.read_text(encoding="utf-8"), path.parent)
    return count, plots


def check_paper(links):
    paper = ROOT / "paper" / "article.pdf"
    require(paper.read_bytes().startswith(b"%PDF-"), "Missing article")
    brief = paper.with_name("brief.pdf")
    require(brief.read_bytes().startswith(b"%PDF-"), "Missing one-page summary")
    slides = paper.with_name("slides.pdf")
    require(slides.read_bytes().startswith(b"%PDF-"), "Missing presentation")
    source = paper.with_suffix(".tex").read_text(encoding="utf-8")
    for name in re.findall(r"\\showplot(?:\[[^\]]+\])?\{(\w+)\}", source):
        require((ROOT / "figures" / f"{name}.pdf").is_file(), f"Missing figure {name}")
    if shutil.which("pdfinfo"):
        details = subprocess.check_output(["pdfinfo", str(brief)], text=True)
        require(re.search(r"^Pages:\s+1\s*$", details, re.M), "Check the summary page count")
        details = subprocess.check_output(["pdfinfo", str(slides)], text=True)
        require(re.search(r"^Pages:\s+3\s*$", details, re.M), "Check the presentation page count")
        urls = subprocess.check_output(["pdfinfo", "-url", str(paper)], text=True)
        for link in links:
            require(link in urls, f"Missing PDF source link {link}")
    if shutil.which("pdftotext"):
        text = subprocess.check_output(["pdftotext", str(paper), "-"], text=True)
        require("??" not in text, "Unresolved reference in the PDF")


def main():
    changed = verify()
    require(not changed, f"Recompute the cached results. Changed files: {changed}")
    links = check_trials()
    check_rods()
    check_offset_example()
    cells, plots = check_notebook()
    check_paper(links)
    print(f"Checked the trial summaries, sensor predictions, {cells} executed cells, "
          f"{plots} figures and the article.")


if __name__ == "__main__":
    main()

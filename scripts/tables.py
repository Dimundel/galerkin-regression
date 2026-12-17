"""Write the numerical rows of the article from checked experimental outputs."""
import argparse
import csv
import json

from research.run import ROOT, verify

RESULTS = ROOT / "results"
DEST = ROOT / "paper" / "tables"
METHODS = {
    "fd": "Central differences", "polynomial": "Local cubic",
    "box": "Window integral", "weak": "Weak, unweighted",
    "wsindy": "Weak GLS", "time": r"GLS, $P$", "space": r"GLS, $G$",
    "both": r"GLS, $P$ and $G$",
}
RODS = ("Aluminum", "Brass", "Copper")


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def line(*columns):
    return " & ".join(map(str, columns)) + r" \\"


def paired_rows(report):
    """Report the same held-out intervention for both training designs."""
    for method, name in (("ols", "Full least squares"), ("ridge", "Thresholded ridge"),
                         ("lasso", "Lasso"), ("stlsq", "STLSQ")):
        scores = report["methods"][method]
        arms = [scores[a] for a in ("repeat", "cut")]
        yield line(name, *[r["exact"] for r in arms], scores["gained"], scores["lost"],
                   *[f"{100*r['medians']['changed']:.3f}" for r in arms])


def sim_rows(report, drift=False):
    key = "drift_check" if drift else "scores"
    methods = ({"wsindy": "Weak GLS", "time": "Constant", "affine": "Affine"}
               if drift else METHODS)
    conditions = ("one", "shift", "drift") if drift else ("one", "five", "shift", "drift")
    for method, name in methods.items():
        if not drift and method in ("wsindy", "time"):
            yield r"\addlinespace[2pt]"
        cols = [] if drift else [f"{report['thresholds'][method]:.2f}"]
        for condition in conditions:
            metrics = report[key][condition][method]
            cols.extend([metrics["exact"], f"{100 * metrics['forecast_median']:.2f}"])
        yield line(name, *cols)


def score(row):
    x = row["rmse_C"]
    return "---" if x is None else f"{x:.4f}"


def mesh_rows(report):
    for nodes, entry in report["mesh"].items():
        errors = [f"{100*entry[k]:.2f}" for k in ("alpha_error", "true_beta_error",
                                                  "fitted_beta_error", "solver_gap")]
        yield line(nodes, *errors, entry["improved"])


def rod_rows(report):
    for key, name in (
            ("chord", "Endpoint interpolation"), ("reference", "Reference diffusivity"),
            ("fd", "Central differences"), ("polynomial", "Local cubic"),
            ("box", "Window integral"), ("weak", "Weak, unweighted"),
            ("linear_raw", "Weak GLS"), ("linear_time", r"GLS, $P$"),
            ("linear_space", r"GLS, $G$"), ("linear_both", r"GLS, $P$ and $G$"),
            ("network_raw", "Network, weak GLS"), ("network_both", r"Network, GLS, $P$ and $G$")):
        if key in ("fd", "linear_raw", "network_raw"):
            yield r"\addlinespace[2pt]"
        rows = [report[r]["linear_controls"] if key in report[r]["linear_controls"]
                else report[r] for r in RODS]
        yield line(name, *[score(r[key]) for r in rows])


def material_rows(report):
    for rod in RODS:
        r = report[rod]
        reverse = r["sensitivity"]["reverse"]
        yield line(rod, f"{r['reference']['alpha_mm2_s']:.2f}",
                   f"{r['linear_both']['alpha_mm2_s']:.2f}",
                   f"{r['network_both']['slope0_mm2_s']:.2f}",
                   f"{100*r['gradients']['fraction']:.1f}",
                   score(reverse["linear_both"]), score(reverse["network_both"]))


def brief_rows(report):
    for rod, direction in zip(RODS, ("26 V to 28 V", "26 V to 29 V", "Fan off to fan on")):
        scores = report[rod]
        yield line(rod, direction, score(scores["chord"]), score(scores["linear_both"]),
                   score(scores["network_both"]))


def ref_rows(data):
    for system, cases in data["rk45"].items():
        if system == "pendulum":
            yield r"\midrule"
        for key, results in cases.items():
            label = (rf"${key}\pi/16$" if system == "pendulum" else key)
            label = {"pooled": "Pooled, 116 rows", "pooled_29": "Pooled, 29 rows"}.get(key, label)
            label = label.replace(r"1\pi/16", r"\pi/16")
            comparison = data["dop853"][system][key][-1]
            last = results[-1]
            yield line(system.capitalize(), label, last["rank"], "yes" if last["exact"] else "no",
                       sci(last["error"]), sci(comparison["error"]))


def sci(number):
    if number >= .01:
        return f"{number:.3f}"
    m, e = f"{number:.2e}".split("e")
    return rf"${m}\times 10^{{{int(e)}}}$"


def catalog_rows():
    """Each label embeds the full revision-specific URL from the input catalogue."""
    with (RESULTS / "catalog.csv").open(encoding="utf-8") as file:
        catalog = list(csv.DictReader(file))
    previous = None
    for row in catalog:
        group = row["project"]
        author = row["author"].replace("Vadim (KasiukVadim)", "KasiukVadim")
        source = row["source"].replace("%", r"\%").replace("#", r"\#")
        name = row["model"].replace("–", "--").replace("N=", "N = ").replace("M=", "M = ")
        name = name.replace("Series RLC circuit, ", "Series RLC, ").replace(" elements", "")
        if previous != group and previous is not None:
            yield r"\addlinespace[3pt]"
        label = author if group != previous else ""
        hits = [rf"${row[k + '_repeat']}\to {row[k + '_cut']}$" for k in ("ridge", "lasso", "stlsq")]
        yield line(label, rf"\href{{{source}}}{{{name}}}", row["columns"],
                   f"{row['distinct_active_cuts']}/{row['active_terms']}", *hits)
        previous = group


def produce():
    heats = read("heat.json")
    fields = read("fields.json")
    return {
        "selection": paired_rows(read("selection.json")),
        "fields": sim_rows(fields),
        "drift": sim_rows(fields, drift=True),
        "mesh": mesh_rows(fields),
        "rods": rod_rows(heats),
        "materials": material_rows(heats),
        "brief": brief_rows(heats),
        "reference": ref_rows(read("reference.json")),
        "catalog": catalog_rows(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without rewriting")
    args = parser.parse_args()
    changed = verify()
    if changed:
        raise SystemExit(f"Run python -m research.run first. Changed files: {changed}")
    if not args.check:
        DEST.mkdir(exist_ok=True, parents=True)
    for name, rows in produce().items():
        dest = DEST / f"{name}.tex"
        text = "% Generated by python -m scripts.tables\n" + "\n".join(rows) + "\n"
        if args.check:
            if not dest.is_file() or dest.read_text(encoding="utf-8") != text:
                raise SystemExit(f"Out-of-date table {name}, run python -m scripts.tables")
        else:
            dest.write_text(text, encoding="utf-8")
    print("All numerical tables match the experimental results.")


if __name__ == "__main__":
    main()

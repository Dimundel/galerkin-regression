"""Reproduce the two aluminum fits in Table 6 from the raw thermocouple files."""

from research import heat


def compare():
    """Fit at 26 V and evaluate both laws on the same interior readings at 28 V."""
    pair = heat.PAIRS[0]
    rows = heat.windows(pair)
    laws = {
        "linear_both": rows.fit_linear("both"),
        "network_both": rows.fit_network(pair.reference, "both"),
    }
    # The solver receives the initial profile and the two boundary time series.
    # Only the score uses the remaining measurements of the second run.
    _, scores = heat.evaluate(pair, rows, laws, refine=False)
    return scores


if __name__ == "__main__":
    scores = compare()
    print("Aluminum, 26 V to 28 V | Interior temperature RMSE")
    for key, name in (("chord", "Endpoint interpolation"),
                      ("linear_both", "Linear diffusion"),
                      ("network_both", "Two-layer network")):
        print(f"{name:<24} {scores[key]['rmse_C']:.4f} °C")

"""The P2Predict Python API from start to finish.

    pip install p2predict
    python examples/python_api.py        (from the repository root)
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import p2predict


def main() -> None:
    print(f"P2Predict {p2predict.__version__}\n")

    # 1. Train on past purchases: a CSV path or a DataFrame. P2Predict picks the
    #    specs and leaves out part numbers, dates and near-copies of the price.
    model = p2predict.train("examples/example.csv", target="Price")
    print("Specs used:", ", ".join(model.features))

    # 2. How far can you trust it? Every part was priced by models that had never
    #    seen its specs.
    print("Trust:", model.quality()["assessment"]["headline"], "\n")

    # 3. What should this part cost, and what is that number good for?
    part = {"Weight": 15, "Region": "EU", "Size": "Standard"}
    answer = model.estimate(part)
    print(f"Estimate {answer['estimate']:.2f}, "
          f"likely {answer['low']:.2f} to {answer['high']:.2f}")
    print(answer["judgment"]["decision"], "->", answer["judgment"]["say_to_user"], "\n")

    # 4. Is this quote fair? Measured against the model's own misses.
    quote = model.check_quote(part, quote=1.5 * answer["estimate"], annual_volume=20_000)
    print(quote["position"], "->", quote["judgment"]["say_to_user"], "\n")

    # 5. What drives the price, and what would a change do?
    for spec, factor in model.explain(part).multiplicative_factors.items():
        print(f"  {spec}: {100 * (factor - 1):+.0f}%")
    change = model.what_if(part, {"Region": "CN"})
    print(f"Buying it in CN instead: {change.delta:+.2f} a part ({change.delta_pct:+.0f}%)")
    print("But:", model.judge_what_if(part, {"Region": "CN"})["judgment"]["say_to_user"], "\n")

    # 6. Which prices in a file deserve a call?
    table, summary = model.find_overpriced("examples/example.csv", price_column="Price",
                                           id_column="CPN")
    print(summary["judgment"]["say_to_user"])
    print(table[["id", "paid", "estimate", "over_pct", "position"]].head(3).to_string(index=False))

    # 7. Save it and load it again.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "parts.model"
        model.save(path)
        again = p2predict.PriceModel.load(path)
        assert again.estimate(part) == answer


if __name__ == "__main__":
    main()

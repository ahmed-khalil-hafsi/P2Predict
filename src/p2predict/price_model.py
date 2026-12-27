"""``train`` and ``PriceModel``: P2Predict from Python, in two names.

    import p2predict

    model = p2predict.train("purchases.csv", target="Price")
    model.estimate({"Weight": 15, "Region": "EU", "Supplier": "A"})
    model.check_quote({"Weight": 15, "Region": "EU", "Supplier": "A"}, quote=14.2)
    model.find_overpriced("rfq.csv", price_column="Quote")

The CLI and the MCP server answer through the same methods, so the three can't
disagree about a part.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from p2predict import judgment as J
from p2predict.domain import check_part, plain, training_domain
from p2predict.engine import fit_price_model, purchase_keys, spec_keys, spec_limit
from p2predict.explain import explain_row
from p2predict.input_checks import read_parts_csv, read_thousands
from p2predict.intervals import predict_interval
from p2predict.model_utils import coerce_features, extract_feature_info, inner_pipeline
from p2predict.prepare_data import rows_with_a_price
from p2predict.trained_model_io import LoadModel, SaveModel

# Spaces, underscores and punctuation differ between a CSV header and however
# an agent spells it back. Letters do not: \W keeps letters of every alphabet,
# so a Chinese or Greek spec name does not collapse to the empty string and
# match whatever is sent next.
_SAME_NAME = re.compile(r"[\W_]+", re.UNICODE)


def _amounts(column: pd.Series, name: str, what: str = "prices") -> np.ndarray:
    """A column of prices or volumes; NaN where there is none to read.

    A price column written as "12.40 each" reads as all-NaN. Silently, every row
    then has no price to compare, and the summary blames the parts instead of
    the column. A few unreadable cells are the caller's to report.
    """
    numbers = pd.to_numeric(
        read_thousands(column), errors="coerce"
    ).to_numpy(dtype=float, copy=True)
    usable = np.isfinite(numbers) & (numbers > 0)
    if len(numbers) and usable.mean() < 0.5:
        example = next(
            (plain(v) for v, ok in zip(column, usable) if not ok and pd.notna(v)), "blank"
        )
        raise ValueError(
            f"Column '{plain(name)}' doesn't read as {what}: {usable.sum()} of "
            f"{len(numbers)} values are usable (for example '{example}'). Write "
            "plain numbers without currency or unit, or name another column."
        )
    numbers[~usable] = np.nan
    return numbers


def _given_nothing(value) -> bool:
    return bool(pd.isna(value))


def _same_value(a, b) -> bool:
    """Whether two spec values are the same part's, 5 and 5.0 included."""
    if pd.isna(a) and pd.isna(b):
        return True
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def train(data, target: str, features=None, *, algorithm="auto", budget="fast",
          log_target="auto", time_column=None, max_features=None,
          allow_leaky_features=False) -> "PriceModel":
    """Train a price model on a DataFrame or a CSV path.

    Without ``features``, the most useful specs are picked and columns that
    can't be specs (part numbers, dates, near-copies of the price) are left
    out. So are rows without a price, zero or less included, unless
    ``log_target`` is "off". ``algorithm`` is "auto" (recommended), "blend", "search", or one of
    "ridge", "random_forest", "xgboost".
    """
    from p2predict.feature_selection import choose_training_features

    source = None
    if not isinstance(data, pd.DataFrame):
        source = str(Path(data).expanduser().resolve())
        data = read_parts_csv(source)
    if target not in data.columns:
        raise ValueError(f"No column '{target}'. Columns: {list(data.columns)}")
    data, _ = rows_with_a_price(data, target, log_target)
    candidates = data.drop(columns=[time_column]) if time_column else data
    choice = choose_training_features(
        candidates, target, features,
        max_features=max_features or spec_limit(
            data[target], engine=algorithm, time_aware=time_column is not None,
            log_target_mode=log_target,
        ),
        allow_leaky=allow_leaky_features,
    )
    if choice.leaky_requested:
        raise ValueError(
            "These columns nearly copy the price, so a model using them would be "
            f"useless on new parts: {[d['feature'] for d in choice.leaky_requested]}. "
            "Leave them out, or pass allow_leaky_features=True."
        )
    return PriceModel(fit_price_model(
        data, choice.selected, target, engine=algorithm, budget=budget,
        log_target_mode=log_target, time_column=time_column, source_csv=source,
    ).metadata())


class PriceModel:
    """A trained model. Wraps the dict stored in a ``.model`` file (``data``)."""

    def __init__(self, data: dict):
        self.data = data
        self.target = data["target_feature"]
        self.features = list(data["features"])
        self.feature_types, self.categories = extract_feature_info(
            inner_pipeline(data["model"])
        )
        self._assessment = None

    @classmethod
    def load(cls, path) -> "PriceModel":
        """Load a ``.model`` file. Only open files you trust: they can run code."""
        return cls(LoadModel(path))

    def save(self, path) -> None:
        SaveModel(self.data, str(path))

    # -- reading parts ------------------------------------------------------

    def match_names(self, part: dict, exact_wins=False) -> tuple[dict, list[str]]:
        """``part`` with its keys spelled as this model spells them ("product
        group" for "product_group"), and the keys that match nothing.

        ``exact_wins``: in a file, a column "weight" next to the "Weight" the
        model knows is just another column. In a question it is a contradiction.
        """
        known: dict[str, str | None] = {}
        for f in self.features:
            loose = _SAME_NAME.sub("", f.casefold())
            # Two specs that differ only in punctuation ("Tol+" and "Tol-") must
            # not both answer to "tol": that would pick one at random.
            known[loose] = None if loose in known or not loose else f
        out, ignored = {}, []
        for key, value in part.items():
            name = key if key in self.features else known.get(
                _SAME_NAME.sub("", str(key).casefold())
            )
            if name is None or (exact_wins and name != key and name in part):
                ignored.append(key)
            elif name == key:
                out[name] = value
            else:
                other = part[name] if name in part else out.get(name, value)
                if not _same_value(other, value):
                    raise ValueError(
                        f"'{plain(name)}' was given twice with different values: "
                        f"{plain(other)} and {plain(value)}."
                    )
                out[name] = other
        return out, ignored

    def describe_spec(self, name: str) -> str:
        """What to ask the user for, e.g. "'Region' (one of: EU, US)"."""
        seen = self.categories.get(name)
        if seen:
            shown = ", ".join(plain(c) for c in seen[:6] if not pd.isna(c))
            return f"'{plain(name)}' (such as {shown})"
        box = (self.data.get("feature_domain") or {}).get(name)
        if box:
            return f"'{plain(name)}' (a number, {box['min']:g} to {box['max']:g} so far)"
        return f"'{plain(name)}' (a number)"

    def table(self, parts, strict=True) -> pd.DataFrame:
        """Parts as the model reads them. ``parts`` is a dict, a list of dicts or
        a DataFrame. Raises ``ValueError`` naming whatever is missing."""
        if isinstance(parts, dict):
            parts = [parts]
        if not isinstance(parts, pd.DataFrame):
            parts = pd.DataFrame([self.match_names(p)[0] for p in parts])
        else:
            names, _ = self.match_names({c: c for c in parts.columns}, exact_wins=True)
            parts = parts.rename(columns={old: new for new, old in names.items()})
        missing = [f for f in self.features if f not in parts.columns]
        if missing:
            raise ValueError(
                "Still needed: " + "; ".join(map(self.describe_spec, missing)) + "."
            )
        table = coerce_features(
            parts[self.features].copy(), self.feature_types, self.categories, strict=strict
        )
        # A missing number is fine — the pipeline imputes it — but an infinite
        # one is not a measurement, and sklearn's own refusal names no spec.
        endless = [
            f for f, kind in self.feature_types.items()
            if kind == "Numerical" and np.isinf(
                pd.to_numeric(table[f], errors="coerce").to_numpy(dtype=float)
            ).any()
        ]
        if endless:
            raise ValueError(
                f"{', '.join(endless)} must be a measurement, not infinity."
            )
        return table

    # -- numbers ------------------------------------------------------------

    def predict(self, parts) -> np.ndarray:
        return np.asarray(self.data["model"].predict(self.table(parts)), dtype=float)

    def predict_interval(self, parts, coverage=0.90) -> list:
        """The likely range of each part: an ``IntervalResult`` per row.

        ``low`` and ``high`` are NaN for a part missing a spec that matters: the
        range was measured on complete parts and doesn't hold for it.
        """
        X = self.table(parts)
        ranges = predict_interval(
            self.data["model"], X, self.data["calibration"], coverage
        )
        matter = self._specs_that_matter() if X.isna().any(axis=None) else []
        if matter:
            for r, gap in zip(ranges, X[matter].isna().any(axis=1)):
                if gap:
                    r.low = r.high = float("nan")
        return ranges

    def explain(self, part):
        """What each spec adds to or takes off the price (an ``Explanation``)."""
        return explain_row(
            self.data["model"], self.table(part), self.data.get("background_sample")
        )

    def what_if(self, part, changes: dict, coverage=0.90):
        """Compare the part with the same part after ``changes`` (a
        ``WhatIfResult``). See :meth:`judge_what_if` for what it is worth."""
        from p2predict.whatif import compute_whatif

        base, after, named = self._before_and_after(part, changes)
        return compute_whatif(
            self.data["model"], base, {k: after.iloc[0][k] for k in named},
            self.feature_types, background_X=self.data.get("background_sample"),
            calibration=self.data.get("calibration") if coverage else None,
            coverage=coverage or 0.90, feature_importances=self.importances(),
        )

    def _before_and_after(self, part, changes):
        named, unknown = self.match_names(changes)
        if unknown or not named:
            raise ValueError(
                f"The model doesn't know {unknown}. It can change {self.features}."
                if unknown else "No change was given."
            )
        base = self.table(part)
        return base, self.table({**base.iloc[0].to_dict(), **named}), named

    def judge_what_if(self, part, changes: dict, result=None) -> dict:
        """``{"judgment", "whatif", "in_domain"}``: the comparison and whether the
        history can support it at all."""
        from p2predict.domain import cap_reliability
        from p2predict.model_utils import whatif_to_dict

        base, after, named = self._before_and_after(part, changes)
        view = whatif_to_dict(result or self.what_if(part, changes))
        # A move is only as good as its weaker end: a supplier the model has never
        # seen is priced as the average one, which says nothing about that supplier.
        ends_judged = [self._judged(end)[0] for end in (base, after)]
        ends = [e["in_domain"] for e in ends_judged]
        worst = ("out_of_domain", "unknown", "in_domain")
        in_domain = min(ends, key=lambda c: worst.index(c["status"]))
        thin = [
            t for end in (base, after) for t in self._thin(end.iloc[0].to_dict(), named)
        ]
        summary = view["summary"]
        capped = cap_reliability(summary.get("reliability", "quote"), in_domain["status"])
        if capped != summary.get("reliability") or in_domain["status"] == "out_of_domain":
            summary.update(reliability=capped, say_to_user=in_domain["say_to_user"],
                           capped_by="in_domain")
        elif thin:
            summary.update(reliability="quote", say_to_user=J.thin_sentence(thin),
                           capped_by="few_parts")
        return {
            "judgment": J.judge_change(
                summary, view["changes"], in_domain, thin,
                part_decisions=[e["judgment"]["decision"] for e in ends_judged],
            ),
            "whatif": view, "in_domain": in_domain,
        }

    def _thin(self, part: dict, specs=None) -> list[tuple]:
        """Suppliers, materials and so on that hardly any past part had. Without
        ``specs``, only those that move the price enough to matter."""
        counts = self.data.get("category_counts") or {}
        if specs is None:
            specs = self._specs_that_matter()
        return [
            (name, part[name], counts[name][str(part[name])]) for name in specs
            if name in counts
            and counts[name].get(str(part[name]), J.MIN_PARTS_PER_CATEGORY) < J.MIN_PARTS_PER_CATEGORY
        ]

    def _specs_that_matter(self) -> list[str]:
        """The specs that move the price; all of them when that isn't known."""
        from p2predict.quality import feature_signal

        weights = dict(self.importances() or [(f, 1.0) for f in self.features])
        total = sum(weights.values()) or 1.0
        return [f for f, w in weights.items() if feature_signal(100 * w / total) != "weak"]

    def importances(self) -> list | None:
        """How much each spec moves the price, biggest first."""
        if self.data.get("importances") is None:
            from p2predict.training import extract_feature_importances

            try:
                self.data["importances"] = extract_feature_importances(
                    self.data["model"], self.data.get("background_sample")
                )
            except Exception:
                return None
        return self.data["importances"]

    def quality(self) -> dict:
        """How far to trust this model, measured on parts it had not seen."""
        from p2predict.quality import build_quality_report

        return build_quality_report(self.data, self.importances())

    def verdict(self) -> str:
        """The one-word form of :meth:`quality`, "unknown" if never measured."""
        if self._assessment is None:
            from p2predict.quality import build_quality_report

            try:
                self._assessment = build_quality_report(self.data)["assessment"]
            except ValueError:
                self._assessment = {"verdict": "unknown"}
        return self._assessment["verdict"]

    # -- answers ------------------------------------------------------------

    def _judged(self, X: pd.DataFrame) -> list[dict]:
        """Estimate, 9-in-10 range, range check and judgment for each row."""
        model, calibration = self.data["model"], self.data.get("calibration")
        if calibration and calibration.get("residuals"):
            rows = [
                # With too few checked parts for nine in ten, there is no such range.
                (r.prediction, r.low, r.high) if r.coverage >= 0.90
                else (r.prediction, None, None)
                for r in predict_interval(model, X, calibration, 0.90)
            ]
        else:
            rows = [(float(p), None, None) for p in np.ravel(model.predict(X))]
        box, verdict = training_domain(self.data), self.verdict()
        matter = self._specs_that_matter() if X.isna().any(axis=None) else []
        out = []
        for (estimate, low, high), part in zip(rows, X.to_dict("records")):
            in_domain = check_part(part, box)
            gaps = [f for f in in_domain["missing"] if f in matter]
            if gaps:
                low = high = None
            out.append({
                "estimate": estimate, "low": low, "high": high,
                "in_domain": in_domain, "missing_that_matter": gaps,
                "judgment": J.judge_part(
                    estimate, low, high, in_domain=in_domain, model_verdict=verdict,
                    thin=self._thin(part), gaps=gaps,
                ),
            })
        return out

    def estimate(self, part) -> dict:
        """What the part should cost, how sure that is, and what it is good for.

        ``judgment.say_to_user`` is a sentence to pass on as it is.
        """
        return self._judged(self.table(part))[0]

    def _without_this_part(self, judged: list[dict], X: pd.DataFrame) -> list[dict]:
        """The same answers, but for specs the model was trained on the estimate
        is the one made by models that never saw this part.

        Otherwise a part vouches for its own price: the model learned from it, so
        the gap to its estimate is small however odd the price is. ``check_quote``
        and ``find_overpriced`` both go through here, so they cannot disagree
        about the same part.
        """
        unseen = self.data.get("unseen_estimates") or {}
        out = []
        for key, row in zip(spec_keys(X), judged):
            fresh = unseen.get(key)
            if fresh is None or fresh <= 0 or not row["estimate"] or row["estimate"] <= 0:
                out.append({
                    **row, "priced_without_this_part": False, "with_this_part": None,
                })
                continue
            scale = fresh / row["estimate"]
            # Outside its own range, the part's price rests on its own purchases
            # and not on what similar parts cost. The user must hear both.
            apart = row["low"] is not None and not row["low"] <= fresh <= row["high"]
            out.append({
                **row, "estimate": fresh, "priced_without_this_part": True,
                "with_this_part": row["estimate"] if apart else None,
                "low": row["low"] * scale if row["low"] is not None else None,
                "high": row["high"] * scale if row["high"] is not None else None,
            })
        return out

    def check_quote(self, part, quote: float, annual_volume=None) -> dict:
        """Is this quote fair? Compared with the model's own misses on parts it
        had not seen, so the answer allows for how rough the model is.

        A part whose specs the model was trained on is compared with an estimate
        made without it (see ``_without_this_part``).
        """
        quote = float(quote)
        if not (np.isfinite(quote) and quote > 0):
            raise ValueError("The quote must be a price above zero.")
        X = self.table(part)
        row = self._without_this_part(self._judged(X), X)[0]
        actual, checked = J.checked_prices(self.data)
        out = J.judge_quote(
            quote, row["estimate"], row["judgment"],
            J.ratios_near(row["estimate"], actual, checked),
            in_domain=row["in_domain"], annual_volume=annual_volume,
            without_this_part=row["priced_without_this_part"],
            with_this_part=row["with_this_part"], low=row["low"], high=row["high"],
        )
        out.update(low=row["low"], high=row["high"], in_domain=row["in_domain"],
                   priced_without_this_part=row["priced_without_this_part"])
        if out["position"] in ("unusually_high", "high_side"):
            out["ask_the_supplier"] = J.questions_for_supplier(
                self.explain(part), X.iloc[0].to_dict()
            )
        return out

    def find_overpriced(self, parts, price_column: str, *, id_column=None,
                        volume_column=None) -> tuple[pd.DataFrame, dict]:
        """Which of these prices deserve a call?

        Returns every row with its estimate and position, most money at stake
        first, and a summary. Parts the model was trained on are compared with
        an estimate made without them; otherwise each would vouch for itself.
        """
        if not isinstance(parts, pd.DataFrame):
            parts = read_parts_csv(parts, text_columns=self.categories)
        for column in (price_column, id_column, volume_column):
            if column is not None and column not in parts.columns:
                raise ValueError(f"No column '{column}'. Columns: {list(parts.columns)}")
        parts = parts.reset_index(drop=True)
        X = self.table(parts, strict=False)
        paid = _amounts(parts[price_column], price_column)
        volume = (
            _amounts(parts[volume_column], volume_column, "pieces a year")
            if volume_column else np.ones(len(parts))
        )
        actual, checked = J.checked_prices(self.data)
        trained = set(self.data.get("trained_purchases") or [])
        # The same specs AND the same price: this row is one the model was
        # trained on, not a new quote for a part like it.
        same = sum(k in trained for k in purchase_keys(X, paid)) if trained else 0
        rows = []
        for i, judged in enumerate(self._without_this_part(self._judged(X), X)):
            estimate, low, high = judged["estimate"], judged["low"], judged["high"]
            where, obstacle = J.standing(
                paid[i], estimate, judged["judgment"],
                J.ratios_near(estimate, actual, checked), in_domain=judged["in_domain"],
                without_this_part=judged["priced_without_this_part"], low=low, high=high,
            )
            if not np.isfinite(paid[i]):
                note = "no readable price"
            else:
                note = {
                    None: "", "no_estimate": "no usable estimate",
                    "outside": judged["in_domain"]["say_to_user"],
                    "missing": judged["in_domain"]["say_to_user"],
                    "too_rough": "the likely range for this part is too wide",
                }[obstacle]
            judgeable = where["position"] not in ("cannot_judge", "check_units")
            rows.append({
                "id": parts[id_column].iloc[i] if id_column else f"row {i + 1}",
                "paid": paid[i], "estimate": estimate, "low": low, "high": high,
                "over_pct": 100 * (paid[i] / estimate - 1) if judgeable else np.nan,
                "money_over": (paid[i] - estimate) * volume[i] if judgeable else np.nan,
                "position": where["position"], "this_far": where["this_far"],
                "decision": judged["judgment"]["decision"], "note": note,
            })
        table = pd.DataFrame(rows)
        table["_first"] = table["position"].eq("unusually_high")
        table = table.sort_values(
            ["_first", "money_over"], ascending=False, na_position="last", kind="stable"
        ).drop(columns="_first")
        return table, self._screening_summary(
            table, same, len(checked), bool(trained), price_column,
            int((table["position"].eq("unusually_high")
                 & table["money_over"].isna()).sum()),
        )

    def _screening_summary(self, table, n_same: int, n_checked: int,
                           knows_history: bool, price_column: str,
                           n_no_volume: int) -> dict:
        count = table["position"].value_counts()
        high = int(count.get("unusually_high", 0))
        units = int(count.get("check_units", 0))
        skipped = int(count.get("cannot_judge", 0))
        judged = len(table) - units - skipped
        by_chance = round(judged * J.UNUSUAL_SHARE)
        own_history = n_same > len(table) / 2
        verdict = self.verdict()
        whole_file = False
        if judged == 0:
            say, step = "I can't judge any of these prices with this model.", (
                "Check that the file is about the same kind of parts."
            )
        elif n_checked < J.MIN_CHECKED_FOR_POSITION:
            say, step = (
                "Your price history is too short to say which prices are unusual.",
                "Add more purchases and train again.",
            )
        elif high == 0:
            say, step = f"None of the {judged} prices stands out as high for its specs.", (
                "No calls needed on price."
            )
        else:
            say = (
                f"{high} of {judged} prices in '{plain(price_column)}' are unusually "
                "high for their specs."
            )
            say += (
                " This is the file the model learned from, so these are simply its "
                "most expensive parts for what they are. Some will have a good reason "
                "that isn't in the data." if own_history else
                f" About {by_chance} would be by chance alone, so this is a call "
                "list, not proof."
            )
            step = "Ask about the top of the list first: that is where most money is."
        ratio = table["paid"] / table["estimate"]
        ratio = float(ratio[~table["position"].isin(["cannot_judge", "check_units"])].median())
        n_low = int(count.get("unusually_low", 0))
        if judged >= 5 and max(high, n_low) > judged / 2:
            # One supplier can be expensive. A whole file that is off the same way
            # is a file on another basis.
            whole_file = True
            say = (
                f"{max(high, n_low)} of {judged} prices in '{plain(price_column)}' are far "
                f"{'above' if high > n_low else 'below'} your history, typically "
                f"{ratio:.2g} times it. When a whole file is off the same way, the "
                "usual reason is another currency, another unit or older prices."
            )
            step = (
                "Ask the user which currency, unit and date these prices have before "
                "calling anyone."
            )
        if n_no_volume and not whole_file:
            say += (
                f" {n_no_volume} of them had no readable yearly volume, so what is "
                "lost there isn't known; look for it at the end of the list."
            )
            step = (
                "Ask for the missing volumes, or look at those parts by hand: the "
                "biggest one may be among them."
            )
        if verdict in ("unreliable", "insufficient_data") and judged:
            say += " The model itself is weak, so check a few by hand before calling anyone."
        if units:
            say += f" {units} price(s) look like a different unit or currency; check those first."
            if high == 0:
                step = "Check the prices that look like a different unit first."
        if skipped:
            say += f" {skipped} part(s) could not be judged."
            if high == 0 and not units:
                step = "The parts that could not be judged need a quote or more history."
        if not knows_history and judged:
            # An old model, or one too large to cross-fit: it cannot tell whether
            # these are the prices it learned from.
            say += (
                " This model can't tell whether these are the same prices it was "
                "trained on; if they are, the comparison flatters them."
            )
        return {
            "n_parts": len(table), "worth_a_call": high,
            "expected_by_chance": None if own_history else by_chance,
            "already_bought": n_same,
            "price_column_used": price_column, "without_volume": n_no_volume,
            "check_units": units, "not_judged": skipped,
            "judgment": {
                "decision": "negotiate" if not whole_file and (
                    table.loc[table["position"].eq("unusually_high"), "decision"]
                    .isin(["benchmark", "negotiate"]).any()
                ) else "compare_only",
                "say_to_user": say, "next_step": step,
                "never_say": ["These suppliers are overcharging.", "You will save this much."],
            },
        }

    def similar_purchases(self, part, history=None, n: int = 5) -> dict:
        """The most similar parts in ``history`` (a DataFrame or CSV path), by the
        specs that move the price, with what was paid for them.

        ``history`` defaults to the file the model was trained on, if it is still
        there. The model file itself holds the prices it was checked against and
        a sample of up to 100 parts' specs, but not the file.
        """
        if history is None:
            history = self.data.get("source_csv")
            if not history or not Path(history).exists():
                raise ValueError(
                    "The file this model was trained on is gone. Pass a CSV with "
                    "past purchases."
                )
        if not isinstance(history, pd.DataFrame):
            history = read_parts_csv(history, text_columns=self.categories)
        if self.target not in history.columns:
            raise ValueError(f"The history has no '{self.target}' column.")
        price = pd.to_numeric(read_thousands(history[self.target]), errors="coerce")
        history, price = history[price > 0], price[price > 0]
        if history.empty:
            raise ValueError("The history holds no prices.")
        target, past = self.table(part).iloc[0], self.table(history, strict=False)

        weight = dict(self.importances() or [(f, 1.0) for f in self.features])
        total = sum(weight.values()) or 1.0
        distance = np.zeros(len(past))
        for name in self.features:
            share, column = weight.get(name, 0.0) / total, past[name]
            if self.feature_types[name] == "Numerical":
                spread = column.quantile(0.95) - column.quantile(0.05)
                gap = ((column - target[name]).abs() / (spread or 1.0)).clip(upper=1.0)
                distance += share * gap.fillna(1.0).to_numpy(dtype=float)
            else:
                distance += share * (column.astype(str) != str(target[name])).to_numpy()
        # A tenth of the way across what matters is close; more is another part.
        near = np.argsort(distance, kind="stable")
        near = near[distance[near] <= 0.10]
        prices = price.to_numpy()[near]
        found = [{
            "price": float(price.iloc[i]),
            "same_specs": bool(distance[i] == 0),
            "differs_in": [
                {"spec": f, "there": past[f].iloc[i]} for f in self.features
                if not _same_value(past[f].iloc[i], target[f])
            ],
        } for i in near[:n]]
        judged = self._judged(self.table(part))[0]
        out = {"n_similar": len(near), "purchases": found,
               "judgment": judged["judgment"]}
        if not len(near):
            blank = [f for f in self._specs_that_matter() if _given_nothing(target[f])]
            out["say_to_user"] = (
                f"I can't look for similar parts without {', '.join(map(self.describe_spec, blank))}."
                if blank else "You haven't bought anything close to this part before."
            )
            return out
        middle = float(np.median(prices))
        out.update(median_paid=middle, range_paid=[float(prices.min()), float(prices.max())])
        out["say_to_user"] = (
            f"You bought {len(near)} similar part{'s' if len(near) > 1 else ''} "
            f"for {J.money(prices.min())} to {J.money(prices.max())}, "
            f"typically {J.money(middle)}." if len(near) > 1 else
            f"You bought one similar part, for {J.money(middle)}."
        )
        row = judged
        if row["judgment"]["decision"] == "get_quote":
            # The model can't price this part, so its number must not appear
            # next to real purchases as if it could be compared with them.
            out["say_to_user"] += " " + row["judgment"]["say_to_user"]
            return out
        estimate = float(row["estimate"])
        if estimate > 0 and abs(middle / estimate - 1) > 0.20:
            out["say_to_user"] += (
                f" The model says {J.money(estimate)}, which is quite different, so "
                "mention both figures."
            )
        return out

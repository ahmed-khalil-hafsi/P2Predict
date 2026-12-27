"""What may a buyer do with this number? Decided here, not by the agent.

A strong model can weigh accuracy, bias, range and reach by itself. A weaker
one picks the first number it sees and states it as fact. So every answer about
a part carries one ``judgment``, computed by the rules in this file:

    decision      one of DECISIONS, from most to least the number can carry
    say_to_user   a sentence to repeat as it is
    next_step     what to do now
    never_say     claims this result does not support
    because       short reasons, for whoever asks why

An agent that only repeats ``say_to_user`` and follows ``next_step`` gives sound
advice. Rules only ever lower a decision: no good sign can buy back a bad one.
All thresholds are at the top. They are judgment calls about how buyers use a
number, not measured optima.
"""

from __future__ import annotations

import math

import numpy as np

from p2predict.domain import plain
from p2predict.quality import interval_reliability

# benchmark     tight range, sound model: may set a target price
# negotiate     good for opening a conversation and ranking, not for one price
# compare_only  use differences between options, not the level
# get_quote     the number should not be used
DECISIONS = ("benchmark", "negotiate", "compare_only", "get_quote")

# How wide a 9-in-10 range each decision can bear is set in ``quality``, where
# ``interval_reliability`` lives, so the two never disagree.
_RANGE_LIMIT = {"trust": "benchmark", "caution": "negotiate", "quote": "get_quote"}
# Past this factor the range says nothing, and printing it would only confuse.
SHOW_RANGE_MAX_FACTOR = 10.0

# A supplier or material seen on fewer parts than this is an anecdote.
MIN_PARTS_PER_CATEGORY = 5

# Where a quote stands, by the share of checked parts whose real price was at
# least this far above (or below) their estimate.
UNUSUAL_SHARE = 0.05
HIGH_SIDE_SHARE = 0.25
# With fewer checked parts, "1 in 20" can't be told from chance.
MIN_CHECKED_FOR_POSITION = 20

# A quote this many times off the estimate is more likely per 100 pieces, or in
# another currency, than a bad price.
UNIT_MISMATCH_FACTOR = 20.0

_MODEL_LIMIT = {
    "trustworthy": "benchmark",
    "usable": "negotiate",
    "unknown": "negotiate",
    "unreliable": "compare_only",
    "insufficient_data": "compare_only",
}

_NEVER = {
    "benchmark": ["This is the correct price.", "The supplier is overcharging."],
    "negotiate": [
        "This part should cost exactly this much.", "The supplier is overcharging.",
    ],
    "compare_only": [
        "This part should cost this much.", "This is a target price.",
        "The supplier is overcharging.",
    ],
    "get_quote": [
        "Any price for this part based on this model.", "The supplier is overcharging.",
    ],
}

_NEXT = {
    "benchmark": "Use the estimate as your target and the range as your limits.",
    "negotiate": (
        "Open the conversation with it and ask what justifies a difference. "
        "Don't present it as the price."
    ),
    "compare_only": "Compare options with it. Get a quote before setting a target.",
    "get_quote": "Ask a supplier for a quote.",
}


def money(value: float) -> str:
    """A price as a buyer writes it: 1,240 or 3.18 or 0.0042."""
    size = abs(value)
    if size >= 1000:
        return f"{value:,.0f}"
    if size >= 1 or size == 0:
        return f"{value:,.2f}"
    return f"{value:.{min(8, 1 - math.floor(math.log10(size)))}f}"


def _lower(a: str, b: str) -> str:
    return max(a, b, key=DECISIONS.index)


def is_price(value) -> bool:
    """A number that can be a price at all: finite and above zero. An additive
    model can predict below zero on a cheap part, and every sentence built on
    such a number is nonsense, so each entry point checks this first."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and value > 0


def _no_price(what: str) -> dict:
    """The judgment when the model's own number cannot be a price."""
    return {
        "decision": "get_quote",
        "say_to_user": f"I can't {what} from your history: the model's own number "
                       "for it isn't a usable price. Get a quote for this part.",
        "next_step": _NEXT["get_quote"],
        "never_say": _NEVER["get_quote"],
        "because": ["the model's estimate for this part is not a usable price"],
    }


def thin_sentence(thin: list[tuple]) -> str:
    """``thin``: ``(spec, value, number of parts)`` for each rarely seen value."""
    return " ".join(
        f"Only {n} of your past parts {'has' if n == 1 else 'have'} "
        f"{plain(name)} '{plain(value)}', so that rests on very little."
        for name, value, n in thin
    )


def judge_part(estimate, low, high, *, in_domain: dict, model_verdict: str | None,
               thin=(), gaps=()) -> dict:
    """The judgment for one part. ``low`` and ``high`` are its 9-in-10 range,
    or None when the model can't give one; ``thin`` as in ``thin_sentence``.
    ``gaps``: specs nobody gave that matter for the price. The estimate is then
    that of an average part, and no range measured on complete parts holds."""
    if not is_price(estimate):
        return _no_price("price this part")
    decision, because = "benchmark", []

    def limit(to, reason):
        nonlocal decision
        if DECISIONS.index(to) > DECISIONS.index("benchmark"):
            because.append(reason)
        decision = _lower(decision, to)

    status = in_domain["status"]
    if status == "out_of_domain":
        limit("get_quote", "the part is unlike the ones the model learned from")
    elif status == "unknown":
        limit("negotiate", "some specs are missing or could not be checked")

    if gaps:
        limit("compare_only", "a spec that matters is missing")
    if thin:
        limit("compare_only", "a spec that matters was seen on very few parts")

    verdict = model_verdict or "unknown"
    limit(_MODEL_LIMIT[verdict], {
        "usable": "the model is even-handed but not precise",
        "unknown": "it isn't clear whether the model runs high or low",
        "unreliable": "the model runs high or low overall",
        "insufficient_data": "too few parts to check the model on",
    }.get(verdict, ""))

    factor = _range_factor(estimate, low, high)
    if gaps:
        factor = None
    elif factor is None:
        limit("negotiate", "the model can't say how sure it is")
    else:
        reach = _RANGE_LIMIT[interval_reliability(low, estimate, high)]
        limit(reach, {
            "negotiate": "the likely range is moderate",
            "get_quote": "the likely range is too wide",
        }.get(reach, ""))

    say = _part_sentence(decision, estimate, low, high, factor, in_domain, gaps)
    if thin and status != "out_of_domain":
        say += " " + thin_sentence(thin)
    return {
        "decision": decision,
        "say_to_user": say,
        "next_step": (
            f"Ask the user for {_names(gaps)}, then ask again."
            if gaps and status != "out_of_domain" else _NEXT[decision]
        ),
        "never_say": _NEVER[decision],
        "because": because,
    }


def _names(specs) -> str:
    return ", ".join(f"'{plain(s)}'" for s in specs)


def _range_factor(estimate, low, high):
    if low is None or high is None:
        return None
    if estimate <= 0 or low <= 0:
        return float("inf")
    return max(high / estimate, estimate / low)


def usable_range(estimate, low, high) -> dict | None:
    """The 9-in-10 range to show, or None when it is too wide to mean anything."""
    factor = _range_factor(estimate, low, high) if estimate is not None else None
    if factor is None or factor > SHOW_RANGE_MAX_FACTOR:
        return None
    return {"low": low, "high": high, "nine_in_ten": True}


def _part_sentence(decision, estimate, low, high, factor, in_domain, gaps=()) -> str:
    if in_domain["status"] == "out_of_domain":
        named = "; ".join(i["detail"] for i in in_domain["issues"][:3])
        return (
            f"I can't price this part from your history: {named}. "
            "Get a quote for it."
        )
    if gaps:
        return (
            f"Without {_names(gaps)} I can only say what an average part costs: very "
            f"roughly {money(estimate)}. This part could cost far more or less."
        )
    if factor is not None and factor > SHOW_RANGE_MAX_FACTOR:
        return "I can't give a usable price range for this part. Get a quote for it."
    span = (
        f" Nine times in ten, a part like this costs between {money(low)} and "
        f"{money(high)}." if factor is not None else ""
    )
    text = {
        "benchmark": (
            f"Your history points to about {money(estimate)}.{span} That is tight "
            "enough to use as a target."
        ),
        "negotiate": (
            f"Your history points to about {money(estimate)}.{span} Good for opening "
            "the conversation, not for fixing the price."
        ),
        "compare_only": (
            f"Very roughly {money(estimate)}.{span} The level can't be relied on, so "
            "use it only to compare options."
        ),
        "get_quote": (
            f"Your history points to somewhere around {money(estimate)}, but the "
            f"spread is too wide to act on.{span} Get a quote for this part."
        ),
    }[decision]
    if in_domain["status"] == "unknown" and in_domain.get("missing"):
        text += f" I had no usable value for {_names(in_domain['missing'])}; add it for a better answer."
    return text


# ---------------------------------------------------------------------------
# A supplier's quote, or a price already paid
# ---------------------------------------------------------------------------


def price_ratios(loaded: dict) -> np.ndarray:
    """Actual price over estimate for every part the model was checked on."""
    actual, estimate = checked_prices(loaded)
    return actual / estimate if len(actual) else actual


def checked_prices(loaded: dict):
    """``(actual, estimate)`` for every part the model was checked on."""
    actual = np.asarray(loaded.get("holdout_y_test") or [], dtype=float)
    estimate = np.asarray(loaded.get("holdout_y_pred") or [], dtype=float)
    if len(actual) != len(estimate):
        return np.array([]), np.array([])
    ok = (actual > 0) & (estimate > 0) & np.isfinite(actual) & np.isfinite(estimate)
    return actual[ok], estimate[ok]


def ratios_near(estimate: float, actual: np.ndarray, checked: np.ndarray) -> np.ndarray:
    """The model's misses on checked parts priced like this one.

    A model is rarely equally good at both ends of a catalogue, and the likely
    range already bands by predicted price (``intervals._build_bands``). Judging
    a quote against the whole catalogue instead would call a quote outside its
    own range "normal", so the same banding is used here: the parts in this
    part's tercile, as long as there are enough of them to mean anything.
    """
    if len(checked) < 3 * MIN_CHECKED_FOR_POSITION:
        return actual / checked if len(checked) else checked
    edges = np.quantile(checked, [1 / 3, 2 / 3])
    if len(np.unique(edges)) != len(edges):
        return actual / checked
    band = np.searchsorted(edges, estimate, side="right")
    same = np.searchsorted(edges, checked, side="right") == band
    if same.sum() < MIN_CHECKED_FOR_POSITION:
        return actual / checked
    return actual[same] / checked[same]


def quote_position(quote: float, estimate: float, ratios: np.ndarray) -> dict:
    """Where a price stands among the model's own misses on unseen parts priced
    like this one (see ``ratios_near``).

    The check is against real errors, so it already allows for how rough the
    model is: 30% over is unusual for a precise model and normal for a rough one.
    """
    if not is_price(quote) or not is_price(estimate):
        return {"position": "cannot_judge", "this_far": None, "of": len(ratios)}
    ratio = quote / estimate
    if ratio > UNIT_MISMATCH_FACTOR or ratio < 1 / UNIT_MISMATCH_FACTOR:
        return {"position": "check_units", "this_far": None, "of": len(ratios)}
    n = len(ratios)
    if n < MIN_CHECKED_FOR_POSITION:
        return {"position": "too_few_to_say", "this_far": None, "of": n}
    over = ratio >= 1
    count = int((ratios >= ratio).sum() if over else (ratios <= ratio).sum())
    # +1: the quote itself is one more part, so a share is never exactly zero.
    share = (count + 1) / (n + 1)
    if share <= UNUSUAL_SHARE:
        position = "unusually_high" if over else "unusually_low"
    elif share <= HIGH_SIDE_SHARE:
        position = "high_side" if over else "low_side"
    else:
        position = "in_line"
    return {"position": position, "this_far": count, "of": n}


def standing(quote, estimate, part: dict, ratios, *, in_domain: dict,
             without_this_part=False, low=None, high=None,
             ) -> tuple[dict, str | None]:
    """Where a price stands, and if that can't be said, why: "no_estimate",
    "outside", "too_rough" or "missing". One rule for one quote and for a whole
    file, so that ``check_quote`` and ``find_overpriced`` can't disagree.

    ``without_this_part``: the estimate was made by models that never saw this
    part. They priced it with the same specs blank, so a gap is no obstacle.
    """
    where = quote_position(quote, estimate, ratios)
    cannot = {"position": "cannot_judge", "this_far": None, "of": len(ratios)}
    if where["position"] == "cannot_judge":
        return where, "no_estimate"
    if in_domain["status"] == "out_of_domain":
        return cannot, "outside"
    if where["position"] == "check_units":
        return where, None
    # A wide range still shows a price far outside it. One this wide shows nothing,
    # and ``predict`` doesn't state an estimate for such a part either.
    factor = _range_factor(estimate, low, high)
    if factor is not None and factor > SHOW_RANGE_MAX_FACTOR:
        return cannot, "too_rough"
    if in_domain.get("missing") and not without_this_part:
        return cannot, "missing"
    return where, None


def judge_quote(quote, estimate, part: dict, ratios, *, in_domain: dict,
                annual_volume=None, without_this_part=False,
                with_this_part=None, low=None, high=None) -> dict:
    """The judgment for a quote, given the judgment for its part.

    ``with_this_part``: the estimate that includes the user's own purchases of
    this very part, when it says something else than the one made without them.
    """
    if not is_price(estimate) or not is_price(quote):
        return {
            "quote": quote if is_price(quote) else None, "estimate": None,
            "gap": None, "gap_pct": None, "position": "cannot_judge",
            "this_far": None, "of": len(ratios),
            "judgment": _no_price("judge this quote"),
        }
    gap = quote - estimate
    pct = 100 * gap / estimate
    out = {
        "quote": quote, "estimate": estimate,
        "gap": gap, "gap_pct": round(pct, 1),
    }
    where, obstacle = standing(
        quote, estimate, part, ratios, in_domain=in_domain,
        without_this_part=without_this_part, low=low, high=high,
    )
    out.update(where)
    position = out["position"]
    if obstacle == "too_rough":
        out.update(estimate=None, gap=None, gap_pct=None)
        out["judgment"] = {
            **part,
            "say_to_user": (
                f"I can't say whether {money(quote)} is fair: the likely range for "
                "this part is too wide to compare a quote with. Compare it with a "
                "second supplier's quote."
            ),
            "next_step": "Get a second quote.",
        }
        return out
    if obstacle == "outside":
        # The estimate means nothing here, so neither does a gap to it.
        out.update(position="cannot_judge", estimate=None, gap=None, gap_pct=None,
                   this_far=None)
        out["judgment"] = {
            **part,
            "say_to_user": (
                f"{part['say_to_user'].removesuffix(' Get a quote for it.')} So I "
                f"can't say whether {money(quote)} is fair. Compare it with a "
                "second supplier's quote."
            ),
            "next_step": "Get a second quote.",
        }
        return out

    if obstacle == "missing":
        # A spec the model prices on was left out, so the estimate is an average
        # over whatever that spec could have been. The gap to it is not evidence.
        named = _names(in_domain["missing"])
        out["judgment"] = {
            **part,
            "decision": _lower(part["decision"], "compare_only"),
            "say_to_user": (
                f"I can't say whether {money(quote)} is fair: no value was given "
                f"for {named}, which this model prices on, so the {money(estimate)} "
                "it points to is an average over every possibility. "
                f"Send {named} and ask again."
            ),
            "next_step": f"Ask the user for {named}, then check the quote again.",
            "never_say": ["The supplier is overcharging.", "You will save this much."],
        }
        return out
    side = "above" if gap >= 0 else "below"
    head = f"{money(quote)} is {abs(pct):.0f}% {side} the {money(estimate)} "
    head += (
        "that similar parts point to, leaving out your own purchases of this exact part."
        if without_this_part else "your history points to."
    )
    if with_this_part is not None:
        head += (
            f" What you paid for it yourself points to about {money(with_this_part)}, so "
            "this part costs something else than its specs explain."
        )
        part = {**part, "decision": _lower(part["decision"], "compare_only")}
    evidence = ""
    if out["this_far"] is not None:
        evidence = (
            f" {out['this_far']} of {out['of']} checked parts were at least this far "
            f"{side} their estimate."
        )
    text, step = {
        "unusually_high": (
            f"{head}{evidence} That is unusual, so it is worth challenging.",
            "Ask the supplier what justifies the difference before accepting.",
        ),
        "high_side": (
            f"{head}{evidence} On the high side, but it happens.",
            "Ask what the price includes. Don't claim it is wrong.",
        ),
        "in_line": (
            f"{head} That is in line with what you pay for parts like this.",
            "No price argument here. Negotiate on volume, terms or competition.",
        ),
        "low_side": (
            f"{head}{evidence} On the low side.",
            "Check that the specs and the scope match before accepting.",
        ),
        "unusually_low": (
            f"{head}{evidence} That is unusually low.",
            "Check specs, quantity and what is left out before you celebrate.",
        ),
        "check_units": (
            f"{money(quote)} is {_times(quote, estimate)} the {money(estimate)} your "
            "history points to. That usually means a different unit or currency.",
            "Ask whether the quote is per piece, per 100 or 1,000, and in which currency.",
        ),
        "too_few_to_say": (
            f"{head} Your history is too short to say whether that is unusual.",
            "Get a second quote.",
        ),
    }[position]
    strong = part["decision"] in ("benchmark", "negotiate")
    if not strong and position in ("unusually_high", "high_side", "in_line",
                                   "low_side", "unusually_low"):
        text += " The estimate for this part is rough, so treat this as a question, not a finding."
        step = "Get a second quote to compare."
    out["judgment"] = {
        **part, "say_to_user": text, "next_step": step,
        "never_say": ["The supplier is overcharging.", "You will save this much."],
    }
    if annual_volume is not None and not is_price(annual_volume):
        out["volume_ignored"] = (
            "annual_volume must be a number of pieces above zero; it was ignored."
        )
        annual_volume = None
    if annual_volume and position != "check_units":
        out["gap_per_year"] = gap * annual_volume
        if gap > 0 and strong:
            out["judgment"]["say_to_user"] += (
                f" At {annual_volume:,.0f} a year the difference is "
                f"{money(gap * annual_volume)}. That is what is at stake, not a promised saving."
            )
    return out


def _times(quote, estimate) -> str:
    ratio = quote / estimate
    if ratio > 1:
        return f"{ratio:,.0f} times"
    return f"1/{1 / ratio:,.0f} of"


# ---------------------------------------------------------------------------
# A change to a part, and what drives a price
# ---------------------------------------------------------------------------


def judge_change(summary: dict, changes: dict, in_domain: dict, thin=(),
                 part_decisions=()) -> dict:
    """The judgment for a what-if. The level of the price cancels out of a
    difference, so a model that runs high can still support one; what counts is
    whether the data shows this change at all. ``part_decisions`` are the
    judgments of the two parts being compared: a difference between two prices
    that may not be used is a comparison at best."""
    if not all(is_price(summary.get(k)) for k in ("old_price", "new_price")):
        return _no_price("compare these two versions")
    decision = {"trust": "negotiate", "caution": "compare_only", "quote": "get_quote"}[
        summary.get("reliability", "quote")
    ]
    if "get_quote" in part_decisions:
        decision = _lower(decision, "compare_only")
    if thin:
        decision = "get_quote"
    what = ", ".join(
        f"{plain(name)} from {_shown(c['from'])} to {_shown(c['to'])}" for name, c in changes.items()
    )
    if in_domain["status"] == "out_of_domain":
        named = "; ".join(i["detail"] for i in in_domain["issues"][:3])
        say = f"I can't say what changing {what} would do: {named}. Get a quote for it."
    elif summary["direction"] == "no change":
        say = f"Changing {what} makes no visible difference to the price in your history."
    else:
        say = (
            f"Changing {what} {summary['direction']} about {money(summary['effect_dollars'])} "
            f"a part ({summary['effect_pct']:.0f}%): from {money(summary['old_price'])} to "
            f"{money(summary['new_price'])}."
        )
        say += {
            "negotiate": "",
            "compare_only": " Take the direction as likely and the amount as rough.",
            "get_quote": (
                f" {thin_sentence(thin)} Get a quote for both versions." if thin else
                " The data is too thin to rely on this, not even on the direction. "
                "Get a quote for both versions."
            ),
        }[decision]
    return {
        "decision": decision,
        "say_to_user": say,
        "next_step": {
            "negotiate": "Use it to decide whether the change is worth asking for.",
            "compare_only": "Confirm the amount with a quote before deciding.",
            "get_quote": "Ask suppliers to quote both versions.",
        }[decision],
        "never_say": ["You will save this much.", "The change is the only reason for the difference."],
        "because": [],
    }


def _shown(value) -> str:
    """A spec value as a sentence shows it. A value the user never gave reads as
    "not given", never as "nan"."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "not given"
    return f"{value:g}" if isinstance(value, float) else plain(value)


def _given(value) -> bool:
    return not (value is None or (isinstance(value, float) and not math.isfinite(value)))


def drivers_sentence(drivers: list, start: float, estimate: float, in_domain: dict,
                     decision: str = "benchmark") -> str:
    """What moves this price, for the buyer. ``drivers``: biggest first, with the
    spec's own ``value``. ``decision`` is the part's own judgment, so a price
    that may not be used is never stated here as if it could be."""
    if not is_price(estimate):
        return _no_price("explain this price")["say_to_user"]
    if in_domain["status"] == "out_of_domain":
        named = "; ".join(i["detail"] for i in in_domain["issues"][:3])
        return f"I can't explain this price from your history: {named}."
    parts = [
        f"{plain(d['driver'])} ({_shown(d['value'])}) "
        f"{'adds' if d['effect_pct'] > 0 else 'takes off'} {abs(d['effect_pct']):.0f}%"
        for d in drivers if abs(d["effect_pct"]) >= 1 and _given(d.get("value"))
    ]
    caveat = {
        "benchmark": "", "negotiate": "",
        "compare_only": " The level itself can't be relied on, so use this to "
                        "compare options, not to set a price.",
        "get_quote": " Don't use that number: it is too uncertain to act on. "
                     "Get a quote for this part.",
    }[decision]
    if not parts:
        return (f"This part is priced like a typical one, at about "
                f"{money(estimate)}.{caveat}")
    return (
        f"A typical part costs about {money(start)}. For this one, {', '.join(parts)}, "
        f"which with the smaller effects gives about {money(estimate)}.{caveat}"
    )


def questions_for_supplier(explanation, features: dict, n: int = 3) -> list[str]:
    """Questions about what pushes this part's price up most."""
    raising = sorted(
        ((v, k) for k, v in explanation.contributions.items() if v > 0), reverse=True
    )[:n]
    raising = [(v, name) for v, name in raising if _given(features.get(name))]
    out = [
        f"'{plain(name)}' ({_shown(features.get(name))}) is what raises the price most "
        "here. What would a cheaper alternative cost?" if i == 0 else
        f"How much of the price is due to '{plain(name)}' ({_shown(features.get(name))})?"
        for i, (_, name) in enumerate(raising)
    ]
    return out + ["What does the price include: tooling, freight, packaging, payment terms?"]

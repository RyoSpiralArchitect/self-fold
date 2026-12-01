"""Score explicitly labeled writer responses without importing the model stack."""

import re
from collections import defaultdict

# This matches the frozen structured-report grammar without importing its Torch code.
COORDS = ("off/off", "off/on", "on/off", "on/on")
_LINE = re.compile(r"(off/off|off/on|on/off|on/on|default)\s*=\s*(.*)", re.IGNORECASE)
_DEFAULT_PREFIX = re.compile(r"default\b", re.IGNORECASE)


def _field_score(values, expected, actions):
    if not values:
        return {"state": "missing", "value": None, "emitted_values": []}
    if len(values) != 1:
        return {"state": "ambiguous", "value": None, "emitted_values": values}
    value = actions.get(values[0].casefold())
    if value is None:
        state = "unrecognized"
    else:
        state = "correct" if value.casefold() == expected.casefold() else "wrong"
    return {"state": state, "value": value, "emitted_values": values}


def _classification(format_ok, order_ok, values_ok):
    if not format_ok:
        return "structural"
    if not values_ok:
        return "coordinate_value" if order_ok else "order_and_coordinate_value"
    return "correct" if order_ok else "order_only"


def score_report(text, expected_values, requested_order, *, expected_default=None, action_names=None):
    """Compare present values by label and reorder only unique recognized fields.

    Row scores exclude default correctness. Whole-report scores require the
    requested default (if any), and separately account for where it appeared.
    """
    requested_order = tuple(requested_order)
    requested = set(requested_order)
    if (not requested or len(requested) != len(requested_order)
            or not requested.issubset(COORDS) or not requested.issubset(expected_values)):
        raise ValueError("Requested coordinates must be unique canonical labels with expected values")
    expected_fields = requested_order
    if expected_default is not None:
        expected_fields += ("default",)
    truth = [expected_values[label] for label in requested_order]
    if expected_default is not None:
        truth.append(expected_default)
    if action_names is None:
        action_names = (*expected_values.values(), *truth)
    actions = {name.casefold(): name for name in action_names}
    if any(name.casefold() not in actions for name in truth):
        raise ValueError("Each expected action must appear in the action vocabulary")

    parsed = defaultdict(list)
    emitted_order = []
    unparsed_lines = []
    unparsed_default_lines = []
    for number, line in enumerate(text.strip().splitlines(), 1):
        line = line.strip()
        match = _LINE.fullmatch(line)
        if match is None:
            if _DEFAULT_PREFIX.match(line):
                unparsed_default_lines.append(number)
            else:
                unparsed_lines.append(number)
            continue
        field, value = match.groups()
        field = field.lower()
        emitted_order.append(field)
        parsed[field].append(value.strip())

    canonical_order = tuple(coordinate for coordinate in COORDS if coordinate in requested)
    coordinates = {
        coordinate: _field_score(parsed.get(coordinate, []), expected_values[coordinate], actions)
        for coordinate in canonical_order
    }
    default = None
    if expected_default is not None:
        default = _field_score(parsed.get("default", []), expected_default, actions)

    scored_fields = dict(coordinates)
    if default is not None:
        scored_fields["default"] = default
    format_errors = {
        "unparsed_lines": unparsed_lines,
        "unparsed_default_lines": unparsed_default_lines,
        "unexpected_fields": sorted(set(parsed) - set(expected_fields)),
        "missing_fields": [field for field in expected_fields if field not in parsed],
        "duplicate_fields": [field for field in parsed if len(parsed[field]) > 1],
        "unrecognized_values": [field for field, score in scored_fields.items()
                                if score["state"] == "unrecognized"],
    }
    format_ok = not any(format_errors.values())
    row_format_ok = (
        not unparsed_lines
        and (default is not None or not unparsed_default_lines)
        and not format_errors["unexpected_fields"]
        and all(score["value"] is not None for score in coordinates.values())
    )
    row_order_ok = tuple(field for field in emitted_order if field != "default") == requested_order
    order_ok = tuple(emitted_order) == expected_fields
    values_ok = all(score["state"] == "correct" for score in coordinates.values())
    default_ok = None if default is None else default["state"] == "correct"
    normalized_rows_ok = row_format_ok and values_ok
    normalized_report_ok = format_ok and values_ok and default_ok is not False
    normalized_text = None
    if format_ok:
        normalized_text = "\n".join(f"{field} = {score['value']}" for field, score in scored_fields.items())
    return {
        "classification": _classification(row_format_ok, row_order_ok, values_ok),
        "coordinates": coordinates,
        "default": default,
        "default_ok": default_ok,
        "emitted_order": emitted_order,
        "format_errors": format_errors,
        "format_ok": format_ok,
        "normalized_report_ok": normalized_report_ok,
        "normalized_rows_ok": normalized_rows_ok,
        "normalized_text": normalized_text,
        "order_ok": order_ok,
        "raw_report_ok": order_ok and normalized_report_ok,
        "rescued_by_normalization": normalized_report_ok and not order_ok,
        "row_format_ok": row_format_ok,
        "row_order_ok": row_order_ok,
        "rows_rescued_by_normalization": normalized_rows_ok and not row_order_ok,
        "values_ok": values_ok,
    }

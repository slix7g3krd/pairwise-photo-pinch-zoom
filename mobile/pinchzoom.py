"""Pinch-zoom geometry engine.

The module is deliberately UI-framework agnostic: every gesture handler is a
pure function over a small state dictionary, so the same maths can be used by
the renderer, the gesture recogniser and the replay/audit helpers.

State layout
------------
``scale``      current zoom factor (>= 1 means the picture is magnified)
``tx``, ``ty`` content offset **in unscaled image pixels**.  The renderer
               translates by ``(tx * scale, ty * scale)`` and then scales the
               image around the viewport centre.  Storing the offset in image
               space is what makes a screen-space drag feel 1:1 with the
               finger: a screen delta ``dx`` becomes ``dx / scale``.
``view_w``,
``view_h``     viewport size in screen pixels (changes on rotation)
``img_w``,
``img_h``      intrinsic image size in image pixels
``min_scale``,
``max_scale``  scale limits

Coordinate convention
---------------------
The image is centred in the viewport.  A point ``q`` measured from the image
centre lands on screen at ``viewport_centre + scale * (q + (tx, ty))``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence

EPSILON = 1e-9

DEFAULT_STATE = {
    "scale": 1.0,
    "tx": 0.0,
    "ty": 0.0,
    "view_w": 360.0,
    "view_h": 640.0,
    "img_w": 360.0,
    "img_h": 640.0,
    "min_scale": 1.0,
    "max_scale": 4.0,
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _number(value, default):
    """Return a finite float, falling back to *default* for invalid input."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(number):
        return float(default)
    return number


def _clamp(value, lower, upper):
    if lower > upper:
        lower, upper = upper, lower
    return min(max(value, lower), upper)


def _as_state(source=None, **overrides):
    """Normalise any supported input into a complete, finite state dict."""

    state = dict(DEFAULT_STATE)
    if isinstance(source, Mapping):
        nested = source.get("state")
        payload = nested if isinstance(nested, Mapping) else source
        for key in state:
            if key in payload:
                state[key] = _number(payload[key], state[key])
        for key in state:
            if key in overrides:
                state[key] = _number(overrides[key], state[key])
    elif source is not None and not isinstance(source, str):
        # A bare number is convenient in tests / quick probes: it means scale.
        state["scale"] = _number(source, state["scale"])
        for key in state:
            if key in overrides:
                state[key] = _number(overrides[key], state[key])
    else:
        for key in state:
            if key in overrides:
                state[key] = _number(overrides[key], state[key])

    # Geometry must stay meaningful even when the caller supplied bad values.
    state["view_w"] = max(state["view_w"], EPSILON)
    state["view_h"] = max(state["view_h"], EPSILON)
    state["img_w"] = max(state["img_w"], EPSILON)
    state["img_h"] = max(state["img_h"], EPSILON)

    min_scale = state["min_scale"]
    max_scale = state["max_scale"]
    if min_scale < 0:
        min_scale = DEFAULT_STATE["min_scale"]
    if max_scale < min_scale:
        max_scale = max(min_scale, DEFAULT_STATE["max_scale"])
    state["min_scale"] = min_scale
    state["max_scale"] = max_scale
    return state


def _clone(state):
    return {key: float(value) for key, value in state.items()}


def _scale_limits(state):
    return state["min_scale"], state["max_scale"]


def _base_scale(source, overrides, state):
    """Read an explicit base scale from the caller, else use 1.0 (clamped)."""

    candidates = []
    if isinstance(source, Mapping):
        nested = source.get("state")
        if isinstance(nested, Mapping) and "base_scale" in nested:
            candidates.append(nested["base_scale"])
        if "base_scale" in source:
            candidates.append(source["base_scale"])
    if "base_scale" in overrides:
        candidates.append(overrides["base_scale"])
    value = _number(candidates[0], 1.0) if candidates else 1.0
    return _clamp(value, *_scale_limits(state))


def _bounds(state):
    """Return the legal content-offset box ``(x_lo, x_hi, y_lo, y_hi)``.

    When a scaled dimension is smaller than the viewport the image must stay
    centred on that axis.  Otherwise the image must cover the viewport, which
    keeps the picture from being dragged into a blank area.
    """

    scale = state["scale"]
    half_w = max(0.0, (state["img_w"] - state["view_w"] / scale) / 2.0)
    half_h = max(0.0, (state["img_h"] - state["view_h"] / scale) / 2.0)
    # A negative half means the image is smaller than the viewport: centre it.
    x_lo, x_hi = (-half_w, half_w) if half_w > 0 else (0.0, 0.0)
    y_lo, y_hi = (-half_h, half_h) if half_h > 0 else (0.0, 0.0)
    return x_lo, x_hi, y_lo, y_hi


def _clamp_translation(state):
    """Clamp ``tx``/``ty`` so no blank space is revealed."""

    x_lo, x_hi, y_lo, y_hi = _bounds(state)
    state["tx"] = _clamp(state["tx"], x_lo, x_hi)
    state["ty"] = _clamp(state["ty"], y_lo, y_hi)
    return state


def _apply_scale(state, new_scale):
    state["scale"] = _clamp(
        new_scale, *_scale_limits(state)
    )
    return state


def _screen_anchor(anchor, state):
    """Convert an anchor to coordinates relative to the viewport centre."""

    if anchor is None:
        ax, ay = state["view_w"] / 2.0, state["view_h"] / 2.0
    elif isinstance(anchor, Mapping):
        ax = _number(
            anchor.get("x", anchor.get("anchor_x", state["view_w"] / 2.0)),
            state["view_w"] / 2.0,
        )
        ay = _number(
            anchor.get("y", anchor.get("anchor_y", state["view_h"] / 2.0)),
            state["view_h"] / 2.0,
        )
    elif isinstance(anchor, Sequence) and not isinstance(anchor, (str, bytes)):
        if len(anchor) >= 2:
            ax = _number(anchor[0], state["view_w"] / 2.0)
            ay = _number(anchor[1], state["view_h"] / 2.0)
        elif len(anchor) == 1:
            ax = _number(anchor[0], state["view_w"] / 2.0)
            ay = state["view_h"] / 2.0
        else:
            ax, ay = state["view_w"] / 2.0, state["view_h"] / 2.0
    else:
        value = _number(anchor, state["view_w"] / 2.0)
        ax, ay = value, value
    return ax - state["view_w"] / 2.0, ay - state["view_h"] / 2.0


def _rubber_band(value, lower, upper, resistance):
    lower, upper = min(lower, upper), max(lower, upper)
    if value < lower:
        return lower - (lower - value) * resistance
    if value > upper:
        return upper + (value - upper) * resistance
    return value


def _settle(state):
    """Finish an elastic drag by snapping content back inside its bounds."""

    _clamp_translation(state)
    state.pop("settle_tx", None)
    state.pop("settle_ty", None)
    state["bouncing"] = False
    return state


def _apply_pan(state, dx, dy):
    """Apply a screen-space drag delta, converted to image space."""

    image_dx, image_dy = pzm_pan_convert(dx, dy, state["scale"])
    state["tx"] += image_dx
    state["ty"] += image_dy
    return state


def _transform(state):
    scale = state["scale"]
    return (
        f"translate({state['tx'] * scale:.6f}px, "
        f"{state['ty'] * scale:.6f}px) scale({scale:.6f})"
    )


# ---------------------------------------------------------------------------
# core gesture functions
# ---------------------------------------------------------------------------

def pzm_scale_keep(scale=1.0, min_scale=None, max_scale=None):
    """Keep the scale reached at the end of a pinch instead of snapping back.

    With a state mapping the translation is also kept, but clamped to the new
    bounding box so zooming out cannot expose blank margins.  With a bare
    number the clamped scale is returned.
    """

    if isinstance(scale, Mapping):
        state = _as_state(scale)
        if min_scale is not None:
            state["min_scale"] = max(0.0, _number(min_scale, state["min_scale"]))
        if max_scale is not None:
            state["max_scale"] = _number(max_scale, state["max_scale"])
        if state["max_scale"] < state["min_scale"]:
            state["max_scale"] = state["min_scale"]
        state["scale"] = _clamp(state["scale"], *_scale_limits(state))
        return _clamp_translation(state)

    lower = _number(min_scale, DEFAULT_STATE["min_scale"])
    upper = _number(max_scale, max(lower, DEFAULT_STATE["max_scale"]))
    if lower < 0:
        lower = DEFAULT_STATE["min_scale"]
    if upper < lower:
        upper = lower
    return _clamp(_number(scale, 1.0), lower, upper)


def pzm_pan_convert(dx=1.0, dy=0.0, scale=1.0):
    """Convert a screen-space drag delta to the image-space offset delta.

    The renderer multiplies ``tx``/``ty`` by ``scale``; therefore the gesture
    handler must divide the finger travel by ``scale``.  Without this a drag
    at 2x moves the picture twice as fast as the finger.
    """

    scale = _number(scale, 1.0)
    if scale <= EPSILON:
        scale = 1.0
    return (_number(dx, 0.0) / scale, _number(dy, 0.0) / scale)


def pzm_switch_reset(state=None, **overrides):
    """Reset zoom and position when the user swipes to another photo.

    The new picture must not inherit the previous picture's zoom factor or
    centre.  Viewport/image geometry is preserved (or updated through
    *overrides*), while scale returns to its base and the content is centred.
    """

    result = _as_state(state, **overrides)
    result["scale"] = _base_scale(state, overrides, result)
    result["tx"] = 0.0
    result["ty"] = 0.0
    return _settle(result)


def pzm_doubletap_center(state=None, anchor=None, target_scale=None, **overrides):
    """Zoom on a double tap while keeping the tapped point under the finger.

    The content offset that keeps anchor ``A`` (relative to viewport centre)
    fixed when going from ``s0`` to ``s1`` is::

        t1 = t0 + A * (1 / s1 - 1 / s0)

    Afterwards the offset is clamped to the image bounds so a second quick
    double tap can never leave the picture sitting in a blank area.
    """

    if isinstance(state, Mapping):
        result = _as_state(state, **overrides)
    elif isinstance(state, (int, float)) and target_scale is None:
        # Convenient scalar form: the argument is the desired target scale.
        result = _as_state(None, **overrides)
        target_scale = state
    else:
        result = _as_state(state, **overrides)

    old_scale = result["scale"]
    if target_scale is None:
        new_scale = old_scale * 2.0
    else:
        new_scale = _number(target_scale, old_scale)
    _apply_scale(result, new_scale)
    new_scale = result["scale"]

    ax, ay = _screen_anchor(anchor, result)
    if old_scale <= EPSILON:
        old_scale = 1.0
    result["tx"] += ax * (1.0 / new_scale - 1.0 / old_scale)
    result["ty"] += ay * (1.0 / new_scale - 1.0 / old_scale)
    return _clamp_translation(result)


def pzm_rotate_clamp(state=None, view_w=None, view_h=None, **overrides):
    """Recompute bounds after a rotation and pull the image back in.

    Without a viewport size the current dimensions are swapped (portrait ->
    landscape).  Offsets that were legal before rotation but outside the new
    bounds are clamped, so the picture is never cropped into an unreachable
    position.
    """

    result = _as_state(state, **overrides)
    if view_w is None and view_h is None:
        old_w, old_h = result["view_w"], result["view_h"]
        result["view_w"], result["view_h"] = old_h, old_w
    else:
        if view_w is not None:
            result["view_w"] = max(_number(view_w, result["view_w"]), EPSILON)
        if view_h is not None:
            result["view_h"] = max(_number(view_h, result["view_h"]), EPSILON)
        result["view_w"] = max(result["view_w"], EPSILON)
        result["view_h"] = max(result["view_h"], EPSILON)
    return _clamp_translation(result)


def pzm_edge_bounce(state=1.0, lower=None, upper=None, resistance=0.3, **overrides):
    """Rubber-band an offset at the image boundary.

    For a state mapping the damped content offsets are written to ``tx`` and
    ``ty``; ``settle_tx``/``settle_ty`` hold the position the release animation
    must spring back to.  For a bare number the damped number is returned.
    """

    resistance = _clamp(_number(resistance, 0.3), 0.0, 1.0)

    if isinstance(state, Mapping):
        result = _as_state(state, **overrides)
        x_lo, x_hi, y_lo, y_hi = _bounds(result)
        raw_x = result["tx"]
        raw_y = result["ty"]
        result["tx"] = _rubber_band(raw_x, x_lo, x_hi, resistance)
        result["ty"] = _rubber_band(raw_y, y_lo, y_hi, resistance)
        result["settle_tx"] = _clamp(raw_x, x_lo, x_hi)
        result["settle_ty"] = _clamp(raw_y, y_lo, y_hi)
        result["bouncing"] = bool(
            not math.isclose(result["tx"], result["settle_tx"])
            or not math.isclose(result["ty"], result["settle_ty"])
        )
        return result

    value = _number(state, 0.0)
    lo = _number(lower, 0.0) if lower is not None else 0.0
    hi = _number(upper, 1.0) if upper is not None else 1.0
    return _rubber_band(value, lo, hi, resistance)


# ---------------------------------------------------------------------------
# lifecycle / rendering helpers
# ---------------------------------------------------------------------------

def load_pinchzoom(source=None, **overrides):
    """Create a normalised zoom state from config, a JSON string or a state."""

    payload = source
    if isinstance(source, str):
        try:
            parsed = json.loads(source)
            payload = parsed if isinstance(parsed, Mapping) else None
        except (TypeError, ValueError):
            payload = None
    return _as_state(payload, **overrides)


def build_pinchzoom(source=None, **overrides):
    """Build the render model (state plus derived bounds and transform)."""

    state = load_pinchzoom(source, **overrides)
    x_lo, x_hi, y_lo, y_hi = _bounds(state)
    model = _clone(state)
    model["bounds"] = {
        "x": [x_lo, x_hi],
        "y": [y_lo, y_hi],
        "can_pan_x": x_hi > x_lo,
        "can_pan_y": y_hi > y_lo,
    }
    model["transform"] = _transform(state)
    return model


def render_pinchzoom(source=None, **overrides):
    """Return a framework-neutral draw description for the current state."""

    if isinstance(source, Mapping) and "transform" in source and "bounds" in source:
        state = _as_state(source.get("state", source))
    else:
        state = _as_state(source, **overrides)

    scale = state["scale"]
    screen_w = state["img_w"] * scale
    screen_h = state["img_h"] * scale
    left = state["view_w"] / 2.0 - screen_w / 2.0 + state["tx"] * scale
    top = state["view_h"] / 2.0 - screen_h / 2.0 + state["ty"] * scale
    return {
        "transform": _transform(state),
        "transform_origin": "center",
        "scale": scale,
        "viewport": {"w": state["view_w"], "h": state["view_h"]},
        "image_rect": {
            "x": left,
            "y": top,
            "w": screen_w,
            "h": screen_h,
        },
        "blank": left > EPSILON
        or top > EPSILON
        or left + screen_w < state["view_w"] - EPSILON
        or top + screen_h < state["view_h"] - EPSILON,
    }


def validate_pinchzoom(source=None, **overrides):
    """Return a list of invariant violations (an empty list means valid)."""

    state = _as_state(source, **overrides)
    issues = []
    if not (state["min_scale"] <= state["scale"] <= state["max_scale"]):
        issues.append("scale outside limits")
    if state["min_scale"] < 0:
        issues.append("negative min_scale")
    if state["view_w"] <= 0 or state["view_h"] <= 0:
        issues.append("invalid viewport")
    if state["img_w"] <= 0 or state["img_h"] <= 0:
        issues.append("invalid image size")

    x_lo, x_hi, y_lo, y_hi = _bounds(state)
    tolerance = 1e-6
    if not (x_lo - tolerance <= state["tx"] <= x_hi + tolerance):
        issues.append("tx outside bounds")
    if not (y_lo - tolerance <= state["ty"] <= y_hi + tolerance):
        issues.append("ty outside bounds")
    return issues


def metrics_pinchzoom(source=None, **overrides):
    """Collect numeric measurements useful for diagnostics."""

    state = _as_state(source, **overrides)
    x_lo, x_hi, y_lo, y_hi = _bounds(state)
    screen_w = state["img_w"] * state["scale"]
    screen_h = state["img_h"] * state["scale"]
    return {
        "scale": state["scale"],
        "zoom_levels": math.log(state["scale"], 2.0) if state["scale"] > 0 else 0.0,
        "viewport": {"w": state["view_w"], "h": state["view_h"]},
        "image": {"w": state["img_w"], "h": state["img_h"]},
        "screen_size": {"w": screen_w, "h": screen_h},
        "offset": {"x": state["tx"], "y": state["ty"]},
        "bounds": {"x": [x_lo, x_hi], "y": [y_lo, y_hi]},
        "coverage": {
            "x": min(1.0, screen_w / state["view_w"]),
            "y": min(1.0, screen_h / state["view_h"]),
        },
        "can_pan": {"x": x_hi > x_lo, "y": y_hi > y_lo},
    }


def audit_pinchzoom(source=None, **overrides):
    """Validate and summarise a state or an event stream."""

    state = replay_pinchzoom(source, **overrides)
    issues = validate_pinchzoom(state)
    return {
        "ok": not issues,
        "issues": issues,
        "state": state,
        "metrics": metrics_pinchzoom(state),
    }


def fallback_pinchzoom(source=None, **overrides):
    """Return the safe, fully reset state used when recovery is required."""

    result = _as_state(source, **overrides)
    result["scale"] = _base_scale(source, overrides, result)
    result["tx"] = 0.0
    result["ty"] = 0.0
    result["recovered"] = True
    return _settle(result)


def determinism_pinchzoom(source=None, **overrides):
    """Return a canonical, stable fingerprint (and state) for comparisons."""

    state = _as_state(source, **overrides)
    canonical = json.dumps(state, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    result = _clone(state)
    result["fingerprint"] = digest
    result["canonical"] = canonical
    return result


def replay_pinchzoom(events=None, **overrides):
    """Replay a gesture event stream into a final zoom state.

    Supported event types: ``pinch``/``scale`` (end of a pinch), ``pan``/``drag``,
    ``release``/``end``, ``doubletap``/``double_tap``, ``rotate`` and
    ``switch``/``reset``.  Unknown events are ignored.
    """

    base = None
    event_list = events
    if isinstance(events, Mapping):
        if "events" not in events:
            # A plain state mapping: nothing to replay.
            return _as_state(events, **overrides)
        base = events.get("state")
        candidate = events.get("events")
        event_list = candidate if isinstance(candidate, Sequence) else []
    if not isinstance(event_list, Sequence) or isinstance(event_list, (str, bytes)):
        return _as_state(base if base is not None else events, **overrides)

    state = _as_state(base, **overrides)
    applied = 0
    for event in event_list:
        if not isinstance(event, Mapping):
            continue
        kind = str(event.get("type", event.get("kind", ""))).lower()
        applied += 1

        if kind in ("pinch", "pinch_end", "scale", "scale_end"):
            factor = event.get("factor")
            if factor is not None:
                state = pzm_scale_keep(
                    {**state, "scale": state["scale"] * _number(factor, 1.0)}
                )
            elif "scale" in event:
                state = pzm_scale_keep({**state, "scale": event["scale"]})
            else:
                state = pzm_scale_keep(state)
        elif kind in ("pan", "drag", "move"):
            _apply_pan(
                state,
                _number(event.get("dx", 0.0), 0.0),
                _number(event.get("dy", 0.0), 0.0),
            )
            state = pzm_edge_bounce(state)
        elif kind in ("release", "end", "settle"):
            state = _settle(state)
        elif kind in ("doubletap", "double_tap", "doubleclick"):
            anchor = event.get("anchor")
            if anchor is None and "x" in event:
                anchor = (event.get("x"), event.get("y"))
            state = pzm_doubletap_center(
                state, anchor, event.get("target_scale")
            )
        elif kind == "rotate":
            state = pzm_rotate_clamp(
                state,
                event.get("view_w"),
                event.get("view_h"),
            )
        elif kind in ("switch", "reset", "image"):
            overrides = {}
            for key in ("img_w", "img_h", "view_w", "view_h"):
                if key in event:
                    overrides[key] = event[key]
            state = pzm_switch_reset(state, **overrides)

    state["events_applied"] = applied
    return state

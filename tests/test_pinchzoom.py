import pytest
import mobile.pinchzoom as mod

CASES = [
    ("pzm_scale_keep", (1,)),
    ("pzm_pan_convert", (1,)),
    ("pzm_switch_reset", (1,)),
    ("pzm_doubletap_center", (1,)),
    ("pzm_rotate_clamp", (1,)),
    ("pzm_edge_bounce", (1,)),
    ("load_pinchzoom", (1,)),
    ("build_pinchzoom", (1,)),
    ("render_pinchzoom", (1,)),
    ("validate_pinchzoom", (1,)),
    ("metrics_pinchzoom", (1,)),
    ("audit_pinchzoom", (1,)),
    ("fallback_pinchzoom", (1,)),
    ("determinism_pinchzoom", (1,)),
    ("replay_pinchzoom", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None

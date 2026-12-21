"""Phase 2 Track A + Track B opt-in integration & MTP inertness regression tests."""

import inspect
import mlx.core as mx

from omlx.patches.mistral_large5._m1max_mtp_pipeline import are_procs_inert
from omlx.patches.mistral_large5._m1max_thinking_efficiency import (
    NEMOCHONK_THINK_END_ID,
    NEMOCHONK_THINK_START_ID,
    ThinkingEfficiencyConfig,
    ThinkingEfficiencyProcessor,
)
from omlx.patches.mistral_large5._m1max_wide_residual_steering import (
    SteeringGateSchedule,
    SteeringVectorBundle,
    WideResidualSteeringController,
)
from omlx.scheduler import Scheduler
from omlx.speculative.processing_sampler import supports_vlm_mtp_processing


def test_track_a_mtp_inertness_and_vlm_mtp_protocol() -> None:
    for profile in ("loop_guard", "loop_guard_cap", "balanced", "swift_cap"):
        cfg = ThinkingEfficiencyConfig.from_profile(profile, max_tokens=2048, start_in_thinking=False)
        assert cfg is not None
        proc = ThinkingEfficiencyProcessor(cfg)
        assert supports_vlm_mtp_processing(proc) is True
        # Before [THINK]: inert for M=5 verify window
        assert are_procs_inert([proc], positions=5) is True
        # Call 0 = prompt (tokens 1, 2); Call 1 = generated [THINK]
        proc([1, 2], None)
        proc([1, 2, NEMOCHONK_THINK_START_ID], None)
        assert proc._in_thinking is True
        assert are_procs_inert([proc], positions=5) is True
        # Exit [/THINK]: 100% inert on all post-[/THINK] answer tokens
        proc([1, 2, NEMOCHONK_THINK_START_ID, 500, NEMOCHONK_THINK_END_ID], None)
        assert proc._done is True and proc._in_thinking is False
        assert are_procs_inert([proc], positions=5) is True


def test_scheduler_bracket_think_and_env_hook_present() -> None:
    src = inspect.getsource(Scheduler._build_sampler_and_processors)
    assert "_is_bracket_think" in src
    assert "OMLX_M1MAX_THINKING_EFFICIENCY" in src
    assert "ThinkingEfficiencyProcessor" in src


def test_track_b_steering_zero_drift_outside_think_and_active_inside() -> None:
    vecs = {
        22: mx.ones((3, 64), dtype=mx.bfloat16) * 0.5,
        27: mx.ones((3, 64), dtype=mx.bfloat16) * 0.5,
        32: mx.ones((3, 64), dtype=mx.bfloat16) * 0.5,
    }
    bundle = SteeringVectorBundle(vecs)
    ctrl = WideResidualSteeringController(
        bundle,
        SteeringGateSchedule(base_alpha=0.65, ramp_start_tokens=10, ramp_end_tokens=50),
        enabled=True,
    )
    # Prefill or outside [THINK]: strictly 0.0 alpha (0.00e+00 drift)
    assert ctrl.current_alpha(seq_len=64) == 0.0
    assert ctrl.current_alpha(seq_len=1) == 0.0
    # Inside [THINK] past ramp_start: non-zero alpha on decode seq_len <= 6, still 0.0 on prefill
    ctrl.set_state(in_thinking=True, thinking_tokens=50, loop_pressure=0.0)
    assert ctrl.current_alpha(seq_len=64) == 0.0
    assert ctrl.current_alpha(seq_len=4) > 0.6
    delta = ctrl.delta_for_layer(22, seq_len=4, dtype=mx.bfloat16)
    assert tuple(delta.shape) == (1, 1, 3, 64)
    assert float(mx.max(mx.abs(delta.astype(mx.float32))).item()) > 0.2


def test_unclipped_guard_profile_budgets():
    from omlx.patches.mistral_large5._m1max_thinking_efficiency import ThinkingEfficiencyConfig

    c8k = ThinkingEfficiencyConfig.from_profile("unclipped_guard", max_tokens=8192)
    assert c8k is not None
    assert c8k.soft_budget == 5324 and c8k.hard_budget == 6656
    assert c8k.enable_anti_rut and c8k.anti_rut_ngram == 8 and c8k.anti_rut_penalty == 12.0
    assert c8k.enable_loop_guard and c8k.short_ngram == 16 and c8k.long_ngram == 24

    c4k = ThinkingEfficiencyConfig.from_profile("unclipped_guard", max_tokens=4096)
    assert c4k.soft_budget == 2352 and c4k.hard_budget == 2560

    c2k = ThinkingEfficiencyConfig.from_profile("unclipped_guard", max_tokens=2048)
    assert c2k.soft_budget == 560 and c2k.hard_budget == 768

    cnone = ThinkingEfficiencyConfig.from_profile("unclipped_guard", max_tokens=None)
    assert cnone.soft_budget == 5324 and cnone.hard_budget == 6656


def test_track_c_swift_lora_install_gating_and_batch_sync(tmp_path):
    import types
    import mlx.core as mx
    import mlx.nn as nn
    from omlx.patches.mistral_large5._m1max_swift_lora import (
        SwiftLoRAConfig,
        SwiftLoRAUpperPack,
        install_swift_lora_on_model,
    )
    from omlx.patches.mlx_lm_mtp.batch_generator import (
        _get_swift_lora_controller,
        _sync_steering_from_batch,
    )

    class _FakeShared(nn.Module):
        def __init__(self, d, h):
            super().__init__()
            self.w1 = nn.Linear(d, h, bias=False)
            self.w2 = nn.Linear(h, d, bias=False)
        def __call__(self, x):
            return self.w2(mx.maximum(self.w1(x), 0.0))

    class _FakeMoE(nn.Module):
        def __init__(self, d, h):
            super().__init__()
            self.shared_experts = _FakeShared(d, h)
        def __call__(self, x):
            return self.shared_experts(x)

    class _FakeLayer(nn.Module):
        def __init__(self, mlp):
            super().__init__()
            self.mlp = mlp

    class _FakeTrunk(nn.Module):
        def __init__(self):
            super().__init__()
            # Layer 0: MoE, Layer 1: None, Layer 2: Dense FFN (mirrors L32..L39 layout!)
            self.layers = [
                _FakeLayer(_FakeMoE(16, 24)),
                _FakeLayer(None),
                _FakeLayer(_FakeShared(16, 32)),
            ]

    trunk = _FakeTrunk()
    x = mx.random.normal((1, 2, 16)).astype(mx.bfloat16)
    mx.eval(trunk.parameters(), x)
    base_y0 = trunk.layers[0].mlp(x)
    base_y2 = trunk.layers[2].mlp(x)
    base_w0 = mx.array(trunk.layers[0].mlp.shared_experts.w2.weight)
    base_w2 = mx.array(trunk.layers[2].mlp.w2.weight)
    mx.eval(base_y0, base_y2, base_w0, base_w2)

    cfg = SwiftLoRAConfig(
        layers=(0, 1, 2),
        hidden_size=16,
        shared_intermediate_size=24,
        rank=4,
        readout_rank=4,
        lora_alpha=4.0,
        readout_alpha=4.0,
        default_scale=1.0,
        think_only=True,
        max_decode_seq_len=6,
    )
    pack = SwiftLoRAUpperPack(cfg, dtype=mx.bfloat16)
    # Give non-zero lora_b so active output measurably differs from base
    for lid in ("0", "2"):
        pack.shared_in[lid].lora_b = mx.ones_like(pack.shared_in[lid].lora_b) * mx.array(0.25, dtype=mx.bfloat16)
    pack.shared_w2["0"].lora_b = mx.ones_like(pack.shared_w2["0"].lora_b) * mx.array(0.25, dtype=mx.bfloat16)
    pack.readout.lora_b = mx.ones_like(pack.readout.lora_b) * mx.array(0.25, dtype=mx.bfloat16)
    mx.eval(pack.parameters())
    pack.save(tmp_path / "swift_lora")

    ctrl = install_swift_lora_on_model(trunk, tmp_path / "swift_lora", scale=1.0, think_only=True)
    assert _get_swift_lora_controller(trunk) is ctrl

    # Outside [THINK]: exact 0.00e+00 bit-identical output on MoE, Dense, and Readout
    ctrl.set_state(in_thinking=False, thinking_tokens=0)
    assert float(mx.max(mx.abs(trunk.layers[0].mlp(x) - base_y0)).item()) == 0.0
    assert float(mx.max(mx.abs(trunk.layers[2].mlp(x) - base_y2)).item()) == 0.0
    assert float(mx.max(mx.abs(ctrl.apply_readout(x) - x)).item()) == 0.0

    # Prefill (seq_len=16 > max_decode_seq_len=6): exact 0.00e+00 even if in_thinking=True
    ctrl.set_state(in_thinking=True, thinking_tokens=10)
    x_pf = mx.random.normal((1, 16, 16)).astype(mx.bfloat16)
    assert not ctrl.is_active(seq_len=16)
    assert float(mx.max(mx.abs(ctrl.apply_readout(x_pf) - x_pf)).item()) == 0.0

    # Inside [THINK] decode (seq_len=2): active on MoE, Dense, and Readout!
    assert ctrl.is_active(seq_len=2)
    assert float(mx.max(mx.abs(trunk.layers[0].mlp(x) - base_y0)).item()) > 0.0
    assert float(mx.max(mx.abs(trunk.layers[2].mlp(x) - base_y2)).item()) > 0.0
    assert float(mx.max(mx.abs(ctrl.apply_readout(x) - x)).item()) > 0.0

    # Batch sync derives [THINK]=34 / [/THINK]=35 cleanly
    gb = types.SimpleNamespace(model=trunk, tokens=[[100, 34, 55, 66]], _num_tokens=[3])
    _sync_steering_from_batch(gb, procs=None)
    assert ctrl._in_thinking is True and ctrl._thinking_tokens == 2
    gb2 = types.SimpleNamespace(model=trunk, tokens=[[100, 34, 55, 35, 77]], _num_tokens=[4])
    _sync_steering_from_batch(gb2, procs=None)
    assert ctrl._in_thinking is False

    # Uninstall restores exact base weights with 0.00e+00 mutation
    ctrl.uninstall()
    assert float(mx.max(mx.abs(trunk.layers[0].mlp.shared_experts.w2.weight - base_w0)).item()) == 0.0
    assert float(mx.max(mx.abs(trunk.layers[2].mlp.w2.weight - base_w2)).item()) == 0.0


def test_anti_rut_only_profile_zero_clipping():
    from omlx.patches.mistral_large5._m1max_thinking_efficiency import ThinkingEfficiencyConfig

    cfg = ThinkingEfficiencyConfig.from_profile("anti_rut_only", max_tokens=8192)
    assert cfg is not None
    assert cfg.enable_anti_rut and cfg.anti_rut_ngram == 8 and cfg.anti_rut_penalty == 12.0
    assert cfg.enable_loop_guard is False
    assert cfg.enable_reflection_decay is False
    assert cfg.enable_confidence_exit is False
    assert cfg.soft_budget is None and cfg.hard_budget is None

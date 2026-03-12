"""Tests for engine/cost_model.py — slippage, commission, and PnL computation."""

import pytest
from datetime import datetime, time

from engine.types import Bar, OrderSide, MES_TICK_SIZE, MES_POINT_VALUE, MES_COMMISSION_PER_SIDE
from engine.cost_model import (
    compute_slippage_ticks, apply_slippage, compute_commission, compute_pnl,
    BASE_SLIPPAGE_TICKS, LOW_VOLUME_THRESHOLD, LOW_VOLUME_PENALTY_TICKS,
    OPEN_MULTIPLIER, CLOSE_MULTIPLIER,
)


class TestComputeSlippageTicks:
    def test_base_slippage_normal_bar(self, sample_bar):
        """Normal mid-day bar with sufficient volume should get base + low_volume or just base."""
        ticks = compute_slippage_ticks(sample_bar, 1)
        assert ticks >= BASE_SLIPPAGE_TICKS

    def test_base_slippage_minimum(self, sample_bar):
        """With 1 contract on a liquid bar, should be close to base slippage."""
        ticks = compute_slippage_ticks(sample_bar, 1)
        # 1 contract / 1500 volume = 0.067% < 1% threshold, no volume impact
        # bar_count=200 >= 50, no low-volume penalty
        # mid-day, no time-of-day multiplier
        assert ticks == float(BASE_SLIPPAGE_TICKS)

    def test_volume_impact_large_order(self, sample_bar):
        """Large order relative to bar volume should add extra slippage."""
        ticks_small = compute_slippage_ticks(sample_bar, 1)
        ticks_large = compute_slippage_ticks(sample_bar, 100)
        assert ticks_large > ticks_small

    def test_zero_volume_penalty(self, zero_volume_bar):
        """Zero-volume bars should get the +3.0 tick penalty."""
        ticks = compute_slippage_ticks(zero_volume_bar, 1)
        # base(1) + zero_vol(3) + low_volume(1) = 5.0
        assert ticks >= 4.0

    def test_low_volume_penalty(self, low_volume_bar):
        """Bars with bar_count < 50 get extra penalty."""
        ticks = compute_slippage_ticks(low_volume_bar, 1)
        assert ticks >= BASE_SLIPPAGE_TICKS + LOW_VOLUME_PENALTY_TICKS

    def test_opening_multiplier(self, opening_bar):
        """9:30 bar should have 1.5x slippage multiplier."""
        ticks = compute_slippage_ticks(opening_bar, 1)
        # base(1) * 1.5 = 1.5 at minimum
        assert ticks >= BASE_SLIPPAGE_TICKS * OPEN_MULTIPLIER

    def test_closing_multiplier(self, closing_bar):
        """15:55 bar should have 1.3x slippage multiplier."""
        ticks = compute_slippage_ticks(closing_bar, 1)
        assert ticks >= BASE_SLIPPAGE_TICKS * CLOSE_MULTIPLIER

    def test_slippage_always_non_negative(self, sample_bar):
        """Slippage should never be negative."""
        for qty in [1, 5, 10, 50, 100]:
            ticks = compute_slippage_ticks(sample_bar, qty)
            assert ticks >= 0


class TestApplySlippage:
    def test_buy_slips_up(self):
        """BUY orders should slip upward (pay more)."""
        result = apply_slippage(5700.00, OrderSide.BUY, 1.0)
        assert result == 5700.25  # 1 tick = 0.25 points

    def test_sell_slips_down(self):
        """SELL orders should slip downward (receive less)."""
        result = apply_slippage(5700.00, OrderSide.SELL, 1.0)
        assert result == 5699.75

    def test_zero_slippage(self):
        """Zero slippage should return the same price."""
        result = apply_slippage(5700.00, OrderSide.BUY, 0.0)
        assert result == 5700.00

    def test_result_tick_aligned(self):
        """Result should always be on a tick boundary."""
        result = apply_slippage(5700.00, OrderSide.BUY, 1.5)
        remainder = result / MES_TICK_SIZE
        assert abs(remainder - round(remainder)) < 0.001

    def test_multi_tick_slippage(self):
        """Multiple ticks of slippage."""
        result = apply_slippage(5700.00, OrderSide.BUY, 4.0)
        assert result == 5701.00  # 4 * 0.25 = 1.0


class TestComputeCommission:
    def test_single_contract(self):
        assert compute_commission(1) == MES_COMMISSION_PER_SIDE

    def test_multiple_contracts(self):
        assert compute_commission(5) == MES_COMMISSION_PER_SIDE * 5

    def test_zero_contracts(self):
        assert compute_commission(0) == 0.0


class TestComputePnl:
    def test_long_winning_trade(self):
        """Long entry below exit = positive PnL."""
        pnl = compute_pnl(5700.00, 5705.00, 1, OrderSide.BUY)
        assert pnl == pytest.approx(25.0)  # 5 points * $5/point * 1 contract

    def test_long_losing_trade(self):
        """Long entry above exit = negative PnL."""
        pnl = compute_pnl(5705.00, 5700.00, 1, OrderSide.BUY)
        assert pnl == pytest.approx(-25.0)

    def test_short_winning_trade(self):
        """Short entry above exit = positive PnL."""
        pnl = compute_pnl(5705.00, 5700.00, 1, OrderSide.SELL)
        assert pnl == pytest.approx(25.0)

    def test_short_losing_trade(self):
        """Short entry below exit = negative PnL."""
        pnl = compute_pnl(5700.00, 5705.00, 1, OrderSide.SELL)
        assert pnl == pytest.approx(-25.0)

    def test_multiple_contracts(self):
        """PnL scales linearly with contract count."""
        pnl = compute_pnl(5700.00, 5705.00, 3, OrderSide.BUY)
        assert pnl == pytest.approx(75.0)  # 5 * 5 * 3

    def test_zero_movement(self):
        """Same entry and exit = zero PnL."""
        pnl = compute_pnl(5700.00, 5700.00, 1, OrderSide.BUY)
        assert pnl == pytest.approx(0.0)

    def test_one_tick_movement(self):
        """One tick of movement = $1.25 per contract for MES."""
        pnl = compute_pnl(5700.00, 5700.25, 1, OrderSide.BUY)
        assert pnl == pytest.approx(1.25)

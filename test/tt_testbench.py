"""
tt_testbench.py — cocotb driver + reference model for tt_um_koderchina_convCore
==============================================================================

Protocol driver and golden model only. The @cocotb.test() entry points live in
test.py, which is what COCOTB_TEST_MODULES names; this module is imported by it.

Every `dut` below is the tb.v wrapper (TOPLEVEL = tb), not the design itself, so
`dut.ui_in` / `dut.uio_out` / ... are tb's own regs and wires. tb.v deliberately
mirrors the tt_um_* port names, which is why the driver needs no adaptation.

Drives the design as a 4-wire SPI mode-0 master:

  ui_in[0]     SCK    shift clock, bit-banged from clk (SCK_HALF cycles/half)
  ui_in[1]     CS     session enable, active HIGH
  ui_in[2]     MOSI   serial data in
  uio_out[0]   MISO   serial data out, valid while uio_oe[0] is high

A session is CS-active. Its FIRST byte is a command — 0x01 PROG, 0x02 STREAM,
0x03 RESET — and every byte the design returns is a status byte:

  bit 7 OVAL   bits[3:0] carry a pooled value
  bit 6 RDY    the NEXT transfer may carry a data byte
  bit 5 DONE   frame complete, all pooled values delivered
  bit 4 ERR    unknown command

RDY is credit, not a level: what you receive during a transfer authorises the
transfer AFTER it, because the design latched that byte before the current one
started. Send filler (0x00) whenever RDY is low — it is discarded on-chip. A
host that ignores RDY silently loses bytes, since filler and pixel bytes are
indistinguishable on the wire.

ONE OUTPUT CHANNEL PER PASS
---------------------------
An output channel is an independent full convolution over all input channels,
so the chip computes exactly one of them per pass. The HOST owns the
output-channel loop: reprogram the weights and bias, re-stream the whole input
image, collect that channel's pooled feature map, repeat. Stacking the maps is
off-chip work. test_top_multi_output_channel_passes below is the end-to-end
proof of that protocol.

PROGRAM image (nibble addresses, written in order from 0 — the address never
crosses the pins, the DUT counts internally):

  nibble  0.. 19   config  H_IN, W_IN, IN_CHANNELS, PAD_W, PAD_H
                           4 nibbles each, little-endian
  nibble 20..      weights addr = 20 + ic*9 + kw*3 + tap
  nibble ..        bias    a single register

Region boundaries come from the compile-time MAX_* envelope, not the
programmed channel count, so the image is always TOTAL_REGS nibbles and unused
channel slots are simply written with don't-care values. TOTAL_REGS is ODD, so
the final byte carries one real nibble plus a don't-care one; the DUT gates
that extra nibble off because prog_addr has already reached TOTAL_REGS.

STREAM order is column-major, input-channel in the middle, row innermost:

  for col: for ic: for row in 0,2,..H_IN-2:
      byte = {pix[row+1][ic][col], pix[row][ic][col]}

Output is produced WHILE input is still arriving, and SPI is full duplex, so
there is no separate drain phase and no background monitor: the same transfers
that carry pixels carry the pooled values back. The design counts the frame's
bytes itself, so the host just keeps clocking until DONE.
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ReadOnly, Timer
import os
import random

STEP = Timer(1, units="step")

# Clock period in ns. RTL sim is zero-delay, so 10ns is plenty. The gate-level
# netlist is compiled with `UNIT_DELAY #1 -- 1ns per CELL, not real cell timing
# -- and its deepest combinational paths run tens of cells, so it needs a period
# longer than that depth or logic is sampled before it settles. This is a
# simulation artifact only: STA signs the design off at CLOCK_PERIOD=1000ns with
# ~598ns of setup slack.
CLK_PERIOD_NS = int(os.environ.get("CLK_PERIOD_NS", "10"))

# How long after a clock edge the DUT's outputs are sampled.
#
# ReadOnly() runs once delta-cycle activity has settled -- but inertial (#N)
# delays advance simulation TIME, so they have NOT elapsed at that point. At RTL
# that distinction is invisible, because combinational logic resolves in deltas.
# In a gate-level netlist compiled with `UNIT_DELAY every cell costs 1ns, so the
# path from a flop to a pin resolves at edge+Nns and a sample taken at edge+0
# returns the PREVIOUS cycle's value. The whole ready/valid handshake then runs
# one cycle out of phase: bytes get injected a cycle early and drained bytes go
# missing.
#
# That failure is independent of the clock period (the sample point is pinned to
# the edge, not to the end of the cycle), which is why slowing the clock from
# 10ns to 2000ns produced byte-identical wrong results. Waiting most of a cycle
# before sampling is what actually fixes it, and costs nothing at RTL.
#
# The window must exceed the deepest flop-to-pin combinational delay -- one ns
# per cell under `UNIT_DELAY -- so gate-level runs also need a clock period long
# enough to contain it. See GL_CLK_PERIOD_NS in the Makefile.
SETTLE = Timer(max(1, CLK_PERIOD_NS * 4 // 5), units="ns")

# ---- Compile-time envelope (must match the Makefile's MAX_* values) ---------
DATA_WIDTH      = 4
K               = 3
MAX_IN_CHANNELS = 4

CFG_NIBBLES = 20
BIAS_ADDR   = CFG_NIBBLES + MAX_IN_CHANNELS * K * K
TOTAL_REGS  = BIAS_ADDR + 1

# ---- Runtime geometry for these tests --------------------------------------
H_IN        = 8      # MUST be even — a pin byte carries two rows
W_IN        = 8
IN_CHANNELS = 2
PAD_W       = 1
PAD_H       = 1

# Host-side only: how many output channels the "MCU" collects by re-streaming.
NUM_OUT_CHANNELS = 3

PADDED_H = H_IN + 2 * PAD_H
PADDED_W = W_IN + 2 * PAD_W
OUT_H    = PADDED_H - K + 1
OUT_W    = PADDED_W - K + 1
POOL_H   = OUT_H // 2
POOL_W   = OUT_W // 2

OUT_BYTES = POOL_H * POOL_W        # one status byte per pooled value

INT_MIN = -(1 << (DATA_WIDTH - 1))     # -8
INT_MAX = (1 << (DATA_WIDTH - 1)) - 1  # +7
NMASK   = (1 << DATA_WIDTH) - 1


def to_signed(raw):
    raw &= NMASK
    return raw - (1 << DATA_WIDTH) if raw >= (1 << (DATA_WIDTH - 1)) else raw


def saturate(x):
    return max(INT_MIN, min(INT_MAX, x))


# =============================================================================
# Reference model — one Conv -> bias -> ReLU -> MaxPool -> saturate stage
# =============================================================================

def ref_pad(feature_maps, pad_h, pad_w):
    out = []
    for fm in feature_maps:
        h, w = len(fm), len(fm[0])
        p = [[0] * (w + 2 * pad_w) for _ in range(h + 2 * pad_h)]
        for r in range(h):
            for c in range(w):
                p[r + pad_h][c + pad_w] = fm[r][c]
        out.append(p)
    return out


def _ref_pe_outputs(weights, column):
    """Mirrors pe.v: two-deep history, first K-1 samples produce nothing."""
    hist, hvalid, out = [0, 0], 0, []
    for i, sample in enumerate(column):
        if i == 0:
            out.append(0)
            hist, hvalid = [sample, 0], 1
        else:
            if hvalid == 3:
                out.append(sample * weights[2] + hist[0] * weights[1] + hist[1] * weights[0])
            else:
                out.append(0)
            hist = [sample, hist[0]]
            hvalid = min((hvalid << 1 | 1) & 3, 3)
    return out


def ref_conv_2d(input_map, kernel):
    rows, cols = len(input_map), len(input_map[0])
    h_out, w_out = rows - K + 1, cols - K + 1
    output = [[0] * w_out for _ in range(h_out)]
    for kw in range(K):
        weights = [kernel[kh][kw] for kh in range(K)]
        for j in range(cols):
            out_j = j - kw
            if 0 <= out_j < w_out:
                col_vals = [input_map[r][j] for r in range(rows)]
                pe_out = _ref_pe_outputs(weights, col_vals)
                for i in range(h_out):
                    output[i][out_j] += pe_out[i + K - 1]
    return output


def ref_maxpool(fm):
    H, W = len(fm), len(fm[0])
    hp, wp = H // 2, W // 2
    out = [[0] * wp for _ in range(hp)]
    for pr in range(hp):
        for pc in range(wp):
            out[pr][pc] = max(fm[pr * 2 + dr][pc * 2 + dc]
                              for dr in range(2) for dc in range(2))
    return out


def ref_conv_layer(input_maps, kernels, bias):
    """kernels[ic][kh][kw], one bias -> ONE pooled, saturated feature map."""
    padded = ref_pad(input_maps, PAD_H, PAD_W)
    h_out = len(padded[0]) - K + 1
    w_out = len(padded[0][0]) - K + 1
    total = [[0] * w_out for _ in range(h_out)]
    for ic in range(IN_CHANNELS):
        partial = ref_conv_2d(padded[ic], kernels[ic])
        for r in range(h_out):
            for c in range(w_out):
                total[r][c] += partial[r][c]
    biased = [[total[r][c] + bias for c in range(w_out)] for r in range(h_out)]
    relu_out = [[max(0, x) for x in row] for row in biased]
    return [[saturate(x) for x in row] for row in ref_maxpool(relu_out)]


def expected_values(input_maps, kernels, bias):
    """Values leave the core COLUMN-MAJOR: conv emits a whole column of output
    rows per input column, so pool_col is the outer index."""
    pooled = ref_conv_layer(input_maps, kernels, bias)
    return [pooled[pr][pc] for pc in range(POOL_W) for pr in range(POOL_H)]


# =============================================================================
# Register image
# =============================================================================

def build_register_image(kernels, bias):
    """Full nibble image, in the order the DUT's internal counter expects."""
    regs = [0] * TOTAL_REGS

    for f, val in enumerate([H_IN, W_IN, IN_CHANNELS, PAD_W, PAD_H]):
        for n in range(4):
            regs[f * 4 + n] = (val >> (DATA_WIDTH * n)) & NMASK

    for ic in range(IN_CHANNELS):
        for kw in range(K):
            for tap in range(K):
                kh = K - 1 - tap        # tap 0 multiplies the newest sample
                regs[CFG_NIBBLES + ic * K * K + kw * K + tap] = \
                    int(kernels[ic][kh][kw]) & NMASK

    regs[BIAS_ADDR] = int(bias) & NMASK
    return regs


def image_to_bytes(regs):
    """Pack nibbles two per byte, low nibble first. TOTAL_REGS is odd, so the
    image is padded with one don't-care nibble; the DUT drops it because
    prog_addr has already reached TOTAL_REGS by then."""
    padded = list(regs)
    if len(padded) % 2:
        padded.append(0)
    return [(padded[i] & NMASK) | ((padded[i + 1] & NMASK) << DATA_WIDTH)
            for i in range(0, len(padded), 2)]


def stream_bytes(input_maps):
    """Column-major, ic in the middle, two rows per byte."""
    out = []
    for col in range(W_IN):
        for ic in range(IN_CHANNELS):
            for row in range(0, H_IN, 2):
                lo = input_maps[ic][row][col] & NMASK
                hi = input_maps[ic][row + 1][col] & NMASK
                out.append(lo | (hi << DATA_WIDTH))
    return out


# =============================================================================
# SPI master — the whole host side of the protocol
# =============================================================================
# The DUT is an SPI mode-0 slave sampled in the clk domain (see spi_slave.v),
# so SCK is just another signal driven from the clock: SCK_HALF clk cycles per
# half period. SCK_HALF = 4 is exactly the DUT's 8x oversampling requirement.
#
# Per bit, mode 0:
#   * MOSI is driven and SCK dropped low; the slave sees the falling edge ~3
#     clk later and puts the next MISO bit up.
#   * MISO is sampled just before SCK rises (SETTLE/ReadOnly, so gate-level
#     delays have resolved).
#   * SCK rises; the slave samples MOSI ~3 clk later.
# With SCK_HALF = 4 the sample point sits one clk cycle after the slave has
# updated MISO (tx_shift lands 3 clk after the falling edge) -- that single
# cycle IS the margin, which is why 8x is the floor and not 6x.

UI_SCK   = 0
UI_CS    = 1
UI_MOSI  = 2
UIO_MISO = 0

SCK_HALF = int(os.environ.get("SCK_HALF_CLKS", "4"))   # clk cycles per SCK half

# Commands (first byte of a session)
CMD_PROG   = 0x01
CMD_STREAM = 0x02
CMD_RESET  = 0x03

# Status byte, returned on MISO during every transfer
ST_OVAL = 0x80      # bits[3:0] carry a pooled value
ST_RDY  = 0x40      # the NEXT transfer may carry a data byte
ST_DONE = 0x20      # frame complete, every pooled value delivered
ST_ERR  = 0x10      # unknown command

# What the design sends back during the command transfer of every session.
ST_SESSION_OPEN = ST_RDY

# uo_out status levels (pollable without clocking SPI)
UO_DONE = 0
UO_BUSY = 1
UO_ERR  = 2


class SpiMaster:
    """Bit-bangs SPI mode 0 onto ui_in and reads MISO back off uio_out.

    SCK, CS and MOSI share ui_in, so this object is the single owner of that
    byte -- there is no second driver to race with, unlike the old ready/valid
    pin driver where the sender and the output monitor shared uio_in.

    `slow_pattern` models a host that dawdles: each 0 in the pattern inserts a
    whole idle byte-time after a transfer. It changes nothing about
    correctness, it just leaves the design's output FIFO sitting full for
    longer, which is what stalls the input stream and exercises the credit
    mechanism.
    """

    def __init__(self, dut, slow_pattern=None):
        self.dut     = dut
        self.sck     = 0
        self.cs      = 0
        self.mosi    = 0
        self.pattern = slow_pattern or [1]
        self.i       = 0

    def _drive(self):
        self.dut.ui_in.value = ((self.sck  << UI_SCK)
                                | (self.cs   << UI_CS)
                                | (self.mosi << UI_MOSI))

    async def _hold(self, cycles):
        for _ in range(cycles):
            await RisingEdge(self.dut.clk)
        await STEP

    async def _sample_miso(self):
        """One clk cycle long, ending just past a rising edge."""
        await SETTLE
        await ReadOnly()
        oe  = (int(self.dut.uio_oe.value)  >> UIO_MISO) & 1
        bit = (int(self.dut.uio_out.value) >> UIO_MISO) & 1
        assert oe, "MISO is not driven while CS is active"
        await RisingEdge(self.dut.clk)
        await STEP
        return bit

    async def select(self):
        self.cs = 1
        self._drive()
        await self._hold(2 * SCK_HALF)

    async def deselect(self):
        self.cs   = 0
        self.mosi = 0
        self._drive()
        await self._hold(2 * SCK_HALF)

    async def xfer(self, tx):
        """One 8-bit full-duplex transfer. Returns the status byte."""
        rx = 0
        for i in range(8):
            self.mosi = (int(tx) >> (7 - i)) & 1
            self.sck  = 0
            self._drive()
            await self._hold(SCK_HALF - 1)
            rx = (rx << 1) | await self._sample_miso()

            self.sck = 1
            self._drive()
            await self._hold(SCK_HALF)

        self.sck = 0
        self._drive()

        if not self.pattern[self.i % len(self.pattern)]:
            await self._hold(16 * SCK_HALF)     # one idle byte-time
        self.i += 1

        return rx


async def read_status_pins(dut):
    """The uo_out status levels, sampled once they have settled.

    DONE / BUSY / ERR are the same bits the status byte carries, brought out as
    levels so a host can poll or interrupt on them without clocking SPI.
    """
    await SETTLE
    await ReadOnly()
    raw = int(dut.uo_out.value)
    await RisingEdge(dut.clk)
    await STEP
    return {
        "done": (raw >> UO_DONE) & 1,
        "busy": (raw >> UO_BUSY) & 1,
        "err":  (raw >> UO_ERR)  & 1,
    }


class Collector:
    """Accumulates every pooled value the session loop pulls off MISO.

    There is no background monitor any more: output is carried by the same
    transfers that carry input, so the session loop below IS the drain.
    """

    def __init__(self):
        self.values = []


# =============================================================================
# DUT sequencing
# =============================================================================

async def reset_dut(dut, spi):
    if hasattr(dut, 'VPWR'):
        dut.VPWR.value = 1
        dut.VGND.value = 0
    dut.ena.value    = 1
    dut.uio_in.value = 0
    spi.sck = spi.cs = spi.mosi = 0
    spi._drive()
    dut.rst_n.value = 0
    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)
    await STEP


async def program(dut, spi, kernels, bias):
    """CMD_PROG session: TOTAL_REGS nibbles, two per byte, from address 0."""
    image = image_to_bytes(build_register_image(kernels, bias))

    await spi.select()
    st = await spi.xfer(CMD_PROG)
    assert st == ST_SESSION_OPEN, (
        f"session-open byte was 0x{st:02x}, expected 0x{ST_SESSION_OPEN:02x}"
    )

    for byte in image:
        # Register writes never stall, but obey the credit rule regardless:
        # it is the same loop the streaming phase needs.
        while not (st & ST_RDY):
            st = await spi.xfer(0x00)
        st = await spi.xfer(byte)

    await spi.deselect()
    dut._log.info("Programmed %d register nibbles in %d bytes",
                  TOTAL_REGS, len(image))


async def stream_and_collect(dut, spi, input_maps, mon):
    """CMD_STREAM session: push pixels, pull pooled values, same transfers.

    The design knows the frame length from its own config registers, so it
    stops taking input by itself and the host simply keeps clocking until
    DONE. Filler bytes sent while RDY is low are discarded on-chip.
    """
    data   = stream_bytes(input_maps)
    sent   = 0
    values = []

    await spi.select()
    st = await spi.xfer(CMD_STREAM)
    assert st == ST_SESSION_OPEN, (
        f"session-open byte was 0x{st:02x}, expected 0x{ST_SESSION_OPEN:02x}"
    )

    # Generous: every byte plus every value could in principle need its own
    # transfer, and a stalled column boundary costs a few filler transfers.
    budget = 8 * (len(data) + OUT_BYTES) + 1000

    while not (st & ST_DONE):
        send = (sent < len(data)) and bool(st & ST_RDY)
        rx   = await spi.xfer(data[sent] if send else 0x00)
        if send:
            sent += 1
        if rx & ST_OVAL:
            values.append(to_signed(rx & NMASK))
        assert not (rx & ST_ERR), "design reported ERR (unknown command)"
        st = rx

        budget -= 1
        assert budget > 0, (
            f"frame never completed: sent {sent}/{len(data)} bytes, "
            f"collected {len(values)}/{OUT_BYTES} values"
        )

    await spi.deselect()

    assert sent == len(data), (
        f"design stopped taking input after {sent}/{len(data)} bytes"
    )
    assert len(values) == OUT_BYTES, (
        f"got {len(values)} pooled values, expected {OUT_BYTES}"
    )

    mon.values.extend(values)
    return values


def random_kernels(seed, lo=-2, hi=2):
    """kernels[ic][kh][kw] — one output channel's worth."""
    random.seed(seed)
    return [[[random.randint(lo, hi) for _ in range(K)] for _ in range(K)]
            for _ in range(IN_CHANNELS)]


def random_input(lo=-4, hi=4):
    return [[[random.randint(lo, hi) for _ in range(W_IN)] for _ in range(H_IN)]
            for _ in range(IN_CHANNELS)]


async def run_frame(dut, spi, kernels, bias, input_maps, mon, do_program=True):
    if do_program:
        await program(dut, spi, kernels, bias)
    got = await stream_and_collect(dut, spi, input_maps, mon)
    exp = expected_values(input_maps, kernels, bias)
    assert got == exp, (
        f"pooled feature map mismatch\n  got      {got}\n  expected {exp}"
    )
    return got


async def start_dut(dut, slow_pattern=None):
    cocotb.start_soon(Clock(dut.clk, CLK_PERIOD_NS, units="ns").start())
    spi = SpiMaster(dut, slow_pattern)
    await reset_dut(dut, spi)
    return spi, Collector()

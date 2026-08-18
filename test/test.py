# SPDX-FileCopyrightText: © 2026 koderchina
# SPDX-License-Identifier: Apache-2.0
"""
test.py — cocotb entry points for tt_um_koderchina_convCore
===========================================================

This is the module named by COCOTB_TEST_MODULES. It holds only the
@cocotb.test() functions; the pin-level protocol driver, the register-image
builder and the golden reference model all live in tt_testbench.py.

`dut` is tb.v (TOPLEVEL = tb), which mirrors the tt_um_* port names, so the
driver in tt_testbench.py addresses dut.ui_in / dut.uio_out / ... directly.

Run everything with `make`. For a single test the variable name follows the
installed cocotb: `make TESTCASE=test_top_slow_host` on 1.x, or
`make COCOTB_TESTCASE=test_top_slow_host` on >=2.0.
"""

import random

import cocotb

from tt_testbench import (
    CMD_RESET,
    CMD_STREAM,
    H_IN,
    IN_CHANNELS,
    K,
    NUM_OUT_CHANNELS,
    ST_ERR,
    ST_DONE,
    ST_RDY,
    ST_SESSION_OPEN,
    W_IN,
    expected_values,
    program,
    read_status_pins,
    random_input,
    random_kernels,
    run_frame,
    start_dut,
    stream_bytes,
)


@cocotb.test()
async def test_top_zeros(dut):
    """Zero input and zero weights: every pooled value must be 0."""
    pins, mon = await start_dut(dut)

    kernels = [[[0] * K for _ in range(K)] for _ in range(IN_CHANNELS)]
    inputs  = [[[0] * W_IN for _ in range(H_IN)] for _ in range(IN_CHANNELS)]

    got = await run_frame(dut, pins, kernels, 0, inputs, mon)
    assert all(v == 0 for v in got)
    dut._log.info("PASS — %d all-zero pooled values", len(got))


@cocotb.test()
async def test_top_random_multichannel(dut):
    """IN_CHANNELS>1 with a non-zero bias — the ic replica sweep end to end."""
    pins, mon = await start_dut(dut)

    kernels = random_kernels(2026)
    bias    = random.randint(-2, 2)
    inputs  = random_input()

    got = await run_frame(dut, pins, kernels, bias, inputs, mon)
    dut._log.info("PASS — %d pooled values", len(got))


@cocotb.test()
async def test_top_back_to_back(dut):
    """Two frames without an intervening reset or reprogram: entering STREAM
    pulses the datapath-only reset, while the register files sit on their own
    reg_rst_n and keep the programmed weights."""
    pins, mon = await start_dut(dut)

    kernels = random_kernels(77)
    input_a = random_input()
    input_b = random_input()

    await run_frame(dut, pins, kernels, 0, input_a, mon)
    dut._log.info("Frame A PASS")

    # No reset, no reprogram — stream straight into frame B.
    await run_frame(dut, pins, kernels, 0, input_b, mon, do_program=False)
    dut._log.info("Frame B PASS")


@cocotb.test()
async def test_top_multi_output_channel_passes(dut):
    """The host protocol: the SAME input image convolved into NUM_OUT_CHANNELS
    independent feature maps, one pass each.

    Per channel the host reprograms the weights/bias (a CMD_PROG session) and
    re-streams the whole image (a CMD_STREAM session). Stacking the results is off-chip work, so this test does it in
    Python and checks the stack against the reference. Distinct kernels per
    channel are what catches a datapath that leaked state between passes --
    a stale accumulator or an unreset weight bank would make pass N look like
    pass N-1.
    """
    pins, mon = await start_dut(dut)

    inputs   = random_input()
    kernels  = [random_kernels(1000 + oc) for oc in range(NUM_OUT_CHANNELS)]
    biases   = [oc - 1 for oc in range(NUM_OUT_CHANNELS)]   # -1, 0, +1

    stacked = []
    for oc in range(NUM_OUT_CHANNELS):
        got = await run_frame(dut, pins, kernels[oc], biases[oc], inputs, mon)
        stacked.append(got)
        dut._log.info("Output channel %d PASS (%d values)", oc, len(got))

    expected = [expected_values(inputs, kernels[oc], biases[oc])
                for oc in range(NUM_OUT_CHANNELS)]
    assert stacked == expected, "stacked multi-channel result mismatch"

    # Distinct kernels must give distinct maps, or the test proves nothing
    # about state leaking between passes.
    assert len(set(tuple(m) for m in stacked)) > 1, (
        "all output channels produced identical maps — "
        "the per-pass reprogram is not taking effect"
    )
    dut._log.info("PASS — %d output channels stacked off-chip",
                  NUM_OUT_CHANNELS)


@cocotb.test()
async def test_top_slow_host(dut):
    """A host that cannot keep up with the emit burst.

    conv.v's emit side is free-running, so during an odd output column's burst
    maxpool delivers a pooled value every 2 cycles no matter what the host is
    doing. SPI already drains at only one value per 8-bit transfer; this
    pattern inserts a whole idle byte-time after six transfers in seven on top
    of that, so every burst sits in the output FIFO while the host dribbles it
    out -- and the input stream stalls behind it, which is what puts the RDY
    credit mechanism under load. Values would be silently lost without both.

    The result must be bit-identical to the same frame drained at full speed,
    which test_top_random_multichannel already checks against the reference.
    """
    pins, mon = await start_dut(dut, slow_pattern=[1, 0, 0, 0, 0, 0, 0])

    kernels = random_kernels(2026)
    bias    = random.randint(-2, 2)
    inputs  = random_input()

    got = await run_frame(dut, pins, kernels, bias, inputs, mon)
    assert got == expected_values(inputs, kernels, bias)
    dut._log.info("PASS — %d values drained through the FIFO by a slow host",
                  len(got))


@cocotb.test()
async def test_top_slow_host_multi_pass(dut):
    """The slow host again, across the per-output-channel reprogram loop --
    the FIFO must come up empty for each new pass, not carrying values over
    from the previous one."""
    pins, mon = await start_dut(dut, slow_pattern=[1, 1, 0, 0, 0])

    inputs  = random_input()
    kernels = [random_kernels(1000 + oc) for oc in range(NUM_OUT_CHANNELS)]
    biases  = [oc - 1 for oc in range(NUM_OUT_CHANNELS)]

    for oc in range(NUM_OUT_CHANNELS):
        got = await run_frame(dut, pins, kernels[oc], biases[oc], inputs, mon)
        assert got == expected_values(inputs, kernels[oc], biases[oc]), (
            f"output channel {oc} mismatch under a stalling host"
        )
    dut._log.info("PASS — %d slow-host passes, no cross-pass FIFO carryover",
                  NUM_OUT_CHANNELS)


@cocotb.test()
async def test_spi_status_pins(dut):
    """DONE / BUSY / ERR are levels on uo_out, not just bits in the status byte.

    A host that does not want to burn SPI transfers polling can watch these
    instead -- or wire DONE to an interrupt. BUSY must be low between sessions,
    and DONE must survive CS going inactive so it is still there to be read.
    """
    spi, mon = await start_dut(dut)

    idle = await read_status_pins(dut)
    assert idle == {"done": 0, "busy": 0, "err": 0}, f"after reset: {idle}"

    kernels = random_kernels(31)
    inputs  = random_input()
    await run_frame(dut, spi, kernels, 0, inputs, mon)

    after = await read_status_pins(dut)
    assert after["done"] == 1, "DONE did not persist past the end of the session"
    assert after["busy"] == 0, "BUSY still high with CS inactive"
    assert after["err"]  == 0
    dut._log.info("PASS — status levels track the session")


@cocotb.test()
async def test_spi_unknown_command(dut):
    """A bad command byte raises ERR and costs the session, nothing more.

    The rest of that session is swallowed rather than being written somewhere,
    so the register file survives it: the next frame runs correctly with no
    reprogram.
    """
    spi, mon = await start_dut(dut)

    kernels = random_kernels(42)
    inputs  = random_input()
    await program(dut, spi, kernels, 0)

    await spi.select()
    st = await spi.xfer(0xAA)                 # not a command
    assert st == ST_SESSION_OPEN
    st = await spi.xfer(0x00)                 # swallowed
    assert st & ST_ERR, f"ERR not raised, status 0x{st:02x}"
    st = await spi.xfer(0x00)
    assert not (st & ST_RDY), "design offered credit after a bad command"
    await spi.deselect()

    assert (await read_status_pins(dut))["err"] == 1

    # The registers are untouched, so the frame still comes out right, and
    # opening a session clears ERR.
    await run_frame(dut, spi, kernels, 0, inputs, mon, do_program=False)
    assert (await read_status_pins(dut))["err"] == 0, "ERR was not cleared"
    dut._log.info("PASS — bad command isolated to its own session")


@cocotb.test()
async def test_spi_abort_and_reset(dut):
    """Dropping CS mid-frame abandons it; CMD_RESET clears the datapath.

    Neither touches the register file (it sits on its own reset), so the same
    weights re-stream cleanly afterwards -- which is also what proves the
    aborted frame left no state behind in the pipeline or either FIFO.
    """
    spi, mon = await start_dut(dut)

    kernels = random_kernels(88)
    inputs  = random_input()
    await program(dut, spi, kernels, 0)

    # Start a frame and walk away from it a third of the way through.
    data = stream_bytes(inputs)
    await spi.select()
    st = await spi.xfer(CMD_STREAM)
    for byte in data[:len(data) // 3]:
        while not (st & ST_RDY):
            st = await spi.xfer(0x00)
        st = await spi.xfer(byte)
    assert not (st & ST_DONE), "frame claimed to be done a third of the way in"
    await spi.deselect()

    assert (await read_status_pins(dut))["busy"] == 0, "BUSY stuck after abort"

    await spi.select()
    st = await spi.xfer(CMD_RESET)
    assert st == ST_SESSION_OPEN
    await spi.deselect()
    assert (await read_status_pins(dut))["err"] == 0, "CMD_RESET flagged as bad"

    await run_frame(dut, spi, kernels, 0, inputs, mon, do_program=False)
    dut._log.info("PASS — aborted frame left nothing behind")

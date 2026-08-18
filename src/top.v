// =============================================================================
//  top.v — SPI front end for the programmable convolution accelerator
// =============================================================================
//
//  Pin-compatible with ttsky-verilog-template's project.v:
//    ui_in[7:0]  uo_out[7:0]  uio_in/uio_out/uio_oe[7:0]  ena  clk  rst_n
//
//  ─── Pins ─────────────────────────────────────────────────────────────────
//    ui_in[0]    SCK    host shift clock (SPI mode 0)
//    ui_in[1]    CS     session enable, active HIGH by default
//                       (parameter CS_ACTIVE_HIGH = 0 for conventional SS_n)
//    ui_in[2]    MOSI   serial data in
//    ui_in[7:3]         unused
//    uio[0]      MISO   serial data out; Hi-Z while CS is inactive
//    uio[7:1]           unused, held as inputs
//    uo_out[0]   DONE   frame complete — every pooled value has been read out
//    uo_out[1]   BUSY   a session is open
//    uo_out[2]   ERR    last session used an unknown command
//    uo_out[7:3]        0
//
//  Four wires carry the whole protocol. Nothing is per-clock-cycle, so a plain
//  software SPI driver — MCU, Zynq PS SPI, TT demo board — can drive this with
//  no PL glue logic. See spi_slave.v for the oversampling requirement
//  (clk >= 8x SCK) and the CS framing requirement.
//
//  ─── Sessions ─────────────────────────────────────────────────────────────
//  A session is "CS active". The FIRST byte of a session is a command:
//
//    0x01 PROG    the following bytes fill the config/weight/bias registers in
//                 order from nibble address 0 (see the register map below).
//                 TOTAL_REGS nibbles = ceil(TOTAL_REGS/2) bytes. Extra bytes
//                 are swallowed harmlessly.
//    0x02 STREAM  pulse the datapath-only reset, then take pixel bytes in the
//                 column-major order below. Pooled results come back on MISO
//                 during the SAME transfers. The design knows the frame length
//                 from its own config registers, so it stops taking input by
//                 itself; the host just keeps clocking until DONE.
//    0x03 RESET   pulse the datapath reset and end the session. Registers keep
//                 their contents (they sit on reg_rst_n).
//
//  Anything else sets ERR and the rest of the session is ignored.
//
//  ─── The returned byte is always status ───────────────────────────────────
//    bit 7  OVAL  bits[3:0] carry a pooled value
//    bit 6  RDY   input credit — see below
//    bit 5  DONE  frame complete, all pooled values delivered
//    bit 4  ERR   unknown command
//    bits[3:0]    pooled value (signed 4-bit), valid when OVAL = 1
//
//  The byte the host receives during transfer N was latched at the END of
//  transfer N-1, so the freshest status a host can act on when composing
//  transfer N is the one from N-2. RDY is therefore issued as CREDIT rather
//  than as a level: the RDY bit latched at the end of transfer K authorises
//  exactly the byte of transfer K+2 — the only transfer the host can still
//  decide with it. The design keeps the same two-deep authorisation shift
//  register (a1/a2) and consumes an incoming byte if and only if it authorised
//  that transfer, so both sides agree on which bytes counted without ever
//  having to inspect their contents.
//
//  That is the whole flow-control mechanism. A host that ignores RDY and
//  streams anyway will have bytes silently dropped and get a corrupted frame:
//  filler and pixel bytes are indistinguishable on the wire, so this cannot be
//  detected on-chip. The rule is one line of driver code:
//
//      st = xfer(0x02);                       // returns 0x40: RDY, nothing else
//      while (!(st & 0x20))                   // until DONE
//      {
//          int send = (i < npx) && (st & 0x40);
//          uint8_t rx = xfer(send ? px[i] : 0x00);
//          if (send) i++;
//          if (rx & 0x80) out[o++] = sext4(rx & 0x0F);
//          st = rx;
//      }
//
//  ─── 4-bit data over 8-bit bytes ──────────────────────────────────────────
//  Samples and weights are DATA_WIDTH=4, so every byte the host sends carries
//  TWO of them: bits[3:0] first, bits[7:4] second. The datapath consumes one
//  value per cycle, so each accepted byte is unpacked into two consecutive
//  internal beats. The SAME unpacker serves PROG and STREAM, which is what
//  lets the register files keep a plain single-nibble write port. Output is
//  the other way round: one pooled value per byte, in the low nibble of the
//  status byte.
//
//  ─── PROGRAM image ────────────────────────────────────────────────────────
//  Registers are written in address order from 0, so the address never has to
//  cross the pins: it is an internal counter (prog_addr, counting NIBBLES)
//  reset by the PROG command.
//
//    nibble  0.. 19   config  H_IN, W_IN, IN_CHANNELS, PAD_W, PAD_H
//                             — 4 nibbles each, little-endian
//    nibble 20..      weights ic*K*K + kw*K + tap
//    nibble ..        bias    a single register
//
//  Boundaries come from the MAX_* envelope, not the programmed channel count,
//  so the host always writes TOTAL_REGS nibbles and simply writes don't-care
//  values into unused channel slots. TOTAL_REGS may be odd; the final byte's
//  high nibble arrives with prog_addr == TOTAL_REGS and is discarded.
//
//  ONE OUTPUT CHANNEL PER PASS. An output channel is an independent full
//  convolution, so the host reprograms this image and re-streams the image for
//  each channel it wants, stacking the resulting feature maps off-chip. That
//  is why there is no OUT_CHANNELS register and no channel index anywhere.
//
//  ─── STREAM order ─────────────────────────────────────────────────────────
//  Column-major, input-channel in the middle, row innermost — matching pad.v's
//  column -> ic -> row replay nesting:
//
//    for col in 0..W_IN-1:
//        for ic in 0..IN_CHANNELS-1:
//            for row in 0,2,..H_IN-2:   send {pix[row+1][ic][col], pix[row][ic][col]}
//
//  H_IN MUST BE EVEN so a byte never straddles a channel or column boundary.
//
//  ─── Why input backpressure exists at all ─────────────────────────────────
//  conv.v's emit side is deliberately free-running: no handshake reaches it,
//  because by the time a burst starts every cell it reads is already computed,
//  and stalling it would need backpressure inside the circular accumulator
//  where the read slot aliases the write slots every KERNEL_SIZE columns.
//  During an odd output column's burst maxpool produces a pooled value every
//  2 cycles and cannot be told to wait.
//
//  A FIFO deep enough for one whole burst absorbs that, and pad is released
//  only when the FIFO is empty — so a burst can never start against a
//  partially-full FIFO and overflow is impossible by construction. The cost is
//  that the input stream stalls at COLUMN BOUNDARIES until the host has read
//  the queued values out. Since every SPI transfer both delivers a pixel byte
//  and drains a pooled value, the protocol is self-balancing; RDY covers the
//  transfers where it is not.
//
//  Starting a frame pulses a DATAPATH-ONLY reset (convCore's rst_n), leaving
//  the register files untouched via their separate reg_rst_n. That is what
//  lets frame N+1 run without reprogramming.
// =============================================================================

`timescale 1ns / 1ps

module top #(
    parameter DATA_WIDTH       = 4,     // nibble width; two per host byte
    parameter KERNEL_SIZE      = 3,
    parameter MAX_H_IN         = 32,
    parameter MAX_W_IN         = 1024,
    parameter MAX_IN_CHANNELS  = 4,
    parameter MAX_PAD          = 1,
    parameter REG_ADDR_W       = 9,     // must cover TOTAL_REGS
    parameter CS_ACTIVE_HIGH   = 1      // 0 = conventional active-low SS
)(
    input  wire       clk,
    input  wire       rst_n,
    input  wire       ena,

    input  wire [7:0] ui_in,
    output wire [7:0] uo_out,
    input  wire [7:0] uio_in,
    output wire [7:0] uio_out,
    output wire [7:0] uio_oe
);

initial begin
    if (2*DATA_WIDTH != 8) begin
        $display("ERROR top: 2*DATA_WIDTH must be 8 -- the host byte carries two values");
        $finish;
    end
end

// =============================================================================
//  Derived local parameters — mirrors convCore's address map
// =============================================================================
localparam CFG_NIBBLES   = 20;
localparam TOTAL_REGS    = CFG_NIBBLES
                           + MAX_IN_CHANNELS * KERNEL_SIZE * KERNEL_SIZE
                           + 1;

localparam MAX_PADDED_HEIGHT = MAX_H_IN + 2*MAX_PAD;
localparam MAX_PADDED_WIDTH  = MAX_W_IN + 2*MAX_PAD;
localparam MAX_OUTPUT_HEIGHT = MAX_PADDED_HEIGHT - KERNEL_SIZE + 1;
localparam MAX_OUTPUT_WIDTH  = MAX_PADDED_WIDTH  - KERNEL_SIZE + 1;
localparam MAX_POOL_HEIGHT   = MAX_OUTPUT_HEIGHT / 2;
localparam MAX_POOL_WIDTH    = MAX_OUTPUT_WIDTH  / 2;

localparam H_W           = $clog2(MAX_H_IN + 1);
localparam W_W           = $clog2(MAX_W_IN + 1);
localparam IC_W          = $clog2(MAX_IN_CHANNELS + 1);
localparam PAD_W_W       = $clog2(MAX_PAD + 1);
localparam POOL_ROW_BITS = (MAX_POOL_HEIGHT > 1) ? $clog2(MAX_POOL_HEIGHT) : 1;
localparam POOL_COL_BITS = $clog2(MAX_POOL_WIDTH);

// Commands (first byte of a session)
localparam [7:0] CMD_PROG   = 8'h01,
                 CMD_STREAM = 8'h02,
                 CMD_RESET  = 8'h03;

// =============================================================================
//  SPI slave — the only thing that touches the pins
// =============================================================================
wire       cs_active, cs_start, rx_valid, tx_load;
wire [7:0] rx_data;
wire       miso, miso_oe;
wire [7:0] tx_data;

spi_slave #(
    .CS_ACTIVE_HIGH (CS_ACTIVE_HIGH)
) u_spi (
    .clk       (clk),
    .rst_n     (rst_n),

    .sck_pin   (ui_in[0]),
    .cs_pin    (ui_in[1]),
    .mosi_pin  (ui_in[2]),
    .miso      (miso),
    .miso_oe   (miso_oe),

    .cs_active (cs_active),
    .cs_start  (cs_start),
    .rx_valid  (rx_valid),
    .rx_data   (rx_data),
    .tx_load   (tx_load),
    .tx_data   (tx_data)
);

// =============================================================================
//  FSM states
// =============================================================================
localparam [2:0]
    IDLE   = 3'd0,   // no session, or one that is finished / aborted
    CMD    = 3'd1,   // waiting for the command byte
    PROG   = 3'd2,
    STREAM = 3'd3,
    DRAIN  = 3'd4;

reg [2:0]              state;
reg [REG_ADDR_W-1:0]   prog_addr;
reg [H_W-1:0]          row_cnt;
reg [IC_W-1:0]         ic_cnt;
reg [W_W-1:0]          col_cnt;
reg                    r_done;      // sticky: frame complete
reg                    r_err;       // sticky: bad command

// Datapath-only reset, pulsed when a frame starts. Register files sit on
// reg_rst_n and are untouched, so a second frame needs no reprogramming.
reg [1:0] r_core_rst;
wire      core_rst_n = rst_n && (r_core_rst == 2'd0);

// =============================================================================
//  Core interface
// =============================================================================
wire                                          core_o_ready;
wire                                          core_o_valid;
wire signed [DATA_WIDTH-1:0]                  core_o_data;
wire [POOL_ROW_BITS-1:0]                      core_o_row;
wire [POOL_COL_BITS-1:0]                      core_o_col;

wire [H_W-1:0]     cfg_h_in;
wire [W_W-1:0]     cfg_w_in;
wire [IC_W-1:0]    cfg_in_channels;
wire [PAD_W_W-1:0] cfg_pad_w;
wire [PAD_W_W-1:0] cfg_pad_h;

// =============================================================================
//  Input byte buffer (depth 2) + credit bookkeeping
// =============================================================================
// Two entries is exactly what the credit scheme needs: at most two authorised
// bytes can be in flight at once (the one authorised by the previous status
// byte and the one authorised by the current one), and the unpacker drains an
// entry in two clk cycles against a transfer that lasts tens of them, so the
// buffer is empty again long before the next byte lands.
localparam [1:0] IN_DEPTH = 2'd2;

reg  [7:0] ib_a, ib_b;      // ib_a = head
reg  [1:0] ib_cnt;
wire       ib_valid = (ib_cnt != 2'd0);
wire [1:0] ib_free  = IN_DEPTH - ib_cnt;

// a1 authorises the byte of the transfer now in progress, a2 the one after it.
reg  a1, a2;

reg  r_half;                // 1 = the head byte's high nibble is due next

// =============================================================================
//  Pooled-value FIFO
// =============================================================================
// conv.v's emit side is free-running by design (see the header). maxpool fires
// on odd rows of odd columns, so a burst delivers up to MAX_POOL_HEIGHT values,
// one every 2 cycles. This FIFO absorbs a whole burst so the host can drain at
// SPI pace instead of having to keep up cycle by cycle.
//
// Depth is rounded up to a power of two so the pointers wrap for free, and is
// therefore always at least one full burst. pad is released only when the FIFO
// is EMPTY, which is what makes overflow impossible by construction rather than
// by timing margin: a burst only starts when a real input column lands, and no
// column can land while pad is held.
// The floor of 1 keeps the pointer slice legal on a tiny envelope, matching how
// POOL_ROW_BITS guards itself.
localparam OUT_FIFO_AW    = ($clog2(MAX_POOL_HEIGHT) > 1) ? $clog2(MAX_POOL_HEIGHT) : 1;
localparam OUT_FIFO_DEPTH = 1 << OUT_FIFO_AW;

// Each entry carries its end-of-frame marker alongside the value, so DRAIN
// still sees "last" attached to the right value however long it sat queued.
reg [DATA_WIDTH:0]  fifo_mem [0:OUT_FIFO_DEPTH-1];
reg [OUT_FIFO_AW:0] fifo_wptr, fifo_rptr;   // one extra bit separates full
                                            // from empty

wire fifo_empty = (fifo_wptr == fifo_rptr);
wire fifo_full  = (fifo_wptr[OUT_FIFO_AW] != fifo_rptr[OUT_FIFO_AW]) &&
                  (fifo_wptr[OUT_FIFO_AW-1:0] == fifo_rptr[OUT_FIFO_AW-1:0]);

// ---- Output stage -----------------------------------------------------------
// The FIFO's final stage, and the source of the status byte's value field.
reg                    out_busy;
reg [DATA_WIDTH-1:0]   out_shift;
reg                    out_last;

// r_tx_oval remembers whether the status byte currently shifting out claimed to
// carry a value. That byte only reaches the host when the transfer completes,
// so the value is retired then and not a moment earlier — if CS drops mid-byte
// the value is simply re-sent in the next session's first status byte.
reg  r_tx_oval;
wire out_valid_w = out_busy;
wire out_pop     = rx_valid && r_tx_oval;
wire fifo_rd     = (!out_busy || out_pop) && !fifo_empty;

// Pooled-map extent, from the same registers the datapath runs on.
wire [POOL_ROW_BITS-1:0] pool_h_m1 =
    (((cfg_h_in + {cfg_pad_h, 1'b0}) - (KERNEL_SIZE - 1)) >> 1) - 1;
wire [POOL_COL_BITS-1:0] pool_w_m1 =
    (((cfg_w_in + {cfg_pad_w, 1'b0}) - (KERNEL_SIZE - 1)) >> 1) - 1;

wire value_is_last = (core_o_row == pool_h_m1) && (core_o_col == pool_w_m1);
wire frame_done    = out_pop && out_last;

// =============================================================================
//  Nibble unpacker — the head byte feeds the core one nibble at a time
// =============================================================================
wire prog_phase   = (state == PROG);
wire stream_phase = (state == STREAM);
wire data_phase   = prog_phase || stream_phase;

// row_cnt != 0 means we are mid-column: pad accepts the rest of a column
// without renewed backpressure, mirroring its FILL behaviour.
wire core_can_take = (r_core_rst == 2'd0) && ((row_cnt != 0) || core_o_ready);

wire                  nib_take = ib_valid && (prog_phase ||
                                              (stream_phase && core_can_take));
wire [DATA_WIDTH-1:0] nib_data = r_half ? ib_a[2*DATA_WIDTH-1 -: DATA_WIDTH]
                                        : ib_a[DATA_WIDTH-1:0];

wire core_valid  = stream_phase && nib_take;
wire core_start  = core_valid && (row_cnt == {H_W{1'b0}});
// Registers past the image are not written, but the nibble is still consumed —
// that is what swallows the odd image's final don't-care nibble.
wire reg_wr_en_w = prog_phase && nib_take && (prog_addr < TOTAL_REGS);

// Last nibble of the frame: the counters are about to wrap all the way round.
wire row_last   = (row_cnt == cfg_h_in        - 1'b1);
wire ic_last    = (ic_cnt  == cfg_in_channels - 1'b1);
wire col_last   = (col_cnt == cfg_w_in        - 1'b1);
wire frame_last = core_valid && row_last && ic_last && col_last;

// ---- Credit -----------------------------------------------------------------
// a2 still holds the authorisation whose byte has not arrived yet, so a new
// grant has to reserve a second slot on top of it.
wire [1:0] credit_need = a2 ? 2'd2 : 2'd1;
wire       grant_w     = cs_start ? 1'b1
                                  : (data_phase && (ib_free >= credit_need));

wire ib_push = rx_valid && a1 && data_phase;
wire ib_pop  = nib_take && r_half;
// The buffer must come up empty for every session, and must not carry a byte
// past the end of a frame: the host may legitimately have been authorised to
// send one more byte than the frame needs, and that byte is filler.
wire ib_clr  = !cs_active || cs_start || frame_last;

always @(posedge clk) begin
    if (!rst_n || ib_clr) begin
        ib_cnt <= 2'd0;
        r_half <= 1'b0;
    end else begin
        if (nib_take) r_half <= ~r_half;

        case ({ib_push, ib_pop})
            2'b10: begin
                if (ib_cnt == 2'd0) ib_a <= rx_data;
                else                ib_b <= rx_data;
                ib_cnt <= ib_cnt + 2'd1;
            end
            2'b01: begin
                ib_a   <= ib_b;
                ib_cnt <= ib_cnt - 2'd1;
            end
            2'b11: begin
                // Head leaves and a new byte lands: depth is unchanged.
                if (ib_cnt == 2'd1) begin
                    ib_a <= rx_data;
                end else begin
                    ib_a <= ib_b;
                    ib_b <= rx_data;
                end
            end
            default: ;
        endcase
    end
end

always @(posedge clk) begin
    if (!rst_n || !cs_active) begin
        a1 <= 1'b0;
        a2 <= 1'b0;
    end else if (tx_load) begin
        if (cs_start) begin
            // Transfer 0 is the command byte, which needs no credit; the status
            // byte loaded here authorises transfer 1.
            a1 <= 1'b0;
            a2 <= 1'b1;
        end else begin
            a1 <= a2;
            a2 <= grant_w;
        end
    end
end

// =============================================================================
//  Status byte
// =============================================================================
// Loaded one transfer ahead of being read, so everything in it describes the
// design as of the end of the previous transfer. The session's very first byte
// is forced to "credit only": r_done / r_err / the output stage are all being
// cleared this same cycle and their registered values are still stale.
assign tx_data = cs_start ? 8'h40
                          : {out_valid_w, grant_w, r_done, r_err, out_shift};

always @(posedge clk) begin
    if (!rst_n) begin
        r_tx_oval <= 1'b0;
    end else if (tx_load) begin
        r_tx_oval <= cs_start ? 1'b0 : out_valid_w;
    end
end

always @(posedge clk) begin
    if (!rst_n) begin
        r_done <= 1'b0;
        r_err  <= 1'b0;
    end else if (cs_start) begin
        // DONE and ERR persist on the pins between sessions (they are there to
        // be polled without clocking); a new session clears them.
        r_done <= 1'b0;
        r_err  <= 1'b0;
    end else begin
        if (frame_done)                                       r_done <= 1'b1;
        if ((state == CMD) && rx_valid && (rx_data != CMD_PROG)
                                       && (rx_data != CMD_STREAM)
                                       && (rx_data != CMD_RESET)) r_err <= 1'b1;
    end
end

convCore #(
    .DATA_WIDTH       (DATA_WIDTH),
    .KERNEL_SIZE      (KERNEL_SIZE),
    .MAX_H_IN         (MAX_H_IN),
    .MAX_W_IN         (MAX_W_IN),
    .MAX_IN_CHANNELS  (MAX_IN_CHANNELS),
    .MAX_PAD          (MAX_PAD),
    .REG_ADDR_W       (REG_ADDR_W)
) u_convCore (
    .clk              (clk),
    .rst_n            (core_rst_n),
    .reg_rst_n        (rst_n),

    // pixel stream
    .i_valid          (core_valid),
    .start            (core_start),
    .i_data           (nib_data),
    .o_ready          (core_o_ready),

    // register programming — address generated internally (prog_addr)
    .reg_wr_en        (reg_wr_en_w),
    .reg_wr_addr      (prog_addr),
    .reg_wr_data      (nib_data),

    // pooled output + backpressure from the output FIFO below. Holding pad
    // until the FIFO is fully drained is what guarantees a whole emit burst
    // always fits (see the FIFO comment above).
    .i_ds_ready       (fifo_empty),
    .o_valid          (core_o_valid),
    .o_data           (core_o_data),
    .o_row            (core_o_row),
    .o_col            (core_o_col),

    .cfg_h_in         (cfg_h_in),
    .cfg_w_in         (cfg_w_in),
    .cfg_in_channels  (cfg_in_channels),
    .cfg_pad_w        (cfg_pad_w),
    .cfg_pad_h        (cfg_pad_h)
);

// =============================================================================
//  Main FSM
// =============================================================================
always @(posedge clk) begin
    if (!rst_n) begin
        state      <= IDLE;
        prog_addr  <= {REG_ADDR_W{1'b0}};
        row_cnt    <= {H_W{1'b0}};
        ic_cnt     <= {IC_W{1'b0}};
        col_cnt    <= {W_W{1'b0}};
        r_core_rst <= 2'd0;
    end else begin
        if (r_core_rst != 2'd0) r_core_rst <= r_core_rst - 1'b1;

        if (!cs_active) begin
            // Dropping CS always ends the session, wherever it was.
            state <= IDLE;
        end else begin
            case (state)
                // --------------------------------------------------------------
                IDLE: if (cs_start) state <= CMD;

                // --------------------------------------------------------------
                //  First byte of the session selects what the rest of it means.
                CMD: if (rx_valid) begin
                    case (rx_data)
                        CMD_PROG: begin
                            state     <= PROG;
                            prog_addr <= {REG_ADDR_W{1'b0}};
                        end
                        CMD_STREAM: begin
                            state      <= STREAM;
                            row_cnt    <= {H_W{1'b0}};
                            ic_cnt     <= {IC_W{1'b0}};
                            col_cnt    <= {W_W{1'b0}};
                            r_core_rst <= 2'd3;   // restart the datapath, keep
                                                  // the registers
                        end
                        CMD_RESET: begin
                            state      <= IDLE;
                            r_core_rst <= 2'd3;
                        end
                        // Unknown command: ignore the rest of the session
                        // (r_err is set alongside).
                        default: state <= IDLE;
                    endcase
                end

                // --------------------------------------------------------------
                //  Registers are written in address order from 0.
                PROG: if (nib_take && (prog_addr < TOTAL_REGS))
                    prog_addr <= prog_addr + 1'b1;

                // --------------------------------------------------------------
                //  Stream W_IN columns, each IN_CHANNELS passes of H_IN rows.
                STREAM: if (core_valid) begin
                    if (row_last) begin
                        row_cnt <= {H_W{1'b0}};
                        if (ic_last) begin
                            ic_cnt <= {IC_W{1'b0}};
                            if (col_last) begin
                                col_cnt <= {W_W{1'b0}};
                                state   <= DRAIN;
                            end else begin
                                col_cnt <= col_cnt + 1'b1;
                            end
                        end else begin
                            ic_cnt <= ic_cnt + 1'b1;
                        end
                    end else begin
                        row_cnt <= row_cnt + 1'b1;
                    end
                end

                // --------------------------------------------------------------
                //  All input sent. The output stage is still running; wait for
                //  the final pooled value to reach the host, then idle with
                //  DONE raised.
                DRAIN: if (frame_done) state <= IDLE;

                default: state <= IDLE;
            endcase
        end
    end
end

// =============================================================================
//  Output FIFO write port — captures the free-running emit burst
// =============================================================================
// The !fifo_full guard is defensive only: the fifo_empty gate on pad makes
// overflow unreachable. If it ever did trigger, dropping a value beats
// corrupting the pointers and desynchronising the whole frame.
// Reset with the DATAPATH (core_rst_n), not the chip: starting a frame must
// discard anything left queued from an aborted one, or stale values would head
// the next frame's stream. Opening a session clears it for the same reason.
wire out_clr = !core_rst_n || cs_start;

always @(posedge clk) begin
    if (out_clr) begin
        fifo_wptr <= {(OUT_FIFO_AW+1){1'b0}};
    end else if (core_o_valid && !fifo_full) begin
        fifo_mem[fifo_wptr[OUT_FIFO_AW-1:0]] <= {value_is_last, core_o_data};
        fifo_wptr <= fifo_wptr + 1'b1;
    end
end

// =============================================================================
//  Output stage — one pooled value per status byte, concurrent with STREAM
// =============================================================================
always @(posedge clk) begin
    if (out_clr) begin
        fifo_rptr <= {(OUT_FIFO_AW+1){1'b0}};
        out_busy  <= 1'b0;
        out_shift <= {DATA_WIDTH{1'b0}};
        out_last  <= 1'b0;
    end else if (fifo_rd) begin
        // Reload in the SAME transfer the host takes the current value, so a
        // host that keeps clocking never sees an idle gap.
        {out_last, out_shift} <= fifo_mem[fifo_rptr[OUT_FIFO_AW-1:0]];
        fifo_rptr <= fifo_rptr + 1'b1;
        out_busy  <= 1'b1;
    end else if (out_pop) begin
        out_busy <= 1'b0;
    end
end

// =============================================================================
//  Output pins
// =============================================================================
assign uo_out  = ena ? {5'b0, r_err, (state != IDLE), r_done} : 8'b0;
assign uio_out = ena ? {7'b0, miso} : 8'b0;
assign uio_oe  = (ena && miso_oe) ? 8'b0000_0001 : 8'b0000_0000;

// List all unused inputs to prevent warnings
wire _unused = &{1'b0, ui_in[7:3], uio_in, 1'b0};

endmodule

`timescale 1ns / 1ps

// =============================================================================
//  spi_slave.v — minimal SPI mode-0 slave, sampled entirely in the clk domain
// =============================================================================
//
//  There is no second clock domain here: SCK is not a clock, it is a signal.
//  It is passed through a 2-flop synchroniser and edge-detected against the
//  system clock, so the whole shifter is ordinary synchronous logic on clk.
//  That keeps the hardening flow simple (one clock tree, no CDC constraints,
//  no gated clocks) at the price of an oversampling requirement:
//
//      clk MUST be at least 8x SCK.
//
//  At the signed-off 20 MHz that puts the ceiling at ~2.5 MHz SCK, which any
//  MCU SPI controller or the Zynq PS SPI divider reaches comfortably. The 8x
//  comes from the MISO turnaround: tx_shift updates 3 clk after the SCK
//  falling edge, and the master samples it a half SCK period later.
//
//  CS must also lead the first SCK edge and trail the last one by a full SCK
//  period: rx_valid is qualified by cs_active, and the two come off separate
//  synchroniser chains.
//
//  ─── Protocol ─────────────────────────────────────────────────────────────
//  SPI mode 0, MSB first:
//    * MOSI is sampled on the RISING edge of SCK.
//    * MISO changes on the FALLING edge of SCK, and is loaded with the first
//      bit when CS goes active (SCK idles low, so the first event after CS is
//      a rising edge and there is no falling edge to load on).
//    * MISO is tri-stated whenever CS is inactive, so the pin can share a bus.
//
//  A transfer is 8 SCK cycles. rx_valid pulses on the 8th rising edge with the
//  complete byte on rx_data. tx_load pulses one half-SCK-period later, on the
//  falling edge that follows it, and captures tx_data for the NEXT transfer —
//  which is why anything reported back to the host is inherently one transfer
//  old, and why top.v hands out input credit two transfers ahead.
//
//  CS going inactive mid-transfer discards the partial byte: bitcnt clears and
//  nothing is emitted.
// =============================================================================

`default_nettype none

module spi_slave #(
    parameter CS_ACTIVE_HIGH = 1   // 0 = conventional active-low SS
)(
    input  wire       clk,
    input  wire       rst_n,

    // ---- raw pins ----------------------------------------------------------
    input  wire       sck_pin,
    input  wire       cs_pin,
    input  wire       mosi_pin,
    output wire       miso,
    output wire       miso_oe,     // drive the MISO pad only while selected

    // ---- clk-domain byte interface ----------------------------------------
    output wire       cs_active,   // level: a session is open
    output wire       cs_start,    // 1-cycle pulse: session opened
    output wire       rx_valid,    // 1-cycle pulse: rx_data is a complete byte
    output wire [7:0] rx_data,
    output wire       tx_load,     // 1-cycle pulse: tx_data captured for the
                                   // next transfer (also fires at cs_start)
    input  wire [7:0] tx_data
);

  // ---------------------------------------------------------------------------
  //  Input synchronisers. SCK and CS need three stages: two to synchronise and
  //  a third to hold the previous value for edge detection. MOSI is only ever
  //  looked at on a detected SCK edge, so two stages keep it aligned with
  //  sck_q[1] — the same point in time the edge decision is made from.
  // ---------------------------------------------------------------------------
  wire cs_lvl = (CS_ACTIVE_HIGH != 0) ? cs_pin : ~cs_pin;

  reg [2:0] sck_q, cs_q;
  reg [1:0] mosi_q;

  always @(posedge clk) begin
    if (!rst_n) begin
      sck_q  <= 3'b000;
      cs_q   <= 3'b000;
      mosi_q <= 2'b00;
    end else begin
      sck_q  <= {sck_q[1:0],  sck_pin};
      cs_q   <= {cs_q[1:0],   cs_lvl};
      mosi_q <= {mosi_q[0],   mosi_pin};
    end
  end

  wire sck_rise = (sck_q[2:1] == 2'b01);
  wire sck_fall = (sck_q[2:1] == 2'b10);

  assign cs_active = cs_q[1];
  assign cs_start  = cs_q[1] && !cs_q[2];

  // ---------------------------------------------------------------------------
  //  Receive shifter
  // ---------------------------------------------------------------------------
  reg [2:0] bitcnt;
  reg [6:0] rx_shift;

  always @(posedge clk) begin
    if (!rst_n || !cs_active) begin
      bitcnt   <= 3'd0;
      rx_shift <= 7'd0;
    end else if (sck_rise) begin
      bitcnt   <= bitcnt + 3'd1;      // wraps 7 -> 0 on the last bit
      rx_shift <= {rx_shift[5:0], mosi_q[1]};
    end
  end

  assign rx_valid = cs_active && sck_rise && (bitcnt == 3'd7);
  assign rx_data  = {rx_shift, mosi_q[1]};

  // ---------------------------------------------------------------------------
  //  Transmit shifter
  //
  //  Reloaded at cs_start (so bit 7 is already on the pin before the master's
  //  first rising edge) and on the falling edge that follows the 8th rising
  //  edge, where bitcnt has just wrapped back to 0.
  // ---------------------------------------------------------------------------
  assign tx_load = cs_start || (cs_active && sck_fall && (bitcnt == 3'd0));

  reg [7:0] tx_shift;

  always @(posedge clk) begin
    if (!rst_n)
      tx_shift <= 8'h00;
    else if (tx_load)
      tx_shift <= tx_data;
    else if (cs_active && sck_fall)
      tx_shift <= {tx_shift[6:0], 1'b0};
  end

  assign miso    = tx_shift[7];
  assign miso_oe = cs_active;

endmodule

`default_nettype wire

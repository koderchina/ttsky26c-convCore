/*
 * Copyright (c) 2026 koderchina
 * SPDX-License-Identifier: Apache-2.0
 *
 * TinyTapeout wrapper for the programmable convolution accelerator.
 * The real design lives in top.v (and the modules below it); this file only
 * adapts it to the tt_um_* pin contract.
 *
 * PIN MAP — a 4-wire SPI mode-0 slave (see top.v's header for the protocol)
 *   ui_in[0]     SCK    host shift clock
 *   ui_in[1]     CS     session enable, active HIGH
 *   ui_in[2]     MOSI   serial data in
 *   ui_in[7:3]   unused (inputs, ignored)
 *   uio[0]       MISO   serial data out, Hi-Z while CS is inactive
 *   uio[7:1]     unused (inputs)
 *   uo_out[0]    DONE   frame complete, every pooled value read out
 *   uo_out[1]    BUSY   a session is open
 *   uo_out[2]    ERR    unknown command
 *   uo_out[7:3]  unused, driven to 0
 */

`default_nettype none

module tt_um_koderchina_convCore (
    input  wire [7:0] ui_in,    // Dedicated inputs
    output wire [7:0] uo_out,   // Dedicated outputs
    input  wire [7:0] uio_in,   // IOs: Input path
    output wire [7:0] uio_out,  // IOs: Output path
    output wire [7:0] uio_oe,   // IOs: Enable path (active high: 0=input, 1=output)
    input  wire       ena,      // always 1 when the design is powered, so you can ignore it
    input  wire       clk,      // clock
    input  wire       rst_n     // reset_n - low to reset
);

  // The design already resets active-low on rst_n, exactly like the tt_um_*
  // contract, so no inverter / re-polarised reset is needed here: rst_n goes
  // straight through.
  //
  // ena is ignored. top.v has its own ena port that gates its outputs, so it is
  // tied high to make that gating a constant (synthesis folds it away) and the
  // real ena pin is absorbed by _unused below. uio_oe is then just the MISO
  // output enable: 8'b0000_0001 while CS is active, all-input otherwise, so the
  // MISO pad can share a bus with other SPI slaves.
  top #(
      .DATA_WIDTH      (4),     // nibble width; two per host byte
      .KERNEL_SIZE     (3),
      .MAX_H_IN        (8),
      .MAX_W_IN        (1024),
      .MAX_IN_CHANNELS (4),
      .MAX_PAD         (1),
      .REG_ADDR_W      (9),     // must cover TOTAL_REGS
      .CS_ACTIVE_HIGH  (1)      // 0 for a conventional active-low SS
  ) u_top (
      .clk     (clk),
      .rst_n   (rst_n),
      .ena     (1'b1),

      .ui_in   (ui_in),
      .uo_out  (uo_out),
      .uio_in  (uio_in),
      .uio_out (uio_out),
      .uio_oe  (uio_oe)
  );

  // List all unused inputs to prevent warnings
  wire _unused = &{ena, 1'b0};

endmodule

`default_nettype wire

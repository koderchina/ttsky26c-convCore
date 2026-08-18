`default_nettype none
`timescale 1ns / 1ps

/* This testbench just instantiates the module and makes some convenient wires
   that can be driven / tested by the cocotb test.py.
*/
module tb ();

  // Dump the signals to a FST file. You can view it with gtkwave or surfer.
  initial begin
    $dumpfile("tb.fst");
    $dumpvars(0, tb);
    #1;
  end

  // Wire up the inputs and outputs:
  reg clk;
  reg rst_n;
  reg ena;
  reg [7:0] ui_in;
  reg [7:0] uio_in;
  wire [7:0] uo_out;
  wire [7:0] uio_out;
  wire [7:0] uio_oe;
`ifdef GL_TEST
  wire VPWR = 1'b1;
  wire VGND = 1'b0;
`endif

  // ---- Utility wires --------------------------------------------------------
  // Named aliases for the SPI pins and status levels, so a waveform shows the
  // protocol instead of anonymous ui/uio slices. Read-only: the cocotb SPI
  // master in tt_testbench.py still owns ui_in as a whole byte, since SCK, CS
  // and MOSI share it and one writer has to compose all three.

  // Host -> design, ui_in[2:0]
  wire       sck       = ui_in[0];    // SPI mode 0 shift clock
  wire       cs        = ui_in[1];    // session enable, active high
  wire       mosi      = ui_in[2];

  // Design -> host
  wire       miso      = uio_out[0];  // valid while uio_oe[0] is high
  wire       miso_oe   = uio_oe[0];
  wire       done      = uo_out[0];   // frame complete
  wire       busy      = uo_out[1];   // a session is open
  wire       err       = uo_out[2];   // unknown command

  // Peek at the design's own view of the byte stream. These reach into the
  // DUT rather than the pins, which is exactly what makes them useful in a
  // waveform: they show where a byte was consumed instead of just shifted.
`ifndef GL_TEST
  wire       rx_valid  = user_project.u_top.rx_valid;
  wire [7:0] rx_data   = user_project.u_top.rx_data;
  wire [7:0] tx_data   = user_project.u_top.tx_data;
  wire       grant     = user_project.u_top.grant_w;
  wire       nib_take  = user_project.u_top.nib_take;
  wire [2:0] state     = user_project.u_top.state;
`endif

  tt_um_koderchina_convCore user_project (

      // Include power ports for the Gate Level test:
`ifdef GL_TEST
      .VPWR(VPWR),
      .VGND(VGND),
`endif

      .ui_in  (ui_in),    // Dedicated inputs
      .uo_out (uo_out),   // Dedicated outputs
      .uio_in (uio_in),   // IOs: Input path
      .uio_out(uio_out),  // IOs: Output path
      .uio_oe (uio_oe),   // IOs: Enable path (active high: 0=input, 1=output)
      .ena    (ena),      // enable - goes high when design is selected
      .clk    (clk),      // clock
      .rst_n  (rst_n)     // not reset
  );

endmodule

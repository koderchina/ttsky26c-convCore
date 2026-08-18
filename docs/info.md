<!---

This file is used to generate your project datasheet. Please fill in the information below and delete any unused
sections.

You can also include images in this folder and reference them in the markdown. Each image must be less than
512 kb in size, and the combined size of all images must be less than 1 MB.
-->

## How it works

A programmable 3x3 convolution block: **conv → bias → ReLU → 2x2 max-pool**, on
4-bit signed data, with a configurable input geometry (height, width, input
channels, padding) and a programmable 3x3 kernel per input channel plus one
bias.

It computes **one output channel per pass**. An output channel is an
independent full convolution over all input channels, so nothing on-chip needs
the total channel count: program one channel's weights and bias, stream the
image, collect that channel's pooled feature map, then repeat for the next
channel and stack the maps in host software.

The whole thing is driven over **four wires, as an SPI mode-0 slave**. There
are no per-clock-cycle handshakes to drive, so a plain software SPI driver —
MCU, Zynq PS SPI, or the TT demo board — can run it with no glue logic.

### Pins

| Pin | Name | Direction | Meaning |
|---|---|---|---|
| `ui[0]` | SCK | in | SPI shift clock, mode 0 (CPOL=0, CPHA=0), MSB first |
| `ui[1]` | CS | in | Session enable, **active high** |
| `ui[2]` | MOSI | in | Serial data in |
| `uio[0]` | MISO | out | Serial data out; Hi-Z while CS is inactive |
| `uo[0]` | DONE | out | Frame complete — every pooled value has been read out |
| `uo[1]` | BUSY | out | A session is open |
| `uo[2]` | ERR | out | Last session used an unknown command |

SCK is not a clock domain: it is synchronised and edge-detected against the
system clock, so there is one clock tree and no CDC. That costs three interface
requirements, all of which a conventional SPI master meets:

- **`clk` at least 8x SCK** — ~2.5 MHz at the signed-off 20 MHz. Raising `clk`
  raises the ceiling proportionally. (The limit is the MISO turnaround: it
  updates 3 clk after the SCK falling edge, and the master samples it a half
  SCK period later.)
- **CS asserted a full SCK period before the first SCK edge, and held a full
  SCK period after the last.** Dropping CS immediately after the final bit
  loses that byte. Watch for this if you bit-bang CS from a GPIO.
- **SCK idles low, roughly 50% duty** — strict mode 0.

The session-open byte doubles as a check on the first of these: if the command
transfer returns anything other than `0x40`, your CS or SCK timing is out of
spec.

`DONE` / `BUSY` / `ERR` are the same bits the status byte carries, exposed as
levels so a host can poll or interrupt on them without clocking SPI.

### Sessions

A session is "CS held active". Its **first byte is a command**:

| Command | Payload | Meaning |
|---|---|---|
| `0x01` PROG | 29 bytes | Fill the config/weight/bias registers, in order from nibble address 0 |
| `0x02` STREAM | pixel bytes | Reset the datapath, then stream one frame; results come back on MISO |
| `0x03` RESET | — | Pulse the datapath reset and end the session; registers keep their contents |

Anything else raises ERR and the rest of the session is ignored.

### Every returned byte is a status byte

| Bit | Name | Meaning |
|---|---|---|
| 7 | OVAL | bits[3:0] carry a pooled value |
| 6 | RDY | the **next** transfer may carry a data byte |
| 5 | DONE | frame complete, all pooled values delivered |
| 4 | ERR | unknown command |
| 3:0 | value | pooled value, signed 4-bit, valid when OVAL = 1 |

The first byte of every session (returned during the command transfer) is
`0x40`.

**RDY is credit, not a level.** The byte the host receives during a transfer
was latched by the design before that transfer started, so it can only speak
for the transfer *after* it — which is exactly the next one the host gets to
decide. Send filler (`0x00`) whenever RDY is low; filler is discarded on-chip.

A host that ignores RDY and streams anyway will silently lose bytes and get a
corrupted frame: filler and pixel bytes are indistinguishable on the wire, so
this cannot be caught on-chip. Obeying RDY is one line of driver code.

Input stalls are real but rare: the datapath's output FIFO must be drained
before a new input column is accepted, and every transfer both delivers a pixel
byte and drains a pooled value, so the protocol mostly balances itself.

### Data format

Input bytes carry **two** 4-bit signed values, low nibble first — for both
register writes and pixels. Output carries **one** pooled value per byte, in
the low nibble of the status byte.

The register image is written in address order from 0, so the address never
crosses the pins:

```
nibble  0..19   config   H_IN, W_IN, IN_CHANNELS, PAD_W, PAD_H
                         4 nibbles each, little-endian
nibble 20..     weights  addr = 20 + ic*9 + kw*3 + tap   (tap 0 = newest sample)
nibble  ..      bias     a single register
```

57 nibbles = 29 bytes. Region boundaries are fixed by the compile-time envelope
(up to 4 input channels), not by the programmed channel count, so unused
channel slots are written with don't-care values.

Pixels are streamed **column-major, input-channel in the middle, row
innermost** — H_IN must be even so a byte never straddles a channel or column
boundary:

```
for col in 0..W_IN-1:
    for ic in 0..IN_CHANNELS-1:
        for row in 0,2,..H_IN-2:
            send byte {pix[row+1][ic][col], pix[row][ic][col]}
```

Pooled values come back column-major too: `pool_col` is the outer index.

## How to test

`cd test && make` runs the cocotb regression: zeros, random multi-channel
frames, back-to-back frames without reprogramming, the multi-output-channel
host loop, and a deliberately slow host that forces the output FIFO to back up.
`make GATES=yes` runs the same tests against the hardened netlist.

Against real hardware, the entire driver is this:

```c
#define OVAL 0x80
#define RDY  0x40
#define DONE 0x20

void program(const uint8_t *img) {          // img = 29 bytes
    cs(1);
    uint8_t st = xfer(0x01);                // CMD_PROG
    for (int i = 0; i < 29; i++) {
        while (!(st & RDY)) st = xfer(0x00);
        st = xfer(img[i]);
    }
    cs(0);
}

int run_frame(const uint8_t *px, int npx, int8_t *out) {
    int i = 0, o = 0;
    cs(1);
    uint8_t st = xfer(0x02);                // CMD_STREAM
    while (!(st & DONE)) {
        int send = (i < npx) && (st & RDY);
        uint8_t rx = xfer(send ? px[i] : 0x00);
        if (send) i++;
        if (rx & OVAL) out[o++] = ((int8_t)(rx << 4)) >> 4;   // sign-extend
        st = rx;
    }
    cs(0);
    return o;
}
```

Keep SCK at or below `clk/6`. Note that CS is **active high**: driving it from
a controller with an active-low chip select (such as the Zynq PS SPI hard IP)
needs an inverter, or a rebuild with `CS_ACTIVE_HIGH = 0`.

## External hardware

A microcontroller or FPGA board with an SPI master, plus one GPIO for CS if the
SPI controller's own chip select is active-low. No other external hardware.

"""
Switch the LightCrafter's LEDs fully off and back on, for dark frames.

Setting the LED current to 0 does NOT turn the LED off: on the LightCrafter
4500 the green current is 0.0181 x value + 0.3587 A, so 0 still drives about
0.36 A. Turning it off needs the DLPC350 "LED Enables" command (CMD2 0x1A,
CMD3 0x07). The dlpc350 library can read that setting but not write it, so
the write is sent here with the library's own packet builder.

If a program is killed while the LEDs are off, the previous setting is still
in captures/.led_enable_restore, and restore_if_needed() (called whenever the
DMD is opened) puts it back.
"""
import os
import time
from contextlib import contextmanager

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
RESTORE_FILE = os.path.join(FILE_DIR, "..", "captures", ".led_enable_restore")
ALL_OFF = 0x00          # manual control (bit 3 = 0), red/green/blue enables (bits 0-2) = 0


def get_led_enable(dmd):
    return int(dmd.getLEDOutputEnable())


def set_led_enable(dmd, value):
    pkt = dmd.buildPacket(0x1A, 0x07, data=[int(value) & 0xFF], readonly=0, reply=0)
    dmd.dlp_hid.write(pkt)


def restore_if_needed(dmd):
    """Put back an LED setting left off by an interrupted program. Returns True if it did."""
    if not os.path.exists(RESTORE_FILE):
        return False
    with open(RESTORE_FILE) as f:
        value = int(f.read().strip(), 0)
    set_led_enable(dmd, value)
    os.remove(RESTORE_FILE)
    print(f"Note: restored the DMD LED setting (0x{value:02x}) left off by an interrupted run.")
    return True


@contextmanager
def leds_off(dmd, settle_s=0.3):
    """Turn every LED off inside the block, then restore the previous setting."""
    previous = get_led_enable(dmd)
    os.makedirs(os.path.dirname(RESTORE_FILE), exist_ok=True)
    with open(RESTORE_FILE, "w") as f:
        f.write(f"0x{previous:02x}")
    set_led_enable(dmd, ALL_OFF)
    time.sleep(settle_s)
    try:
        yield previous
    finally:
        set_led_enable(dmd, previous)
        time.sleep(settle_s)
        if os.path.exists(RESTORE_FILE):
            os.remove(RESTORE_FILE)

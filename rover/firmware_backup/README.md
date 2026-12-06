# Firmware backups

The Arduino IDE compiles **every `.ino` file inside the sketch folder**
(`dsa\`), so these backups live one level up, outside the sketch.

| file | what it is |
|------|------------|
| `dsa_v1_remote_only.ino` | The original web-remote sketch: button pad, keyboard, dead-man switch, **instant stop** (no ramping), no `/drive`. Reconstructed exactly (its HTML block matches the current sketch byte-for-byte). |
| `dsa_v3_remote_smooth_follow.ino` | The current sketch: same remote UI **plus** smooth accel/stop, forward↔reverse debounce, and `/drive?l=&r=` for the follow service. |

## Restoring a version

1. Copy the backup over `dsa\dsa.ino` (the file must keep the name `dsa.ino`).
2. Open `dsa\dsa.ino` in the Arduino IDE and flash.

Do **not** copy a backup `.ino` into `dsa\` next to `dsa.ino` — the IDE would
merge them and you'd get duplicate function errors.

Note: the current sketch still serves the full remote at
`http://rover.local:4010/` and still handles `/cmd?c=w`. The follow feature only
added `/drive`; nothing was removed.

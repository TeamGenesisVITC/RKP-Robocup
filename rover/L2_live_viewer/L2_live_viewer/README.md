# Unitree L2 — Live 3D Map (portable)

A self-contained live viewer for the **Unitree 4D LiDAR L2**. Copy this whole
folder to any PC and it works — it reads the L2's raw UDP stream directly and
shows the point cloud in 3D in your browser. **No ROS, no WSL, no C++, no SDK
build, no `pip install`.** Pure-Python decode of the L2 protocol.

## What's in here
| File | Purpose |
|------|---------|
| `lidar_live.py` | The bridge — decodes the L2's UDP point stream and serves it + the page over HTTP. Pure Python standard library. |
| `map_3d.html` | The 3D viewer (Three.js). Live mode, colour by height/intensity, 5 s accumulate-and-reset, opens `.pcd` files. |
| `start.bat` | Windows: starts the bridge and opens the page. |
| `set_lidar_ip.bat` | Windows: auto-sets this PC's IP to `192.168.1.2` on the wired adapter the L2 is on (run once, needs admin). |
| `start.sh` | Linux/macOS launcher. |

## Requirements
- **Python 3** installed and on PATH. Windows: get it from
  <https://www.python.org/downloads/> and tick **"Add python.exe to PATH"**.
- The **L2 connected by Ethernet** (built-in port or a USB-to-Ethernet dongle)
  **and powered by its 12 V supply** — USB-C alone does **not** power the L2's
  network board.
- **Internet** on first open (the page loads the Three.js 3D library from a CDN).
  To run fully offline, see "Offline" below.

## Use it (Windows)
1. Plug the L2's Ethernet into this PC and give it **12 V power**.
2. Double-click **`set_lidar_ip.bat`** → approve the admin prompt. It finds the
   wired adapter the L2 is on, sets this PC to `192.168.1.2`, and pings the L2.
   You want to see **"SUCCESS: L2 is reachable."**
3. Double-click **`start.bat`**. A bridge window opens and your browser opens at
   <http://localhost:8098/>.
4. In the page: click **📡 Live → ▶ Connect**. The live cloud appears (~12 Hz).
   Tick **"Accumulate 5 s"** to build a denser map that refreshes every 5 s.

Stop it by closing the bridge window.

## Use it (Linux / macOS)
```bash
# set host IP on the wired interface the L2 is on (replace eth0):
sudo ip addr add 192.168.1.2/24 dev eth0
./start.sh          # opens http://localhost:8098/ ; then Live -> Connect
```

## Test without a LiDAR
```
python lidar_live.py --mock
```
Open <http://localhost:8098/> → Live → Connect to see a synthetic moving scan —
proves the pipeline on any machine.

## The L2 defaults (for reference)
L2 IP `192.168.1.62` · host/PC IP `192.168.1.2` · L2 sends UDP from port `6101`
to PC port `6201`. The L2 ships in **ENET + self-start**, so once it's powered
and linked it streams automatically — no command needed. Coordinate frame:
**+X front, +Y left, +Z up**.

## Troubleshooting — "no data"
- **`set_lidar_ip.bat` says no wired adapter is Up** → the L2 isn't linked:
  reseat the Ethernet in this PC and confirm **12 V power** (L2 spinning).
- **Set OK but L2 won't ping** → wrong cable/port or L2 not powered.
- **Page says "no bridge"** → the bridge window isn't running; run `start.bat`.
- **3D area blank / page won't load the library** → no internet; see Offline.

## Offline (optional)
The only internet need is the Three.js library loaded by `map_3d.html`. To run
with no internet, download these three files and drop them in `vendor/three/`,
then point the page's import map at them — ask and this can be pre-bundled.

## Save a map
`map_3d.html` → **📂 Open** loads any `.pcd` (ASCII or binary), e.g. clouds from
`capture_360.py` or Point-LIO, so you can review saved maps in the same viewer.

## Sideways / inverted mounts (auto-level + filters)

The L2 is a 360 deg x 90 deg **dome** scanner: it sees the hemisphere around its
dome axis. Mounted on its side (as on the rover mast) the map comes out rotated
90 deg and only covers one half-space. The bridge can level and frame it:

```
python lidar_live.py --udp --level --calibrate 3 --sensor-height 1.10 --yaw 90 \
    --z-min -0.2 --z-max 2.0 --max-range 12
```

| flag | meaning |
|------|---------|
| `--level` | rotate every point using the L2 IMU so +Z is world up |
| `--calibrate 3` | average stable IMU for 3 s, compute the leveling **once**, then freeze it; implies `--level` |
| `--level-live` | keep the old live EMA updates after calibration (comparison mode) |
| `--yaw` | heading offset (deg); **+ = left/CCW**, − = right/CW |
| `--sensor-height` | LiDAR height above the floor; shifts Z so the floor is 0 |
| `--z-min` / `--z-max` | obstacle height band (m); drops floor and ceiling |
| `--max-range` | drop returns beyond this distance |
| `--min-range` | drop the very near field |

During calibration, samples with `|a|` outside about `9.2..10.5 m/s^2` or with
high gyro are rejected, the accepted gravity vectors are averaged, and the
settled roll/pitch is printed with `calibration complete`. After that the
rotation is **frozen**, so mast vibration cannot keep wobbling the cloud.
`--calibrate 0` (the default) preserves the previous live-update behaviour;
`--level-live` keeps updating even after a timed calibration.

Yaw is **not** absolute in the IMU, so set `--yaw` once by looking at the map
(now easier: use the **⟲ 90° left / ⟳ 90° right** buttons under *Heading (yaw)*
in the 3D page to turn the live cloud without restarting, and **↻ Recalibrate
level** after remounting the LiDAR). `start.bat` / `start.sh` already pass
`--calibrate 3 --yaw 90`.

Limitation: leveling fixes the **orientation**, not the **coverage**. A sideways
mount still sees only its visible half-space; mount it dome-up for 360 deg.

## Switching the wired port (L2 vs office LAN)

One Ethernet port cannot serve both networks. Use:

- **`network_lidar.bat`** - static `192.168.1.2/24` for the L2 (direct cable or
  isolated switch), then `start.bat`.
- **`network_office.bat`** - DHCP for the office Ethernet.

The port was found connected to a Shure AV/PTP LAN (172.16.62.x), not the L2:
plug the L2's cable into this port directly. If office DHCP gives no address,
the office port needs a static config from IT.

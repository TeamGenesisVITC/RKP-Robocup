# RKP-Robocup

Everything Team Genesis (VIT Chennai) has built for RKP, our wheeled humanoid service robot, in one place. This is the repository we point to for RoboCup@Home.

Website: https://teamgenesisvitc.github.io/RKP-Robocup/

## What is here

| Folder | What it is | Where it came from |
|---|---|---|
| `rover/` | Person following on the mobile base: Intel D435 tracker (YOLO11, BoT-SORT, OSNet re-identification), Unitree L2 LiDAR bridge, camera and LiDAR fusion, follow policy, calibration tools, a 2D simulator, head and base firmware, and research notes | Working tree shared by the team, December 2026 |
| `vision_speech/` | Vision, speech and movement code for RKP | [TeamGenesisVITC/rkp](https://github.com/TeamGenesisVITC/rkp), history kept |
| `hri_voice/` | Real-time local voice and vision interaction stack (WebRTC, speech recognition, a local language model, text to speech, face identification) | [arahe-dev/robin-demo](https://github.com/arahe-dev/robin-demo), history kept |
| `website/` | Source of the team website (three.js scene, procedural robot models, build script) | New |
| `docs/` | The built website, served by GitHub Pages | Built from `website/` |

Each folder has its own README with setup and run instructions. Start with `rover/README.md` for the perception and following stack.

## Notes

- Model weights are not stored here. `yolo11n.pt` is downloaded by Ultralytics on first run.
- `rover/rkp_head/README.md` documents a default hotspot password for the head controller. Change it before using the robot in public.
- To rebuild the website: `cd website && node build-site.mjs`, then copy `site/` into `docs/`.

<div align="center">

# RKP
### Team Genesis · VIT Chennai

**A humanoid robot that listens, sees, and remembers.**

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Speech · Sarvam AI](https://img.shields.io/badge/Speech-Sarvam_AI-FF6B35)
![Vision · OpenCV](https://img.shields.io/badge/Vision-OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Prototype · Windows](https://img.shields.io/badge/Prototype-Windows-0078D4)
![Target · Jetson Orin](https://img.shields.io/badge/Target-Jetson_Orin-76B900?logo=nvidia&logoColor=white)

[Capabilities](#what-a-conversation-looks-like) · [Quick start](#run-on-windows) · [Project layout](#project-layout) · [Troubleshooting](#troubleshooting) · [Roadmap](#next-milestones)

</div>

---

RKP is a humanoid robot developed by Team Genesis at VIT Chennai. Its first working prototype runs on a laptop. You can talk to RKP in English or Hindi while it watches through a webcam, recognises familiar faces, and keeps track of notes and lists. The target onboard computer is an NVIDIA Jetson Orin.

## What a conversation looks like

| Scenario | What RKP can do |
| --- | --- |
| You switch languages | RKP replies in English by default. Start speaking in Hindi and it replies in Hindi. Switch back to English and it follows. |
| You change your mind mid-task | Say “Add batteries and tape to the demo list,” then “Actually, remove the tape.” The dialogue model interprets the correction using conversation context. You can also ask it to undo the last change. |
| You interrupt a long reply | Speak toward RKP while it is answering. You can look at its body or slightly to the side while your mouth remains visible. RKP uses echo cancellation and checks for visible mouth movement before stopping playback. |
| You call RKP while looking away | Say “R K P, can you hear me?” or “Can you hear me, R K P?” RKP replies “Yes, I can hear you.” It checks the phrase locally, even off camera. |
| A familiar person walks up | The webcam can recognise an enrolled face. When the speaker match is clear, RKP can address that person by name. |
| Someone new walks up alone | RKP can greet the visitor, ask their name, and offer to remember them. After confirmation, it saves a face profile locally for future visits. |
| Two or more people are in frame | RKP accepts a regular turn when it hears speech and finds one visible person with mouth movement whose head is oriented toward the robot. Take turns speaking so it can associate the audio with one person. |

RKP can vary its delivery to sound warmer, calmer, or more upbeat. Treat this as a choice of speaking style. A reply’s tone does not establish how the person feels.

## Software and hardware

| Component | Role |
| --- | --- |
| Python 3.11 | Runs the combined speech and vision application |
| Sarvam AI | Cloud speech-to-text, conversational responses, and text-to-speech |
| WebRTC AEC3 | Reduces the robot’s playback in the mic signal before voice detection and transcription |
| WebRTC VAD | Detects speech and silence to decide when a turn has ended |
| Vosk | Checks for the off-camera call phrase locally. The English model downloads once on the first voice launch. |
| OpenCV with YuNet and SFace | Detects faces and matches them against locally enrolled profiles |
| SQLite | Stores face profiles and the project notebook locally |
| Webcam, microphone, and headphones or speakers | Inputs and audio output for the laptop prototype |

A regular RGB webcam is enough for face recognition. Depth and LiDAR are planned for estimating distance, following people, and navigating around obstacles.

## Run on Windows

### 1. Set up Sarvam AI

1. Sign in to the [Sarvam dashboard](https://indus.sarvam.ai/).
2. Open the API keys section and create a key. If you already have one, use it.
3. Keep the key available for the launch prompt. The app also supports the `SARVAM_API_KEY` environment variable. Keep the actual key out of Git.
4. Check usage and remaining credits in the dashboard when testing. Spoken conversations make API requests and require internet access.

The Sarvam models run through the API. The OpenCV face models (`yunet.onnx` and `sface.onnx`) are included in this repository and run locally. See the [Sarvam developer quickstart](https://docs.sarvam.ai/api/getting-started/quickstart) for account and API setup.

### 2. Install the project

If you already have the project open in PowerShell, enter `rkp_vision_and_speech` before running the virtual environment commands. For a fresh checkout of the repository, run:

```powershell
git clone git@github.com:TeamGenesisVITC/rkp.git
cd rkp\rkp_vision_and_speech
```

From `rkp_vision_and_speech` (the folder containing `Run_RKP.cmd`), run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Run_RKP.cmd
```

Enter your Sarvam key if prompted. Allow camera and microphone access. Wait for the webcam preview to open, then look toward the robot and say **“Hey RKP, how are you?”** The first voice launch downloads about 40 MB for off-camera calls.

### 3. Try a first demo

1. **Test conversation and memory.** Say “Make a list for tomorrow’s robot demo. We need a charger, tape, and batteries.” Then say “Actually, we already have tape. What’s left?”
2. **Test the language switch.** Ask “कल के डेमो के लिए क्या-क्या चाहिए?” Then say “Okay, read that back in English.”
3. **Test recognition.** Have one new person stand in view, introduce themselves when prompted, and confirm enrollment. Have them leave the frame and return before trying with two people.

## Project layout

All speech and vision application files and face models live in [`rkp_vision_and_speech/`](rkp_vision_and_speech/). Run the commands below from that folder. The project README and `.gitignore` remain at the repository root.

| Path | Purpose |
| --- | --- |
| `rkp_vision_and_speech/genesis.py` | Microphone input, turn detection, playback, interruptions, and the combined conversation loop |
| `rkp_vision_and_speech/dialogue.py` | Sarvam dialogue, reply language and style, and notebook updates |
| `rkp_vision_and_speech/rkp_room.py` | Face detection, recognition, guest enrollment, and likely-speaker estimation |
| `rkp_vision_and_speech/rkp_call.py` | Local detection of the off-camera call phrase |
| `rkp_vision_and_speech/yunet.onnx` | OpenCV YuNet face detection model |
| `rkp_vision_and_speech/sface.onnx` | OpenCV SFace face recognition model |
| `rkp_vision_and_speech/requirements.txt` | Python dependencies for the combined build |
| `rkp_vision_and_speech/Run_RKP.cmd` | Windows launcher for speech and vision together |

> `build_patch.py` and `fix_rkp_guest.py` are historical patch helpers. The current application already includes those changes; launch it with `Run_RKP.cmd`.

## Troubleshooting

- **Python 3.11 cannot be found.** Run `py -0p` to list installed versions. If 3.11 is missing, install Python 3.11 and reopen PowerShell.
- **RKP cuts you off during a pause.** Try a longer silence threshold with `.\.venv\Scripts\python.exe genesis.py --pause-ms 1200`. A longer threshold also makes RKP wait longer before replying.
- **RKP ignores speech.** You can look down at RKP’s body while talking. The camera checks whether your face is turned sideways and whether your mouth is moving. It needs a clear enough view of both eyes and your mouth. If you are looking away or out of frame, say “R K P, can you hear me?” or “Can you hear me, R K P?” with the letters spoken individually. If the offline model could not download, reconnect to the internet and restart RKP.
- **You want to test the camera or call phrase without an API key.** Run `.\Run_RKP.cmd --offline`. The preview shows whether a face is oriented toward RKP, and the terminal reports when speech is accepted. The call reply plays locally. General conversation requires Sarvam access.
- **RKP hears its own voice.** Check that startup says `Echo cancellation enabled.` Ask for a long reply and stay quiet to check for false interruptions, then say “Wait, add batteries” during another reply and check that RKP hears the whole phrase. If playback still triggers interruptions, lower the speaker volume and angle the mic away from the speaker.
- **The microphone and speaker cannot open together.** Echo cancellation uses a shared 16 kHz stream. Run `--devices` and choose input and output devices under the same audio host API. The default Windows MME devices are a good starting point. With headphones, use `--no-aec` to open separate input and output streams.
- **A face is recognised but the speaker is unconfirmed.** Recognition answers “Who is visible?” Speaker estimation answers “Who spoke?” Test with one face in good light, then add a second person and take turns speaking.
- **You want to isolate a speech issue.** Run `.\.venv\Scripts\python.exe genesis.py --text` to test dialogue without the microphone or camera. Use `--devices` to list audio devices.

### Useful launch options

```powershell
.\Run_RKP.cmd --text                  # Type a conversation without microphone or camera
.\Run_RKP.cmd --devices               # List audio input and output devices
.\Run_RKP.cmd --input 1 --output 3    # Select device IDs from the device list
.\Run_RKP.cmd --pause-ms 1200          # Allow longer pauses before replying
.\Run_RKP.cmd --no-aec                 # Disable echo cancellation when using headphones
.\Run_RKP.cmd --offline                # Test the camera and call phrase without Sarvam
.\Run_RKP.cmd --show                   # Display the saved local notebook
```

Press **Ctrl+C** in the terminal to end the session. Device IDs above are examples; choose IDs available on your machine.

## Data and credentials

Face matching and the off-camera call run locally. This repository excludes local face embeddings (`*.npy`), face and notebook databases (`*.sqlite3`), virtual environments, and backup folders through `.gitignore`. The application creates fresh local databases when needed. Keep enrolled face profiles, notebook databases, `.env` files, and API keys out of commits. Sarvam processes microphone audio for camera-approved turns and the text for general dialogue and voice synthesis. When relevant, conversation context can include a recognised name or notebook entry.

## Next milestones

- Test acoustic echo cancellation with the robot’s own speakers and microphone on Jetson Orin.
- Add full-body detection and tracking so RKP can keep track of a person who turns away from the camera.
- Integrate depth for following distance and LiDAR for obstacle detection.
- Validate the combined build on Jetson Orin, then integrate motion control and ROS 2 navigation.

---

<div align="center">
Built by <strong>Team Genesis</strong> at <strong>VIT Chennai</strong>.<br>
Laptop prototype today. Jetson Orin integration ahead.
</div>

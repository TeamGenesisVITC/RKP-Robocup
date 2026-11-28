from pathlib import Path
import shutil
from datetime import datetime

root = Path.cwd()
files = ("genesis.py", "dialogue.py", "rkp_room.py")
if not all((root / f).is_file() for f in files):
    raise SystemExit("Open PowerShell in the combined folder containing Run_RKP.cmd.")
src = {f: (root / f).read_text(encoding="utf-8-sig") for f in files}
if "def newcomer_greeting(" in src["rkp_room.py"]:
    raise SystemExit("This patch is already installed.")

def change(file, old, new):
    if src[file].count(old) != 1:
        raise SystemExit(f"Different starter version in {file}. No files changed.")
    src[file] = src[file].replace(old, new, 1)

# Decide whether to greet from stable camera observations, independently of speech.
change("rkp_room.py", "    def enrollment(self, words, scene):", '''
    def newcomer_greeting(self, now, can_speak):
        with self.lock:
            if not self.history or now - self.history[-1][0] > 0.7:
                return None
            latest = self.history[-1][1]
            if not latest:
                if getattr(self, "_empty_since", None) is None:
                    self._empty_since = now
                if now - self._empty_since >= 8:
                    self._guest_greeted = False
                return None
            self._empty_since = None
            if not can_speak or getattr(self, "_guest_greeted", False) or self.pending:
                return None
            recent = [(ts, rows) for ts, rows in self.history if now-ts <= 2.5]
            if len(recent) < 6 or recent[-1][0] - recent[0][0] < 2:
                return None
            if len(latest) != 1:
                return None
            track, name, _ = latest[0]
            if track is None or name is not None:
                return None
            if not all(len(rows) == 1 and rows[0][0] == track and rows[0][1] is None
                       for _, rows in recent):
                return None
            self._guest_greeted = True
            return "Hey, I don't think we've met. What's your name?"

    def enrollment(self, words, scene):''')

# Gate the proactive greeting on microphone silence, completed replies and idle playback.
change("genesis.py", "        self.generation = 0",
       "        self.generation = 0\n        self.finished_turn = 0")
change("genesis.py", "    def current(self, turn):", '''
    def finished(self, turn):
        with self.condition:
            if turn == self.generation:
                self.finished_turn = turn

    def idle_turn(self):
        with self.condition:
            if self.finished_turn == self.generation and not self.buffer:
                return self.generation
            return None

    def current(self, turn):''')
change("genesis.py", "            started = time.monotonic()",
       "            started = time.monotonic()\n            sent_for_speech = False")
change("genesis.py", "                    replies.put((turn, reply, language, delivery, ended, finished, stages))",
       "                    sent_for_speech = True\n                    replies.put((turn, reply, language, delivery, ended, finished, stages))")
change("genesis.py", '                print("Turn failed:", exc, flush=True)',
       '                print("Turn failed:", exc, flush=True)\n            finally:\n                if not sent_for_speech:\n                    player.finished(turn)')
change("genesis.py", '                    print("Speech playback failed:", exc, flush=True)',
       '                    print("Speech playback failed:", exc, flush=True)\n            finally:\n                player.finished(turn)')
change("genesis.py", "    preroll = deque(maxlen=15)",
       "    next_guest_check = 0.0\n    preroll = deque(maxlen=15)")
change("genesis.py", "                    onset.append(voiced)", '''                    onset.append(voiced)
                    now = time.monotonic()
                    if now >= next_guest_check:
                        next_guest_check = now + 0.25
                        idle_turn = player.idle_turn()
                        greeting = room.newcomer_greeting(now, idle_turn is not None and not any(onset))
                        if greeting:
                            print("RKP:", greeting, flush=True)
                            replies.put((idle_turn, greeting, "en-IN", "warm", now, now, "new guest"))''')

# Give chat only the visual information needed for this question. Never send the
# internal status sentence as conversational material.
change("dialogue.py", "        context = {", '''        import re
        asks_about_view = bool(re.search(
            r"\\b(see|visible|recognize|recognise|in (the )?(frame|room)|on camera|"
            r"who('s| is) (here|there|with me)|who am i)\\b|दिख|पहचान|कौन है|kaun hai|dikh",
            words, re.I))
        camera = {}
        if scene and scene.get("speaker"):
            camera["likely_speaker_name"] = scene["speaker"]
        if scene and asks_about_view:
            camera["visible_people"] = scene.get("visible", [])
        context = {''')
change("dialogue.py", '"camera_this_turn": scene,', '"camera_this_turn": camera,')
start = src["dialogue.py"].find("Use camera_this_turn only for the current turn.")
end_marker = "Avoid claiming a profile was saved or deleted."
end = src["dialogue.py"].find(end_marker, start)
if start < 0 or end < 0:
    raise SystemExit("Different camera prompt version. No files changed.")
src["dialogue.py"] = (src["dialogue.py"][:start] + '''Answer ordinary greetings and questions naturally.
Use a personal name to address the current speaker only when camera_this_turn has
likely_speaker_name. A previously used name is not evidence for this turn.
If that field is absent, just answer without a name. Never volunteer commentary about
speaker confidence, signal quality, detection, camera status, or speaking louder.
When explicitly asked who is visible, report visible_people if available. A visible
person need not be the speaker. When asked directly who spoke and there is no
speaker name, say briefly that you could not tell. A separate controller handles
face enrollment. Shared notebook entries should contain shared tasks and facts.'''
    + src["dialogue.py"][end+len(end_marker):])

for f in files:
    compile(src[f], f, "exec")
backup = root / ("before_guest_fix_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
backup.mkdir()
for f in files:
    shutil.copy2(root / f, backup / f)
for f in files:
    (root / f).write_text(src[f], encoding="utf-8")
print("Patched. Start Run_RKP.cmd. Backups:", backup)

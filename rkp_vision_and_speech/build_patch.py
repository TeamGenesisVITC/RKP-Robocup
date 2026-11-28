from pathlib import Path

def change(text, before, after):
    if text.count(before) != 1:
        raise SystemExit("Starter version mismatch. Use the latest Genesis_Voice_Starter first.")
    return text.replace(before, after, 1)

p = Path("genesis.py")
s = p.read_text(encoding="utf-8-sig")
s = change(s, "    player = Playback()", "    from rkp_room import Room\n    room = Room()\n    player = Playback()")
s = change(s, "                words, lang = api.hear(pcm)",
           "                scene = room.scene(ended, pcm)\n                words, lang = api.hear(pcm)")
s = change(s, "                reply, language, delivery = dialogue.turn(words, cue, detected_language=lang)",
"""                social = room.enrollment(words, scene)
                if social:
                    reply, language, delivery = social, "en-IN", "warm"
                else:
                    reply, language, delivery = dialogue.turn(words, cue, detected_language=lang, scene=scene)
                print("Camera:", scene["visible"], "| likely speaker:", scene["speaker"] or "unconfirmed", flush=True)""")
p.write_text(s, encoding="utf-8")

p = Path("dialogue.py")
s = p.read_text(encoding="utf-8-sig")
s = change(s, "def turn(self, words, cue=None, detected_language=None):",
           "def turn(self, words, cue=None, detected_language=None, scene=None):")
s = change(s, '"user": words, "detected_language": detected_language,',
           '"camera_this_turn": scene, "user": words, "detected_language": detected_language,')
s = change(s, "Respond to the current user message.", """Respond to the current user message.
Use camera_this_turn only for the current turn. The visible list says who is in view.
Only address a person by name if speaker contains a name. An unrecognized guest
can be greeted warmly without a name. When a guest asks to enroll, suggest saying
'My name is ...' while alone in view. The enrollment controller confirms the save.
If asked who is visible, describe that list, including unknown guests. If status
says camera offline or speaker uncertain, do not invent an identity. Multiple
visible people do not imply multiple speakers. Never attribute earlier turns to the
current speaker without evidence. The notebook is shared project memory: only save
shared project facts and tasks. Do not save personal preferences about individual
people in this notebook. Avoid claiming a profile was saved or deleted.""")
p.write_text(s, encoding="utf-8")

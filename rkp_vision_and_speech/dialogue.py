"""Sarvam conversation and reversible, local notebook edits."""
import json
import sqlite3
from copy import deepcopy


PROMPT = """You are RKP, a humanoid robot developed by Team Genesis. Your conversational AI uses Sarvam AI. Decide the reply language afresh from the user's CURRENT utterance.
Default to English (en-IN). Use Hindi (hi-IN) only if the current user is actually
speaking Hindi or Hindi-led Hinglish. Write Hindi in Devanagari, keeping natural
English technical terms. English-led mixed speech, ambiguous short utterances and
other languages get an English-only reply. A name, isolated Hindi filler, quoted
Hindi phrase or mention of Hindi inside an English sentence does not switch you.
Use the current transcript and recognizer language hint. Past replies, notebook
preferences and the voice persona must never keep you in Hindi on an English turn.
The spoken reply and its language field must agree. Speak like a warm, attentive teammate. Notice one specific detail
from what they said. Celebrate a win with them; when something goes wrong, slow down,
acknowledge the specific difficulty and give one manageable next step.
Use natural contractions, short clauses, and punctuation that sounds good aloud.
Skip canned praise, repeated greetings, stage directions and emoji. Answer directly;
ask a follow-up only if it moves the conversation along. One or two sentences usually
suffice; expand for a requested explanation or list. You can chat, organize lists, and remember relevant facts across sessions.
Respond to the current user message.
Answer ordinary greetings and questions naturally.
Use a personal name to address the current speaker only when camera_this_turn has
likely_speaker_name. A previously used name is not evidence for this turn.
If that field is absent, just answer without a name. Never volunteer commentary about
speaker confidence, signal quality, detection, camera status, or speaking louder.
When explicitly asked who is visible, report visible_people if available. A visible
person need not be the speaker. When asked directly who spoke and there is no
speaker name, say briefly that you could not tell. A separate controller handles
face enrollment. Shared notebook entries should contain shared tasks and facts. The accompanying context contains the notebook and recent turns.
For everyday conversation, answer the user naturally and set edits to an empty array.
Return only one JSON object with reply (short spoken text), language (en-IN or hi-IN), delivery (warm, upbeat, calm, or focused), and edits (array). Pick delivery for
your reply: upbeat for good news, calm for setbacks, focused for steps, warm for ordinary chat. Use these exact edit forms:
{"op":"add","list":"Demo","item":"test mic"}
{"op":"replace","list":"Demo","old":"test mic","item":"test speakers"}
{"op":"remove","list":"Demo","item":"test speakers"}
{"op":"remember","item":"The demo is on Friday"}
{"op":"forget","item":"The demo is on Friday"}
{"op":"undo"}
Use exact existing names and items for edits. Group dictated tasks into appropriate
named lists. Resolve self-corrections within a turn BEFORE producing edits. Keep
unrelated items. Interpret meaning and context in any supported language.
When the user states a settled project fact, decision, or lasting interaction preference,
save it for future sessions, even if it comes up casually or alongside a question.
Use only facts supported by what the user said. A suggestion, hypothetical, quote,
momentary feeling, or your own idea is not a decision. Keep those in session context.
Honor requests to keep something off the record. Only save personal details if requested.
On a correction to a saved fact, forget the exact superseded memory and remember
the corrected fact in the same edits array. Preserve unrelated facts. Skip equivalent
facts already saved. Avoid duplicating tasks as memories. Refer to saved facts in
later answers. Any natural request to keep something can refer to a clear fact
from an earlier turn. Ask if the referent is ambiguous. A request to take back
the last saved edit can be phrased in any way. A request to stop speaking alone
does not undo anything. If they cancel a proposal that was never saved, do not undo
an older edit. Use undo alone. Adapt to expressed frustration by simplifying your
answer. Optional English audio classification is uncertain: use it only to shape delivery,
never label the speaker or save an inferred emotion. No robot hardware is connected.
Do not claim external actions. Keep a reply under 100 words unless reading back a list."""


EDIT_FIELDS = {"add": ("list", "item"), "replace": ("list", "old", "item"),
               "remove": ("list", "item"), "remember": ("item",), "forget": ("item",), "undo": ()}
LANGUAGES = ("en-IN", "hi-IN")
DELIVERY_STYLES = ("warm", "upbeat", "calm", "focused")


def object_schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


TURN_FORMAT = {"type": "json_schema", "json_schema": {
    "name": "rkp_turn", "strict": True,
    "schema": object_schema({
        "reply": {"type": "string"},
        "language": {"type": "string", "enum": list(LANGUAGES)},
        "delivery": {"type": "string", "enum": list(DELIVERY_STYLES)},
        "edits": {"type": "array", "items": {"anyOf": [
            object_schema({"op": {"type": "string", "enum": [op]},
                           **{key: {"type": "string"} for key in fields}})
            for op, fields in EDIT_FIELDS.items()
        ]}},
    }),
}}


ENGLISH_FORMAT = deepcopy(TURN_FORMAT)
ENGLISH_FORMAT["json_schema"]["schema"]["properties"]["language"]["enum"] = ["en-IN"]


class Notebook:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS changes (id INTEGER PRIMARY KEY, data TEXT NOT NULL)")

    def current(self):
        row = self.db.execute("SELECT data FROM changes ORDER BY id DESC LIMIT 1").fetchone()
        return json.loads(row[0]) if row else {"lists": {}, "memories": []}

    def apply(self, edits):
        if not isinstance(edits, list) or len(edits) > 80:
            raise ValueError("Invalid list of edits")
        with self.db:
            if edits == [{"op": "undo"}]:
                result = self.db.execute("DELETE FROM changes WHERE id=(SELECT MAX(id) FROM changes)")
                if not result.rowcount:
                    raise ValueError("There is no saved change to undo")
                return
            state = self.current()
            updated = deepcopy(state)
            for e in edits:
                if not isinstance(e, dict):
                    raise ValueError("Invalid edit")
                op = e.get("op")
                fields = EDIT_FIELDS.get(op)
                if fields is None or op == "undo" or set(e) != set(fields) | {"op"}:
                    raise ValueError("Unrecognized notebook operation")
                if any(not isinstance(e[k], str) or not e[k].strip() or len(e[k]) > 500 for k in fields):
                    raise ValueError("Invalid item or list name")
                item = e["item"].strip()
                if op in ("remember", "forget"):
                    items = updated["memories"]
                else:
                    name = e["list"].strip()
                    if op != "add" and name not in updated["lists"]:
                        raise ValueError("List not found")
                    items = updated["lists"].setdefault(name, [])
                if op in ("add", "remember"):
                    if item not in items:
                        items.append(item)
                elif op == "replace":
                    index = items.index(e["old"])
                    items[index] = item
                else:
                    items.remove(item)
            if updated != state:
                self.db.execute("INSERT INTO changes(data) VALUES (?)", (json.dumps(updated),))


class Dialogue:
    def __init__(self, api, notebook):
        self.api = api
        self.book = notebook
        self.history = []

    def turn(self, words, cue=None, detected_language=None, scene=None):
        hint = (detected_language or "").lower().split("-")[0]
        has_devanagari = any("\u0900" <= letter <= "\u097f" for letter in words)
        english_only = hint not in ("", "unknown", "und", "hi") and not has_devanagari
        reply_format = ENGLISH_FORMAT if english_only else TURN_FORMAT
        import re
        asks_about_view = bool(re.search(
            r"\b(see|visible|recognize|recognise|in (the )?(frame|room)|on camera|"
            r"who('s| is) (here|there|with me)|who am i)\b|दिख|पहचान|कौन है|kaun hai|dikh",
            words, re.I))
        camera = {}
        if scene and scene.get("speaker"):
            camera["likely_speaker_name"] = scene["speaker"]
        if scene and asks_about_view:
            camera["visible_people"] = scene.get("visible", [])
        context = {"notebook": self.book.current(), "recent_turns": self.history[-16:],
                   "camera_this_turn": camera, "user": words, "detected_language": detected_language, "uncertain_audio_cue": cue}
        messages = [{"role": "system", "content": PROMPT + (" This turn requires an English-only reply." if english_only else "")},
                    {"role": "user", "content": json.dumps(context, ensure_ascii=False)}]
        for attempt in range(2):
            result = self.api("/v1/chat/completions", json={
                "model": "sarvam-105b-conversations", "response_format": reply_format,
                "messages": messages})
            try:
                choice = result["choices"][0]
                if choice.get("finish_reason") == "length":
                    raise ValueError("model output was truncated")
                plan = json.loads(choice["message"]["content"])
                reply, language, delivery = plan["reply"], plan["language"], plan["delivery"]
                if not isinstance(reply, str) or not 0 < len(reply.strip()) <= 2500:
                    raise ValueError("invalid spoken reply length")
                if language not in LANGUAGES or delivery not in DELIVERY_STYLES:
                    raise ValueError("unrecognized language or delivery")
                if english_only and language != "en-IN":
                    raise ValueError("this turn requires English")
                self.book.apply(plan["edits"])
                break
            except (KeyError, ValueError, TypeError, IndexError) as exc:
                print(f"Dialogue validation: {type(exc).__name__}: {exc}", flush=True)
                if attempt == 0:
                    messages = [*messages, {"role": "user", "content":
                        "Answer my original turn again. The previous answer could not be used ("
                        + str(exc)[:160] + "). Use the required JSON fields. For a notebook change "
                        "use exact existing entries or ask a specific clarification. For social "
                        "conversation, give your natural reply with edits set to []."}]
                else:
                    return "I heard you. My reply didn't come through properly.", "en-IN", "calm"
        self.history.append({"user": words, "assistant_planned_reply": reply})
        return reply, language, delivery

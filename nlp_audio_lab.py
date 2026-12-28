#!/usr/bin/env python3
"""
nlp_audio_lab.py - procedural NLP-style audio generator + blinded single-subject trial harness.

Deps: numpy (required). Recommended: edge-tts + ffmpeg. Fallbacks: pyttsx3, espeak-ng, macOS say.

This is a self-experiment tool, not a medical or therapeutic device.
The sham arm exists so you can measure what, if anything, this does for you.
"""
from __future__ import annotations
import argparse, asyncio, csv, hashlib, importlib.util, inspect, json, random, shutil, subprocess, sys, tempfile, wave
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np

SR = 44100
GRN, RST, YEL, BLD = "\033[32m", "\033[0m", "\033[33m", "\033[1m"
def say(m): print(f"{GRN}==>{RST} {m}")
def warn(m): print(f"{YEL}warning:{RST} {m}")

# ---------------- DSP ----------------
def db(x): return 10.0 ** (x / 20.0)
def sil(s): return np.zeros((int(s * SR), 2), dtype=np.float32)
def mono2st(x): return np.column_stack([x, x]).astype(np.float32)

def fade(x, fin=2.0, fout=5.0):
    n = len(x); x = x.copy()
    a, b = min(int(fin * SR), n), min(int(fout * SR), n)
    if a: x[:a] *= (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a)))[:, None]
    if b: x[-b:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, b)))[:, None]
    return x

def rms(x): return float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12))
def set_rms(x, target): return x * (db(target) / max(rms(x), 1e-9))
def soft(x, ceil=0.92): return (np.tanh(x / ceil) * ceil).astype(np.float32)

def spec_shape(x, tilt=0.0, lp=None, hp=None):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR)
    if tilt: X *= 1.0 / np.maximum(f, 1.0) ** tilt
    if lp: X *= 1.0 / (1.0 + (f / lp) ** 4)
    if hp: X *= (f ** 2) / (f ** 2 + hp ** 2)
    y = np.fft.irfft(X, len(x))
    return y / (np.max(np.abs(y)) + 1e-9)

def noise(n, rng, kind="pink"):
    w = rng.standard_normal(n)
    if kind == "pink": y = spec_shape(w, tilt=0.5, lp=1200)
    elif kind == "brown": y = spec_shape(w, tilt=1.0, lp=500)
    else: y = w / (np.max(np.abs(w)) + 1e-9)
    return y.astype(np.float32)

def noise_bed(n, rng, kind="pink"):
    block, xf = 60 * SR, SR // 2
    out = np.zeros(n, np.float32); pos = 0
    while pos < n:
        take = min(block, n - pos)
        extra = xf if pos + take < n else 0
        blk = noise(take + extra, rng, kind)
        if pos > 0:
            w = np.linspace(0, 1, xf, dtype=np.float32)
            blk[:xf] = out[pos:pos + xf] * (1 - w) + blk[:xf] * w
        end = min(pos + take + extra, n)
        out[pos:end] = blk[:end - pos]; pos += take
    return out

def bed_chunk(m, offset, total, sp, rng):
    t = (offset + np.arange(m, dtype=np.float64)) / SR
    T = max(total / SR, 1e-9)
    b0, b1 = sp.beat; fc = sp.carrier
    if sp.iso:
        gate = (0.5 - 0.5 * np.cos(2 * np.pi * (b0 * t + (b1 - b0) * t * t / (2 * T)))) ** 4
        bed = mono2st(np.sin(2 * np.pi * fc * t) * gate) * db(sp.beat_db)
    else:
        phL = 2 * np.pi * fc * t
        phR = 2 * np.pi * ((fc + b0) * t + (b1 - b0) * t * t / (2 * T))
        bed = np.column_stack([np.sin(phL), np.sin(phR)]).astype(np.float32) * db(sp.beat_db)
    bed += mono2st(noise_bed(m, rng, sp.noise_kind)) * db(sp.noise_db)
    if sp.chord:
        pL = np.zeros(m); pR = np.zeros(m)
        for i, f in enumerate(sp.chord):
            lfo = 0.6 + 0.4 * np.sin(2 * np.pi * (0.05 + 0.013 * i) * t + i * 1.7)
            pL += (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * 2 * f * t + 0.5)) * lfo
            lfoR = 0.6 + 0.4 * np.sin(2 * np.pi * (0.05 + 0.013 * i) * t + i * 1.7 + 0.9)
            pR += (np.sin(2 * np.pi * f * 1.0015 * t) + 0.35 * np.sin(2 * np.pi * 2 * f * 1.0015 * t + 0.5)) * lfoR
        bed += np.column_stack([pL, pR]).astype(np.float32) * db(sp.pad_db) / (2 * len(sp.chord))
    return bed.astype(np.float32)

def build_bed(n, sp, rng):
    block, xf = 60 * SR, SR // 2
    out = np.zeros((n, 2), np.float32); pos = 0
    while pos < n:
        take = min(block, n - pos)
        extra = xf if pos + take < n else 0
        blk = bed_chunk(take + extra, pos, n, sp, rng)
        if pos > 0:
            w = np.linspace(0, 1, xf, dtype=np.float32)[:, None]
            blk[:xf] = out[pos:pos + xf] * (1 - w) + blk[:xf] * w
        end = min(pos + take + extra, n)
        out[pos:end] = blk[:end - pos]; pos += take
    return out

def chime(f=660.0, dur=2.5):
    t = np.arange(int(dur * SR)) / SR
    env = np.exp(-t * 2.2)
    y = (np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * f * 2.01 * t) + 0.25 * np.sin(2 * np.pi * f * 3.02 * t)) * env
    return mono2st((y * 0.5 / (np.max(np.abs(y)) + 1e-9)).astype(np.float32))

def sweep(rng, dur=0.8):
    n = int(dur * SR)
    x = spec_shape(rng.standard_normal(n), lp=3000, hp=300)
    x = (x * np.sin(np.linspace(0, np.pi, n)) ** 2).astype(np.float32)
    pan = np.linspace(0, 1, n, dtype=np.float32)
    return np.column_stack([x * (1 - pan) * 1.2, x * pan * 1.2])

def overlay(dst, src, at, gain=1.0):
    a = int(at); b = min(a + len(src), len(dst))
    if b > a: dst[a:b] += src[:b - a] * gain

def duck(music, voice, depth=0.7):
    win = SR // 20
    m = np.mean(voice.astype(np.float64) ** 2, axis=1)
    k = max(len(m) // win, 1)
    e = np.sqrt(m[:k * win].reshape(k, win).mean(1))
    e = np.repeat(e, win)
    if len(e) < len(m): e = np.pad(e, (0, len(m) - len(e)), mode="edge")
    N = SR // 2
    sm = np.convolve(e, np.hanning(N) / (N / 2), mode="same")
    if sm.max() > 0: sm /= sm.max()
    g = 1.0 - depth * np.clip(sm * 1.6, 0, 1)
    return music * g[:, None].astype(np.float32)

def room(v, wet=0.10):
    def d(x, k): return np.concatenate([np.zeros(k, np.float32), x[:-k]])
    return np.column_stack([v + wet * d(v, int(0.019 * SR)), v + wet * d(v, int(0.023 * SR))])

def write_wav(path, x):
    xi = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(xi.tobytes())

# ---------------- TTS ----------------
def pick_backend(pref):
    ff = shutil.which("ffmpeg"); avail = []
    if importlib.util.find_spec("edge_tts") and ff: avail.append("edge")
    if importlib.util.find_spec("pyttsx3"): avail.append("pyttsx3")
    if shutil.which("espeak-ng"): avail.append("espeak")
    if shutil.which("say"): avail.append("say")
    if pref:
        if pref not in avail: sys.exit(f"backend '{pref}' unavailable. available: {avail or 'none'}")
        return pref
    if not avail: sys.exit("No TTS backend found. Install: pip install numpy edge-tts, plus ffmpeg.")
    return avail[0]

class TTS:
    def __init__(self, backend, voice, cache: Path):
        self.backend, self.voice, self.cache = backend, voice, cache
        self.ffmpeg = shutil.which("ffmpeg")
        cache.mkdir(parents=True, exist_ok=True)

    def synth(self, text, rate=0, pitch=0, vol=0):
        key = hashlib.sha1(json.dumps([self.backend, self.voice, text, rate, pitch, vol]).encode()).hexdigest()[:20]
        f = self.cache / f"{key}.f32"
        if f.exists(): return np.fromfile(f, dtype=np.float32)
        raw = getattr(self, f"_{self.backend}")(text, rate, pitch, vol)
        raw = (raw / (np.max(np.abs(raw)) + 1e-9) * 0.9).astype(np.float32)
        raw.tofile(f)
        return raw

    def _decode(self, path):
        if self.ffmpeg:
            p = subprocess.run([self.ffmpeg, "-v", "error", "-i", str(path),
                                "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], capture_output=True)
            if p.returncode != 0: raise RuntimeError(p.stderr.decode()[:300])
            return np.frombuffer(p.stdout, dtype=np.float32).copy()
        with wave.open(str(path), "rb") as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
            r = w.getframerate()
        if r != SR:
            x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * SR / r)), np.arange(len(x)), x).astype(np.float32)
        return x

    def _edge(self, text, rate, pitch, vol):
        import edge_tts
        async def run(out):
            desired = dict(text=text, voice=self.voice, rate=f"{rate:+d}%",
                           pitch=f"{pitch:+d}Hz", volume=f"{vol:+d}%")
            sig = inspect.signature(edge_tts.Communicate)  # version-agnostic kwarg filtering
            kw = {k: v for k, v in desired.items() if k in sig.parameters}
            await edge_tts.Communicate(**kw).save(str(out))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "a.mp3"; asyncio.run(run(out))
            return self._decode(out)

    def _pyttsx3(self, text, rate, pitch, vol):
        import pyttsx3
        eng = pyttsx3.init()
        eng.setProperty("rate", max(90, int(175 * (1 + rate / 100))))
        eng.setProperty("volume", min(1.0, max(0.1, 1.0 + vol / 100)))
        if self.voice:
            for v in eng.getProperty("voices"):
                if self.voice.lower() in (v.id + v.name).lower():
                    eng.setProperty("voice", v.id); break
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "a.wav"
            eng.save_to_file(text, str(out)); eng.runAndWait()
            return self._decode(out)

    def _espeak(self, text, rate, pitch, vol):
        wpm = max(90, int(175 * (1 + rate / 100)))
        p = min(99, max(0, 50 + pitch * 2))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "a.wav"
            subprocess.run(["espeak-ng", "-v", self.voice or "en-us", "-s", str(wpm),
                            "-p", str(p), "-w", str(out), text], check=True, capture_output=True)
            return self._decode(out)

    def _say(self, text, rate, pitch, vol):
        wpm = max(90, int(175 * (1 + rate / 100)))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "a.aiff"
            cmd = ["say", "-r", str(wpm), "-o", str(out)]
            if self.voice: cmd += ["-v", self.voice]
            subprocess.run(cmd + [text], check=True, capture_output=True)
            return self._decode(out)

# ---------------- Protocol model ----------------
@dataclass
class Line:
    text: str; pause: float = 2.0; rate: int = -12; pitch: int = 0
    mark: bool = False; cue: str = ""

@dataclass
class Phase:
    lines: list; beat: tuple = (8.0, 6.0); carrier: float = 200.0; iso: bool = False
    beat_db: float = -26.0; noise_db: float = -31.0; noise_kind: str = "pink"
    chord: tuple = (110.0, 164.81, 220.0); pad_db: float = -28.0

def L(t, p=2.5, r=-12, mark=False, cue=""): return Line(t, p, r, 0, mark, cue)

INTRO = Phase([L("Welcome. This recording is for relaxation and mental rehearsal only. Sit or lie down somewhere safe, "
                 "and never listen while driving. If anything feels uncomfortable, open your eyes and stop.", 2.5, -6)],
              beat=(10, 9))

def alert_phase():
    return Phase([
        L("In a moment I will count from one to five. At five, open your eyes, fully alert, refreshed, and clear.", 2, -4),
        L("One... energy returning to your body.", 1.5, -2),
        L("Two... take a deep, energizing breath.", 1.5, 0),
        L("Three... move your hands and feet, circulation waking up.", 1.5, 2),
        L("Four... head clear, almost there.", 1.5, 4),
        L("Five... eyes open, wide awake, alert, and feeling good.", 2, 6),
    ], beat=(8, 14), chord=(146.83, 220.0, 293.66), noise_db=-33)

def p_anchor(k=2):
    ind = Phase([
        L("Let your eyes close, and take a slow breath in... and out.", 4, -18),
        L("With each breath out, allow your shoulders to drop a little more.", 4, -18),
        L("There is nothing you need to do right now except listen, and let your body settle.", 4, -16),
        L("I will count from ten down to one, and with each number you can double your relaxation.", 3, -14),
        L("Ten... sinking deeper. Nine... letting go. Eight... seven... heavier and calmer. Six... five... halfway down now. "
          "Four... three... so quiet inside. Two... one... all the way down.", 5, -22),
    ], beat=(10, 7))
    res = [
        L("Now search your memory for a specific time when you felt completely capable. A moment when you handled something well, and you knew it.", 5, -14),
        L("Step back into that moment. See what you saw then. Hear what you heard. Feel what you felt.", 5, -14),
        L("Make the picture bigger. Brighter. Closer. Turn up the colors until the scene surrounds you.", 5, -14),
        L("Notice where that feeling of strength starts in your body... and let it spread, doubling as it moves.", 5, -14),
        L("When the feeling reaches its peak, press your thumb and middle finger together firmly. Hold it there. This is your anchor.", 6, -14, cue="chime"),
        L("Breathe it in deeper... stronger... hold... and release the fingers.", 5, -14),
    ]
    body = [ind, Phase(res, beat=(7, 6))]
    for i in range(k):
        body.append(Phase([
            L("Now open your eyes for a moment. Think of something ordinary. The color of your front door. What you had for breakfast.", 4, -8),
            L("Close your eyes again. Press those fingers together now... and notice what happens inside, automatically.", 6, -14, cue="chime"),
            L("Whatever you feel, let it grow. The more you press, the more it returns. Every time you fire this anchor, it gets stronger.", 5, -14),
        ], beat=(7, 6)))
    body.append(Phase([
        L("Imagine a situation tomorrow that usually drains your confidence. See it clearly. Now press your fingers... "
          "and watch yourself handle it from this state instead.", 6, -12),
        L("Your mind knows what to do. The anchor is set. You can test it quietly over the coming days.", 4, -10),
    ], beat=(6, 8)))
    return body, "alert"

def p_swish(k=2):
    ind = Phase([
        L("Close your eyes. Breathe in slowly... and out. Let your body get comfortable and still.", 4, -16),
        L("With every breath, you can settle twice as deeply as before.", 4, -16),
    ], beat=(10, 8))
    setup = Phase([
        L("Bring to mind the exact moment before you grab your phone without deciding to. The lock screen glowing. "
          "Your hand already moving. See it big, bright, and close, like a movie screen in front of you.", 5, -12),
        L("Now, in the lower corner, place a small dark picture of the you that you prefer. Calm. Deliberate. Choosing what happens next. "
          "See that version of you put the phone down and begin the thing you actually meant to do.", 5, -12),
        L("In a moment, the big picture will shrink and vanish, and the small one will explode into full size and color, faster than a blink.", 3, -12),
    ], beat=(8, 8))
    body = [ind, setup]
    reps = 3 + 2 * k
    for i in range(reps):
        pause = max(1.0, 3.0 - 0.3 * i)
        body.append(Phase([
            L("Ready... swish.", 0.4, -10, cue="sweep"),
            L("Blank screen. Breathe.", pause, -12),
        ], beat=(8, 8)))
    body.append(Phase([
        L("Now try to bring back the old picture. Try hard to hold it... and notice how it wants to slide into the new one. "
          "The old cue becomes the trigger for the new choice.", 5, -12),
        L("The next time your hand moves toward the phone without a decision, that movement itself becomes the signal to pause, breathe, and choose.", 5, -10),
    ], beat=(8, 9)))
    return body, "alert"

def p_focus(k=2):
    ind = Phase([
        L("Sit back, close your eyes, and take three slow breaths. In... and out.", 5, -16),
        L("Imagine standing at the top of a quiet staircase with ten steps. With each step down, you settle twice as deep.", 4, -16),
        L("Ten... nine... eight... deeper. Seven... six... five... so calm. Four... three... two... one... all the way down.", 5, -20),
    ], beat=(10, 7))
    lines = [
        L("You do not need to force anything, because your mind already knows how to", 0.6, -12),
        L("begin to focus now.", 3.5, -12, mark=True),
        L("And the quieter your body becomes, the easier it is to", 0.6, -12),
        L("start the task.", 3.5, -12, mark=True),
        L("Some people notice their breathing slows as they", 0.6, -12),
        L("let deep work happen naturally.", 4, -12, mark=True),
    ]
    if k >= 2:
        lines.append(L("And while the conscious mind listens to the sound of my voice, the rest of you can already be arranging the work, "
                       "lining up the first step, the way a drawer slides open on its own.", 5, -14))
    if k >= 3:
        lines.append(L("And you can forget to remember to remember to forget, because the part of you that does the work "
                       "does not need the part of you that watches.", 5, -14))
    lines += [
        L("From now on, each time you sit down to work, you will take three slow breaths and say the word engage, silently or out loud. "
          "And with that word, this same settled focus returns, faster each time.", 5, -12),
        L("See yourself tomorrow, sitting down... three breaths... engage... and the first line of work is already underway.", 5, -12),
    ]
    return [ind, Phase(lines, beat=(7, 9))], "alert"

def p_sleep(k=2):
    body = [Phase([
        L("Lie down and let your body sink into the bed. There is nothing left to do today.", 5, -18),
        L("Let your eyelids be heavy. Let your jaw soften. Let your shoulders melt downward.", 6, -18),
        L("Bring your attention to your feet... and let them go loose and warm. Your calves... your knees... letting go.", 6, -20),
        L("Your thighs grow heavy... your hips sink... your stomach softens with each breath out.", 6, -20),
        L("Your chest rises and falls on its own... your hands are warm and still... your arms are heavy.", 6, -20),
        L("Your neck releases... your face smooths out... your whole body is heavy, warm, and safe.", 6, -20),
        L("I will count down from twenty, and with each number you drift twice as far toward sleep.", 4, -18),
        L("Twenty... nineteen... eighteen... drifting. Seventeen... sixteen... fifteen... so heavy. Fourteen... thirteen... twelve... sinking.", 6, -22),
        L("Eleven... ten... nine... deeper still. Eight... seven... six... almost there. Five... four... three... two... one... letting go completely.", 8, -24),
        L("You can simply let sleep come now. And if anything ever needs your attention, you will wake easily, quickly, and fully alert.", 8, -20),
        L("Nothing to do. Nowhere to be. Just sleep.", 10, -22),
    ], beat=(8, 3), noise_kind="brown", noise_db=-29)]
    return body, "sleep"

def p_rehearsal(k=2):
    ind = Phase([
        L("Close your eyes and breathe slowly. In... and out. Let yourself settle.", 5, -16),
        L("Choose the one specific challenge you want to rehearse. Keep it the same every session.", 4, -12),
    ], beat=(10, 8))
    lines = [
        L("Imagine a large screen in front of you. On it, watch yourself approaching the challenge, from the outside, like a movie.", 5, -12),
        L("Watch that version of you move through it calmly and competently. Notice the posture. The breathing. The steady pace.", 5, -12),
        L("Now a small snag appears on the screen... and watch yourself handle it smoothly, without drama, and continue.", 5, -12),
        L("Run the whole scene again, faster, and notice how ordinary success looks on that screen.", 5, -12),
        L("Now float out of your seat and into the screen, into that body. See it through those eyes. Hear it through those ears. Feel it from the inside.", 6, -12),
        L("Do it now, from the inside, all the way through, including the snag, including the recovery. Notice how capable it feels.", 6, -12),
        L("Step out of the screen and run it once more from the inside, twice as fast, twice as smooth.", 5, -12),
        L("This is a rehearsal your mind can keep. When the real moment comes, it will feel like something you have already done.", 5, -10),
    ]
    return [ind, Phase(lines, beat=(8, 9))], "alert"

SHAM_GEO = [
    "Basalt is a fine grained volcanic rock that forms when lava cools quickly at the surface.",
    "At the Giant's Causeway in Northern Ireland, cooling basalt contracted into roughly forty thousand interlocking columns.",
    "Columnar jointing happens when a thick lava flow cools slowly and evenly, and cracks propagate at about one hundred twenty degree angles.",
    "Faster cooling produces thinner columns. Slower cooling produces wider ones.",
    "Hawaiian lava comes in two main textures. Pahoehoe is smooth and ropey. Aa is rough and rubbly.",
    "Obsidian is volcanic glass. It forms when lava cools so fast that crystals have no time to grow.",
    "Pumice is full of trapped gas bubbles, and some pieces can float on water.",
    "Tuff is rock made from compacted volcanic ash.",
    "Most of the ocean floor is basalt, created at mid ocean ridges where tectonic plates pull apart.",
    "When lava erupts underwater, it forms rounded shapes called pillow lava.",
    "Iceland sits on the Mid Atlantic Ridge, and the island is slowly being pulled in two directions.",
    "The silica content of magma controls its viscosity, which controls how explosive an eruption can be.",
]
SHAM_MET = [
    "The meter was originally defined as one ten millionth of the distance from the equator to the North Pole along a meridian through Paris.",
    "Surveyors measured an arc of that meridian between Dunkirk and Barcelona in the seventeen nineties.",
    "The first platinum meter bar was deposited in the French archives in seventeen ninety nine.",
    "The kilogram was originally the mass of one liter of water at its densest point.",
    "In twenty nineteen, the kilogram was redefined using the Planck constant, a fixed number in quantum physics.",
    "The second is defined by nine billion one hundred ninety two million six hundred thirty one thousand seven hundred seventy cycles of radiation from a cesium atom.",
    "A series paper sizes keep their proportions when you fold them in half, because the sides are in the ratio of one to the square root of two.",
    "That ratio was suggested for paper formats by Georg Christoph Lichtenberg in seventeen eighty six.",
    "A zero is one square meter. Fold it once and you get A one. Fold it four times and you get A four.",
    "The international paper standard, ISO two one six, was published in nineteen seventy five.",
    "The metric system spread through Europe in the nineteenth century, and today almost every country uses it.",
    "Only three countries have not officially adopted the metric system as their primary system of measurement.",
]

def p_sham(geo=True):
    facts = SHAM_GEO if geo else SHAM_MET
    lines = [
        L("Close your eyes and breathe slowly. Let your body get comfortable and still.", 4, -16),
        L("With every breath, you can settle a little more, the same as before.", 4, -16),
        L("Let your mind wander freely as you listen to these facts. There is nothing in particular to do with this information.", 4, -12),
    ] + [L(t, 2.5, -10) for t in facts] + [
        L("Just let the information pass by, like scenery from a train window.", 4, -10),
    ]
    return [Phase(lines, beat=(10, 10))], "alert"

PROTOCOLS = {
    "anchor": p_anchor, "swish": p_swish, "focus": p_focus,
    "sleep": p_sleep, "rehearsal": p_rehearsal,
    "sham_geology": lambda k=2: p_sham(True), "sham_metric": lambda k=2: p_sham(False),
}

# ---------------- Renderer ----------------
def render_session(tts, body, outro, target_s, seed, carrier, iso, no_bed, out_wav, mp3=True):
    rng = np.random.default_rng(seed)
    voice_parts, bed_parts, events = [], [], []
    pos = 0

    def add_phase(ph):
        nonlocal pos
        ph = replace(ph, carrier=carrier, iso=iso)
        vparts = [sil(1.0)]; cum = len(vparts[0])
        for ln in ph.lines:
            a = tts.synth(ln.text, rate=ln.rate, pitch=ln.pitch + (-3 if ln.mark else 0))
            if ln.mark: a = a * 1.22  # analog marking: subtle loudness shift
            vparts.append(room(a)); cum += len(vparts[-1])
            if ln.cue: events.append((pos + cum + int(0.3 * SR), ln.cue))
            vparts.append(sil(ln.pause)); cum += len(vparts[-1])
        V = np.concatenate(vparts, 0)
        voice_parts.append(V); bed_parts.append(build_bed(len(V), ph, rng))
        pos += len(V)

    add_phase(INTRO)
    for ph in body: add_phase(ph)
    V1, B1 = np.concatenate(voice_parts), np.concatenate(bed_parts)
    ev1 = list(events)

    voice_parts, bed_parts, events, pos = [], [], [], 0
    if outro == "alert": add_phase(alert_phase())
    V2 = np.concatenate(voice_parts) if voice_parts else np.zeros((0, 2), np.float32)
    B2 = np.concatenate(bed_parts) if bed_parts else np.zeros((0, 2), np.float32)

    ext_n = max(0, int(target_s * SR) - len(V1) - len(V2))
    if ext_n == 0 and target_s * SR < len(V1) + len(V2):
        warn("session exceeds target length; keeping full script")
    last = replace(body[-1], lines=[], carrier=carrier, iso=iso)
    b_end = last.beat[1]
    ext_sp = replace(last, beat=(b_end, b_end))
    if outro == "sleep":
        ext_sp = replace(ext_sp, beat=(2.5, 2.0), noise_kind="brown")
    Bext = build_bed(ext_n, ext_sp, rng) if ext_n else np.zeros((0, 2), np.float32)
    if outro == "sleep" and ext_n: Bext = fade(Bext, 0.5, min(60.0, ext_n / SR * 0.8))
    Vext = np.zeros((ext_n, 2), np.float32)

    V = np.concatenate([V1, Vext, V2]); B = np.concatenate([B1, Bext, B2])
    if no_bed: B = np.zeros_like(B)
    mix = V + duck(B, V)
    for at, cue in ev1:
        overlay(mix, chime() if cue == "chime" else sweep(rng), at, gain=0.8)
    mix = soft(set_rms(mix, -18.5))
    mix = fade(mix, 2.5, 45.0 if outro == "sleep" else 6.0)
    write_wav(out_wav, mix)
    if mp3 and shutil.which("ffmpeg"):
        subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-y", "-i", str(out_wav),
                        "-b:a", "192k", str(out_wav.with_suffix(".mp3"))], check=True)
    return len(mix) / SR

# ---------------- Study harness ----------------
INSTRUCTIONS = """# Your blinded NLP self-trial

## What this is
A randomized, sham-controlled, single-subject (n-of-1) trial. Some sessions contain
NLP-style techniques (anchoring, swish, embedded commands, future pacing). Others are
matched sham: same voice, same length, same music bed, same relaxation opening and
alerting close, but neutral factual narration instead of techniques. You are not told
which is which until you run `reveal`.

Honest prior: NLP's distinctive mechanisms have weak empirical support. Relaxation,
mental rehearsal, and expectancy can produce real effects. This design tests whether
the NLP-flavored package beats plain relaxation plus expectancy *for you*.

## Safety
- Never listen while driving or operating machinery.
- Headphones required for binaural beats. Keep volume low and comfortable.
- Stop immediately if you feel distress, dissociation, or panic.
- Do not use this as treatment for any condition. If you have a history of psychosis
  or dissociative disorders, or epilepsy sensitive to rhythmic stimulation, talk to a
  clinician before using hypnosis-style audio or rhythmic tones.
- This tool deliberately contains no trauma processing or "memory recovery" content.

## Rules
1. Before day 1, fill in the pre-registration below. Do not change it later.
2. One session per day, same time of day, same place, headphones, eyes closed.
3. Rate `pre` (0-10) immediately before, `post` (0-10) immediately after, in daily_log.csv.
   Use ONE primary metric for the whole study (examples: urge to grab phone, focus
   readiness, confidence). Higher should always mean "more of the thing you want to change".
4. Guess the condition each day (active / sham / unsure). This measures your blinding.
5. Do NOT open sealed_key.json, do NOT inspect .cache/, do NOT read file metadata.
   Move sealed_key.json to another machine or give it to a friend if you can.
   commitment.txt lets you verify later that the key was not altered.
6. For clean attribution, prefer testing ONE protocol: init with --active swish (or anchor,
   or focus). Mixing protocols answers a blurrier question.

## Pre-registration (fill in BEFORE day 1)
- Primary metric (0-10): ____________________
- Hypothesis: active sessions will change my post-minus-pre delta by at least ____ points
  more than sham sessions.
- Minimum days before analysis: ____
- Stopping rule: ____________________

## Commands
    python nlp_audio_lab.py analyze --dir .     # after the last day
    python nlp_audio_lab.py reveal  --dir .     # unblind, verify commitment

## Interpretation
A positive result means this audio package helps you personally beyond matched
relaxation. It does not validate NLP's theory. A null result with good blinding is
genuine evidence that, for you, the technique layer adds nothing over relaxing audio.
Either outcome is a win: you stopped guessing.
"""

def cmd_init(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    active = [s.strip() for s in a.active.split(",") if s.strip()]
    for name in active:
        if name not in PROTOCOLS or name.startswith("sham"): sys.exit(f"unknown active protocol: {name}")
    arms = ["sham" if d % 2 == 0 else "active" for d in range(a.days)]
    rng.shuffle(arms)
    schedule, ai = [], 0
    for d, arm in enumerate(arms, 1):
        if arm == "active": name = active[ai % len(active)]; ai += 1
        else: name = "sham_geology" if d % 2 else "sham_metric"
        schedule.append(dict(day=d, code=f"S{d:02d}_{rng.randrange(16**6):06x}", arm=arm, protocol=name))
    tts = TTS(pick_backend(a.backend), a.voice, out / ".cache")
    say(f"backend: {tts.backend} | voice: {a.voice} | {a.days} sessions x {a.minutes} min")
    for s in schedule:
        body, outro = PROTOCOLS[s["protocol"]](a.intensity)
        seed = int(hashlib.sha1(f"{a.seed}:{s['code']}".encode()).hexdigest()[:8], 16)
        say(f"rendering day {s['day']:02d} [{s['code']}] ...")  # arm intentionally not printed
        dur = render_session(tts, body, outro, a.minutes * 60, seed, a.carrier, a.iso, a.no_bed,
                             out / f"{s['code']}.wav", mp3=not a.no_mp3)
        s["seconds"] = round(dur, 1)
    key = {s["code"]: s for s in schedule}
    kb = json.dumps(key, indent=2, sort_keys=True).encode()
    (out / "sealed_key.json").write_bytes(kb)
    commitment = hashlib.sha256(kb).hexdigest()
    (out / "commitment.txt").write_text(commitment + "\n")
    with open(out / "daily_log.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["day", "code", "pre", "post", "guess", "notes"])
        for s in schedule: w.writerow([s["day"], s["code"], "", "", "", ""])
    (out / "INSTRUCTIONS.md").write_text(INSTRUCTIONS)
    say(f"done. key commitment (sha256): {BLD}{commitment}{RST}")
    say("next: read INSTRUCTIONS.md, pre-register your metric, then play day 01. Do NOT open sealed_key.json.")

def cmd_render(a):
    if a.protocol not in PROTOCOLS: sys.exit(f"unknown protocol. choices: {', '.join(PROTOCOLS)}")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tts = TTS(pick_backend(a.backend), a.voice, out / ".cache")
    body, outro = PROTOCOLS[a.protocol](a.intensity)
    say(f"rendering {a.protocol} ({a.minutes} min) ...")
    dur = render_session(tts, body, outro, a.minutes * 60, a.seed, a.carrier, a.iso, a.no_bed,
                         out / f"{a.protocol}.wav", mp3=not a.no_mp3)
    say(f"wrote {out / (a.protocol + '.wav')} ({dur / 60:.1f} min)")

def cmd_reveal(a):
    d = Path(a.dir); key = json.loads((d / "sealed_key.json").read_text())
    cf = d / "commitment.txt"
    if cf.exists():
        h = hashlib.sha256((d / "sealed_key.json").read_bytes()).hexdigest()
        ok = h == cf.read_text().strip()
        say(f"commitment check: {'OK, key unmodified' if ok else 'MISMATCH, key was altered!'}")
    for s in sorted(key.values(), key=lambda s: s["day"]):
        print(f"day {s['day']:02d}  {s['code']}  {s['arm']:6s}  {s['protocol']}")

def perm_p(x, y, iters=20000, seed=7):
    rng = np.random.default_rng(seed)
    pool = np.concatenate([x, y]); nx = len(x)
    obs = x.mean() - y.mean(); cnt = 0
    for _ in range(iters):
        rng.shuffle(pool)
        if abs(pool[:nx].mean() - pool[nx:].mean()) >= abs(obs) - 1e-12: cnt += 1
    return (cnt + 1) / (iters + 1), obs

def cmd_analyze(a):
    d = Path(a.dir); key = json.loads((d / "sealed_key.json").read_text())
    rows = list(csv.DictReader(open(a.log or d / "daily_log.csv")))
    arms = {"active": [], "sham": []}; guesses = [0, 0]
    for r in rows:
        s = key.get(r["code"])
        if not s or not r["pre"] or not r["post"]: continue
        arms[s["arm"]].append(float(r["post"]) - float(r["pre"]))
        g = r["guess"].strip().lower()
        if g in ("active", "sham"):
            guesses[1] += 1; guesses[0] += int(g == s["arm"])
    x, y = np.array(arms["active"]), np.array(arms["sham"])
    if len(x) < 3 or len(y) < 3: sys.exit(f"need >=3 logged days per arm (have {len(x)} active, {len(y)} sham)")
    p, obs = perm_p(x, y)
    sd = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    dval = obs / sd if sd > 0 else 0.0
    say(f"active: n={len(x)} mean delta={x.mean():+.2f} | sham: n={len(y)} mean delta={y.mean():+.2f}")
    say(f"difference={obs:+.2f} points, Cohen's d={dval:+.2f}, permutation p={p:.4f}")
    if guesses[1]:
        say(f"blinding: you guessed correctly {guesses[0]}/{guesses[1]} times ({100 * guesses[0] / guesses[1]:.0f}%)")
        if guesses[0] / guesses[1] > 0.75: warn("you may have been unblinded; interpret with caution")
    if p < 0.05 and obs > 0:
        say("verdict: signal favoring active over sham. Real for you, but this cannot validate NLP theory.")
    elif p < 0.05:
        say("verdict: sham outperformed active. Expectancy and relaxation may be the whole story.")
    else:
        say("verdict: no detectable difference. For you, the technique layer added nothing over relaxing audio.")
    (d / "results.json").write_text(json.dumps(dict(n_active=len(x), n_sham=len(y), diff=obs, d=dval, p=p), indent=2))

def main():
    p = argparse.ArgumentParser(description="Procedural NLP audio lab with blinded n-of-1 trial harness")
    sub = p.add_subparsers(dest="cmd", required=True)
    def common(q):
        q.add_argument("--voice", default="en-US-GuyNeural")
        q.add_argument("--backend", default=None, choices=["edge", "pyttsx3", "espeak", "say"])
        q.add_argument("--minutes", type=float, default=12)
        q.add_argument("--intensity", type=int, default=2, choices=[1, 2, 3])
        q.add_argument("--carrier", type=float, default=200.0)
        q.add_argument("--iso", action="store_true", help="isochronic tones instead of binaural (no headphones needed)")
        q.add_argument("--no-bed", action="store_true", help="voice only, no music bed")
        q.add_argument("--no-mp3", action="store_true")
    q = sub.add_parser("init", help="generate a full blinded study"); common(q)
    q.add_argument("--days", type=int, default=14); q.add_argument("--seed", type=int, default=42)
    q.add_argument("--active", default="swish", help="comma list: anchor,swish,focus,sleep,rehearsal")
    q.add_argument("--out", default="study"); q.set_defaults(fn=cmd_init)
    q = sub.add_parser("render", help="render one protocol, unblinded"); common(q)
    q.add_argument("--protocol", default="anchor"); q.add_argument("--seed", type=int, default=42)
    q.add_argument("--out", default="single"); q.set_defaults(fn=cmd_render)
    q = sub.add_parser("reveal"); q.add_argument("--dir", default="study"); q.set_defaults(fn=cmd_reveal)
    q = sub.add_parser("analyze"); q.add_argument("--dir", default="study"); q.add_argument("--log", default=None)
    q.set_defaults(fn=cmd_analyze)
    a = p.parse_args(); a.fn(a)

if __name__ == "__main__":
    main()

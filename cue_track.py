#!/usr/bin/env python3
"""
cue_track.py - procedural music + beat-aligned spoken action cues.

This is a coach / game / interval trainer, not mind control. Instructions are
audible, the listener opts in, and anyone can stop at any time. A consent intro
is spoken by default (disable with --no-intro).

Stack: numpy for all music synthesis, edge-tts (or pyttsx3/espeak/say) for
voice, ffmpeg for decoding and MP3 export.

Usage:
    python cue_track.py init
    python cue_track.py render --cue packs/workout.json
    python cue_track.py render --cue packs/focus.json --bpm 84
"""
from __future__ import annotations
import argparse, asyncio, hashlib, importlib.util, inspect, json, shutil, subprocess, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR = 44100
GRN, RST, YEL = "\033[32m", "\033[0m", "\033[33m"
def say(m): print(f"{GRN}==>{RST} {m}")
def warn(m): print(f"{YEL}warning:{RST} {m}")

# ---------------- basic DSP ----------------
def db(x): return 10.0 ** (x / 20.0)
def mono2st(x): return np.column_stack([x, x]).astype(np.float32)
def sil(s): return np.zeros((int(s * SR), 2), dtype=np.float32)

def fade(x, fin=1.0, fout=4.0):
    n = len(x); x = x.copy()
    a, b = min(int(fin * SR), n), min(int(fout * SR), n)
    if a: x[:a] *= (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a)))[:, None]
    if b: x[-b:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, b)))[:, None]
    return x

def rms(x): return float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12))
def set_rms(x, target): return x * (db(target) / max(rms(x), 1e-9))
def soft(x, ceil=0.95): return (np.tanh(x / ceil) * ceil).astype(np.float32)

def spec_shape(x, tilt=0.0, lp=None, hp=None):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR)
    if tilt: X *= 1.0 / np.maximum(f, 1.0) ** tilt
    if lp: X *= 1.0 / (1.0 + (f / lp) ** 4)
    if hp: X *= (f ** 2) / (f ** 2 + hp ** 2)
    y = np.fft.irfft(X, len(x))
    return y / (np.max(np.abs(y)) + 1e-9)

def overlay(dst, src, at, gain=1.0):
    a = int(at); b = min(a + len(src), len(dst))
    if b > a: dst[a:b] += src[:b - a] * gain

def duck(music, voice, depth=0.78):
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

def write_wav(path, x):
    xi = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(xi.tobytes())

# ---------------- instruments ----------------
def kick():
    n = int(0.35 * SR); t = np.arange(n) / SR
    f = 45 + 90 * np.exp(-t * 28)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9)
    click = np.random.default_rng(1).standard_normal(n) * np.exp(-t * 180) * 0.35
    y = body + click
    return mono2st((y * 0.9 / (np.max(np.abs(y)) + 1e-9)).astype(np.float32))

def hat(rng):
    n = int(0.07 * SR); t = np.arange(n) / SR
    x = spec_shape(rng.standard_normal(n), hp=6500)
    return mono2st((x * np.exp(-t * 60) * 0.32).astype(np.float32))

def clap(rng):
    n = int(0.25 * SR); t = np.arange(n) / SR
    x = spec_shape(rng.standard_normal(n), hp=1100, lp=4200)
    env = np.exp(-t * 22) + 0.5 * np.exp(-np.abs(t - 0.012) * 300)
    return mono2st((x * env * 0.5 / (np.max(np.abs(x * env)) + 1e-9)).astype(np.float32))

def tick():
    n = int(0.04 * SR); t = np.arange(n) / SR
    y = np.sin(2 * np.pi * 1300 * t) * np.exp(-t * 90) * 0.4
    return mono2st(y.astype(np.float32))

def impact():
    n = int(1.4 * SR); t = np.arange(n) / SR
    boom = np.sin(2 * np.pi * 50 * t) * np.exp(-t * 4)
    splash = spec_shape(np.random.default_rng(2).standard_normal(n), lp=3500) * np.exp(-t * 12) * 0.5
    y = boom + splash
    return mono2st((y * 0.8 / (np.max(np.abs(y)) + 1e-9)).astype(np.float32))

def riser(rng, dur):
    n = int(dur * SR); t = np.arange(n) / SR
    x = spec_shape(rng.standard_normal(n), hp=400)
    env = (t / max(t[-1], 1e-9)) ** 2
    sweep = np.sin(2 * np.pi * (200 * t + 300 * t * t / max(t[-1], 1e-9))) * 0.25
    return mono2st(((x * env + sweep * env) * 0.5).astype(np.float32))

def bass_note(freq, dur, rng):
    n = int(dur * SR); t = np.arange(n) / SR
    y = np.zeros(n)
    for k in range(1, 9):
        if freq * k > 1400: break
        y += np.sin(2 * np.pi * freq * k * t) / k
    y += 0.4 * np.sin(2 * np.pi * freq * 0.5 * t)  # sub octave
    env = np.minimum(t / 0.005, 1.0) * np.exp(-t * 3.5)
    pump = 1.0 - 0.65 * np.exp(-t * 25)  # sidechain feel after each kick
    y = y * env * pump
    return mono2st((y * 0.5 / (np.max(np.abs(y)) + 1e-9)).astype(np.float32))

def pluck(freq, dur=0.25):
    n = int(dur * SR); t = np.arange(n) / SR
    y = (np.sin(2 * np.pi * freq * t) + 0.4 * np.sin(2 * np.pi * freq * 2 * t)) * np.exp(-t * 14)
    return mono2st((y * 0.25).astype(np.float32))

def pad_chord(freqs, dur):
    n = int(dur * SR); t = np.arange(n) / SR
    y = np.zeros(n)
    for i, f in enumerate(freqs):
        lfo = 0.7 + 0.3 * np.sin(2 * np.pi * (0.07 + 0.02 * i) * t + i)
        y += (np.sin(2 * np.pi * f * t) + np.sin(2 * np.pi * f * 1.003 * t)
              + 0.3 * np.sin(2 * np.pi * 2 * f * t)) * lfo
    atk, rel = int(0.4 * SR), int(0.6 * SR)
    env = np.ones(n)
    if atk: env[:atk] = np.linspace(0, 1, atk)
    if rel: env[-rel:] *= np.linspace(1, 0, rel)
    y = y * env / (3 * len(freqs))
    return mono2st((y * 0.16).astype(np.float32))

# ---------------- harmony ----------------
NOTES = {"C":0,"C#":1,"Db":1,"D":2,"D#":3,"Eb":3,"E":4,"F":5,"F#":6,"Gb":6,
         "G":7,"G#":8,"Ab":8,"A":9,"A#":10,"Bb":10,"B":11}
SCALES = {"minor":[0,2,3,5,7,8,10], "major":[0,2,4,5,7,9,11]}
PROGS = {"minor":[0,5,2,6], "major":[0,4,5,3]}

def midi_freq(m): return 440.0 * 2 ** ((m - 69) / 12)

def chord_for(bar, key, mode):
    tonic = 48 + NOTES.get(key, 9)
    scale = SCALES.get(mode, SCALES["minor"])
    deg = PROGS.get(mode, PROGS["minor"])[(bar // 2) % 4]
    tones = []
    for off in (0, 2, 4):
        idx = deg + off
        octv = 12 if idx >= 7 else 0
        tones.append(tonic + 12 + scale[idx % 7] + octv)
    return [midi_freq(m) for m in tones], midi_freq(tonic - 12 + scale[deg])

def section(bar, bars):
    f = bar / max(bars, 1)
    if f < 0.125: return "intro"
    if f < 0.25: return "build"
    if f < 0.625: return "drop"
    if f < 0.75: return "break"
    return "drop"

# ---------------- TTS (version-agnostic, cached) ----------------
def pick_backend(pref):
    ff = shutil.which("ffmpeg"); avail = []
    if importlib.util.find_spec("edge_tts") and ff: avail.append("edge")
    if importlib.util.find_spec("pyttsx3"): avail.append("pyttsx3")
    if shutil.which("espeak-ng"): avail.append("espeak")
    if shutil.which("say"): avail.append("say")
    if pref:
        if pref not in avail: sys.exit(f"backend '{pref}' unavailable. available: {avail or 'none'}")
        return pref
    if not avail: sys.exit("No TTS backend. Install: pip install numpy edge-tts, plus ffmpeg.")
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
        raw.tofile(f); return raw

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
            sig = inspect.signature(edge_tts.Communicate)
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

# ---------------- renderer ----------------
def cue_pos(c, bpm):
    if "at_sec" in c: return float(c["at_sec"])
    bar = float(c.get("bar", 1)); beat = float(c.get("beat", 1))
    return ((bar - 1) * 4 + (beat - 1)) * 60.0 / bpm

def render(cfg, a):
    bpm = a.bpm or cfg.get("bpm", 128)
    bars = a.bars or cfg.get("bars", 64)
    key = cfg.get("key", "A"); mode = cfg.get("mode", "minor")
    drums = cfg.get("drums", "full")
    voice_name = a.voice or cfg.get("voice", "en-US-GuyNeural")
    rng = np.random.default_rng(a.seed)
    spb = 60.0 / bpm; bar_s = 4 * spb; total_s = bars * bar_s
    n = int(total_s * SR)
    music = np.zeros((n, 2), np.float32)

    K, H, C, T, I = kick(), hat(rng), clap(rng), tick(), impact()
    say(f"rendering {bars} bars @ {bpm} bpm, key {key} {mode}, drums={drums}")

    prev_sec = None
    for bar in range(bars):
        t0 = int(bar * bar_s * SR)
        sec = section(bar, bars)
        if sec != prev_sec:
            if sec == "drop": overlay(music, I, t0, 0.8)
            if sec == "build" and bars - bar > 4:
                overlay(music, riser(rng, 2 * bar_s), int((bars * 0.25 - 2) * bar_s * SR), 0.5)
            prev_sec = sec
        freqs, bass_f = chord_for(bar, key, mode)
        overlay(music, pad_chord(freqs, bar_s), t0, 0.9 if sec in ("intro", "break") else 0.6)

        full = drums == "full" and sec in ("build", "drop")
        soft_d = drums == "soft" and sec in ("build", "drop")
        if full or soft_d:
            for b in range(4):
                if drums == "full" or b in (0, 2):
                    overlay(music, K, t0 + int(b * spb * SR), 0.9)
                if a.ticks: overlay(music, T, t0 + int(b * spb * SR), 0.5)
                if drums == "full" and b in (1, 3):
                    overlay(music, C, t0 + int(b * spb * SR), 0.7)
            for e in range(8):
                overlay(music, H, t0 + int(e * spb / 2 * SR), 0.5 if e % 2 else 0.3)
            for e in range(8):
                overlay(music, bass_note(bass_f, spb / 2 * 0.9, rng), t0 + int(e * spb / 2 * SR), 0.8)
        if sec == "drop" and drums != "none":
            for s in range(16):
                f = freqs[(s + bar) % len(freqs)] * (2 if s % 4 == 3 else 1)
                overlay(music, pluck(f), t0 + int(s * spb / 4 * SR), 0.5)

    # voice track: consent intro + cues
    tts = TTS(pick_backend(a.backend), voice_name, Path(a.out) / ".cue_cache")
    lead = 0.0
    voice_parts = []
    if not a.no_intro:
        intro = tts.synth("This track gives spoken instructions. Follow them only if you choose to. "
                          "You can stop at any time. Do not use while driving.", rate=-4)
        lead = len(intro) / SR + 1.5
        voice_parts.append((0.5, intro, 1.0))
    for c in cfg.get("cues", []):
        pos = cue_pos(c, bpm)
        if pos > total_s: warn(f"cue beyond track end, skipped: {c.get('text','')[:40]}"); continue
        style = c.get("style", "command")
        rate, pitch, gain = (0, -2, 1.15) if style == "command" else (2, 0, 1.0)
        v = tts.synth(c["text"], rate=rate, pitch=pitch)
        voice_parts.append((lead + pos, v, gain))

    total_n = int((lead + total_s) * SR) + SR
    V = np.zeros((total_n, 2), np.float32)
    for at, v, g in voice_parts:
        overlay(V, mono2st(v), int(at * SR), g)
    M = np.zeros((total_n, 2), np.float32)
    M[int(lead * SR):int(lead * SR) + n] = music
    mix = duck(M, V) + V
    mix = soft(set_rms(mix, -15.0))
    mix = fade(mix, 1.0, 4.0)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = cfg.get("name", "cue_track")
    wav = out / f"{name}.wav"
    write_wav(wav, mix)
    if not a.no_mp3 and shutil.which("ffmpeg"):
        subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-y", "-i", str(wav),
                        "-b:a", "192k", str(wav.with_suffix(".mp3"))], check=True)
    say(f"wrote {wav} ({len(mix) / SR / 60:.1f} min, {len(voice_parts)} voice events)")

# ---------------- example packs ----------------
PACKS = {
    "workout": {
        "name": "workout", "bpm": 128, "bars": 64, "key": "A", "mode": "minor", "drums": "full",
        "cues": [
            {"bar": 1, "beat": 1, "text": "Get ready. Warm up first. This track calls the moves, you decide to follow.", "style": "ready"},
            {"bar": 5, "beat": 1, "text": "March in place, loosen the shoulders.", "style": "ready"},
            {"bar": 9, "beat": 1, "text": "On the drop, ten squats, steady pace.", "style": "ready"},
            {"bar": 17, "beat": 1, "text": "Go. Ten squats.", "style": "command"},
            {"bar": 25, "beat": 1, "text": "Breathe. Ten more squats if you want them.", "style": "command"},
            {"bar": 33, "beat": 1, "text": "Break. Shake it out, grab water.", "style": "ready"},
            {"bar": 41, "beat": 1, "text": "Round two. Twenty jumping jacks, or step it out low impact.", "style": "command"},
            {"bar": 49, "beat": 1, "text": "Last push. Thirty second plank, or stand and brace.", "style": "command"},
            {"bar": 57, "beat": 1, "text": "And rest. Stretch the legs, slow the breath.", "style": "ready"},
            {"bar": 62, "beat": 1, "text": "Done. Good work.", "style": "ready"},
        ],
    },
    "focus": {
        "name": "focus", "bpm": 84, "bars": 32, "key": "D", "mode": "minor", "drums": "soft",
        "cues": [
            {"bar": 1, "beat": 1, "text": "Settle in. Pick the one task you will work on.", "style": "ready"},
            {"bar": 5, "beat": 1, "text": "Three slow breaths. In, and out.", "style": "ready"},
            {"bar": 9, "beat": 1, "text": "When the music opens up, start the task. Just the first step.", "style": "ready"},
            {"bar": 13, "beat": 1, "text": "Start now.", "style": "command"},
            {"bar": 21, "beat": 1, "text": "Still going. If you drifted, come back to the first step.", "style": "ready"},
            {"bar": 29, "beat": 1, "text": "Wrap up the thought. Note where you stopped.", "style": "ready"},
        ],
    },
    "game": {
        "name": "simon", "bpm": 120, "bars": 48, "key": "C", "mode": "major", "drums": "full",
        "cues": [
            {"bar": 1, "beat": 1, "text": "Simon says, this is a game. Only move when Simon says. Anyone can sit out anytime.", "style": "ready"},
            {"bar": 9, "beat": 1, "text": "Simon says, hands up.", "style": "command"},
            {"bar": 13, "beat": 1, "text": "Simon says, hands down.", "style": "command"},
            {"bar": 17, "beat": 1, "text": "Touch your nose.", "style": "ready"},
            {"bar": 21, "beat": 1, "text": "Simon says, turn around once.", "style": "command"},
            {"bar": 25, "beat": 1, "text": "Simon says, freeze.", "style": "command"},
            {"bar": 29, "beat": 1, "text": "Clap twice.", "style": "ready"},
            {"bar": 33, "beat": 1, "text": "Simon says, clap twice.", "style": "command"},
            {"bar": 37, "beat": 1, "text": "Simon says, take a bow.", "style": "command"},
            {"bar": 45, "beat": 1, "text": "Game over. Thanks for playing.", "style": "ready"},
        ],
    },
}

def cmd_init(a):
    d = Path(a.dir); d.mkdir(parents=True, exist_ok=True)
    for name, cfg in PACKS.items():
        p = d / f"{name}.json"
        p.write_text(json.dumps(cfg, indent=2))
        say(f"wrote {p}")
    say("edit the JSON, then: python cue_track.py render --cue packs/workout.json")

def cmd_render(a):
    cfg = json.loads(Path(a.cue).read_text())
    render(cfg, a)

def main():
    p = argparse.ArgumentParser(description="Procedural music + spoken action cues (consensual coach/game audio)")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("init"); q.add_argument("--dir", default="packs"); q.set_defaults(fn=cmd_init)
    q = sub.add_parser("render")
    q.add_argument("--cue", required=True); q.add_argument("--out", default="out")
    q.add_argument("--bpm", type=float, default=None); q.add_argument("--bars", type=int, default=None)
    q.add_argument("--voice", default=None)
    q.add_argument("--backend", default=None, choices=["edge", "pyttsx3", "espeak", "say"])
    q.add_argument("--seed", type=int, default=42)
    q.add_argument("--ticks", action="store_true", help="metronome tick on every beat")
    q.add_argument("--no-intro", action="store_true", help="skip the consent/safety intro")
    q.add_argument("--no-mp3", action="store_true")
    q.set_defaults(fn=cmd_render)
    a = p.parse_args(); a.fn(a)

if __name__ == "__main__":
    main()

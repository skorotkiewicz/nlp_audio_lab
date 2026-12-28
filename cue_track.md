pip install numpy edge-tts   # plus ffmpeg

python cue_track.py init                          # writes packs/*.json
python cue_track.py render --cue packs/workout.json
python cue_track.py render --cue packs/focus.json --ticks
python cue_track.py render --cue packs/game.json --bpm 126

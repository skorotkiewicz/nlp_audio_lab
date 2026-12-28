pip install numpy edge-tts        # plus ffmpeg (brew/apt/choco install ffmpeg)

# taste one protocol first, unblinded
python nlp_audio_lab.py render --protocol swish --minutes 10

# then the real experiment: 14 days, 50% matched sham, sealed key
python nlp_audio_lab.py init --days 14 --minutes 12 --active swish --intensity 3

# daily: play study/S01_xxxxxx.wav, log pre/post 0-10 in study/daily_log.csv
# after the last day:
python nlp_audio_lab.py analyze --dir study
python nlp_audio_lab.py reveal --dir study

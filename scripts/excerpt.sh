ffmpeg -i data/long-recording.m4a -ss 00:13:31 -t 00:00:10 \
  -vn -ac 1 -ar 24000 -c:a pcm_s16le data/reference.wav
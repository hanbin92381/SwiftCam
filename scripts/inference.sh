#!/usr/bin/env bash

export PYTHONPATH="$(dirname "$0")/..${PYTHONPATH:+:$PYTHONPATH}"
exec python -P -m src.inference \
  --example motor          cameras/arc_right.json \
  --example race_car       cameras/static_right_45.json \
  --example jogging_man_1  cameras/arc_left.json \
  --example race_car_2     cameras/static_left_45.json \
  --example beach_man      videos/beach_man/camera.json \
  --example beach_woman    videos/beach_woman/camera.json \
  --example black_sedan    cameras/arc_up.json \
  "$@"

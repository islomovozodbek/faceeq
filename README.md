# FaceEQ 🎵👤

> Your head is a DJ controller. Turn left/right to scrub. Tilt up/down for speed. Close your eyes to pause.

## Setup

```bash
pip3 install opencv-python mediapipe pygame numpy
```

Drop any `.mp3` file in the folder, name it `track.mp3`, then:

```bash
python3 faceeq.py
```

## Controls

| Action | Effect |
|--------|--------|
| Turn head LEFT | Rewind |
| Turn head RIGHT | Fast forward |
| Tilt head UP | Speed up |
| Tilt head DOWN | Slow down |
| Close eyes | Pause |
| Open eyes | Resume |
| SPACE | Play/pause |
| R | Reset to start |
| Q | Quit |

## How it works

MediaPipe FaceMesh gives 478 face landmarks. Yaw (left/right rotation) is estimated by comparing the nose x-position relative to the eye midpoint. Pitch (up/down) is estimated from the ratio of nose-to-chin vs forehead-to-nose distance. EAR (Eye Aspect Ratio) detects eye closes.

## Hardware concept

A rotary encoder outputs angular displacement as pulses — your head rotation is the encoder. Yaw and pitch are two independent axes, each mapping to a different audio parameter. Same principle as a dual-axis potentiometer on a mixer.

## Easter egg

Wait 5 seconds after starting. 🐣

"""
BUILDCORED ORCAS — Day 05: FaceEQ + Rickroll
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
import pygame
import numpy as np
import sys
import os
import urllib.request
import time

# ── CONFIG ──────────────────────────────────────────────────────────────────────
MODEL_PATH   = "face_landmarker.task"
MODEL_URL    = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
TRACK_FILE   = "track.mp3"
TRACK_LENGTH = 180.0

YAW_DEAD_ZONE   = 5.0
SCRUB_SPEED     = 0.15
PITCH_DEAD_ZONE = 5.0
MIN_SPEED       = 0.5
MAX_SPEED       = 2.0
SMOOTHING       = 0.3
EAR_THRESHOLD   = 0.16

NOSE_TIP        = 1
CHIN            = 152
LEFT_EYE_OUTER  = 33
RIGHT_EYE_OUTER = 263
FOREHEAD        = 10
LEFT_EYE_LAND   = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_LAND  = [33,  160, 158, 133, 153, 144]
# ────────────────────────────────────────────────────────────────────────────────

def download_model():
    if not os.path.exists(MODEL_PATH):
        print("[INFO] Downloading face landmarker model (~30MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[INFO] Model downloaded.")

def estimate_head_pose(landmarks, w, h):
    nose      = landmarks[NOSE_TIP]
    left_eye  = landmarks[LEFT_EYE_OUTER]
    right_eye = landmarks[RIGHT_EYE_OUTER]
    forehead  = landmarks[FOREHEAD]
    chin      = landmarks[CHIN]
    eye_mid_x    = (left_eye.x + right_eye.x) / 2
    eye_distance = abs(right_eye.x - left_eye.x)
    yaw = ((nose.x - eye_mid_x) / eye_distance * 60) if eye_distance > 0 else 0
    forehead_to_nose = nose.y - forehead.y
    nose_to_chin     = chin.y - nose.y
    pitch = ((nose_to_chin / forehead_to_nose - 1.0) * 40) if forehead_to_nose > 0 else 0
    return yaw, pitch

def calc_ear(landmarks, eye_indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
    v1 = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    v2 = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    h1 = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return (v1 + v2) / (2.0 * h1)

def draw_text_centered(frame, text, y, scale, color=(255,255,255), thickness=3):
    h, w = frame.shape[:2]
    size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)[0]
    x = (w - size[0]) // 2
    cv2.putText(frame, text, (x+3, y+3), cv2.FONT_HERSHEY_DUPLEX, scale, (0,0,0), thickness+3)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, thickness)

def main():
    download_model()

    if not os.path.exists(TRACK_FILE):
        print(f"[ERROR] '{TRACK_FILE}' not found!")
        sys.exit(1)

    options = FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    landmarker = FaceLandmarker.create_from_options(options)

    pygame.mixer.init(frequency=44100)
    pygame.mixer.music.load(TRACK_FILE)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("[ERROR] No webcam found.")
        sys.exit(1)

    ret, test_frame = cap.read()
    FRAME_H, FRAME_W = test_frame.shape[:2]

    is_playing     = False
    track_position = 0.0
    playback_speed = 1.0
    smooth_yaw     = 0.0
    smooth_pitch   = 0.0
    current_yaw    = 0.0
    current_pitch  = 0.0
    eyes_closed    = False

    rick_state       = "IDLE"
    rick_timer       = 0.0
    eyes_were_closed = False

    pygame.mixer.music.play()
    is_playing = True

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame     = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result    = landmarker.detect(mp_image)

        eyes_closed = False

        if result.face_landmarks:
            lm = result.face_landmarks[0]
            raw_yaw, raw_pitch = estimate_head_pose(lm, FRAME_W, FRAME_H)
            smooth_yaw   += SMOOTHING * (raw_yaw   - smooth_yaw)
            smooth_pitch += SMOOTHING * (raw_pitch - smooth_pitch)
            current_yaw   = smooth_yaw
            current_pitch = smooth_pitch

            left_ear  = calc_ear(lm, LEFT_EYE_LAND,  FRAME_W, FRAME_H)
            right_ear = calc_ear(lm, RIGHT_EYE_LAND, FRAME_W, FRAME_H)
            eyes_closed = (left_ear + right_ear) / 2.0 < EAR_THRESHOLD

            if rick_state in ("IDLE", "DONE"):
                if abs(current_yaw) > YAW_DEAD_ZONE and is_playing:
                    scrub_amount   = current_yaw - (YAW_DEAD_ZONE if current_yaw > 0 else -YAW_DEAD_ZONE)
                    track_position = max(0, min(TRACK_LENGTH, track_position + (scrub_amount / 25.0) * SCRUB_SPEED))
                    pygame.mixer.music.set_pos(track_position)
                if abs(current_pitch) > PITCH_DEAD_ZONE:
                    pitch_amount   = current_pitch - (PITCH_DEAD_ZONE if current_pitch > 0 else -PITCH_DEAD_ZONE)
                    playback_speed = max(MIN_SPEED, min(MAX_SPEED, 1.0 + (pitch_amount / 20.0) * (MAX_SPEED - 1.0)))
                else:
                    playback_speed = 1.0

            nose = lm[NOSE_TIP]
            cv2.circle(frame, (int(nose.x * FRAME_W), int(nose.y * FRAME_H)), 6, (0, 255, 255), -1)

        # ── eye-close pause (any time after sequence) ─────────────────────────
        if rick_state == "DONE":
            if eyes_closed and is_playing:
                pygame.mixer.music.pause()
                is_playing = False
            elif not eyes_closed and not is_playing:
                pygame.mixer.music.unpause()
                is_playing = True

        # ── RICKROLL STATE MACHINE ────────────────────────────────────────────
        now = time.time()

        if rick_state == "IDLE" and is_playing and track_position > 5:
            rick_state = "TITLE"
            rick_timer = now

        elif rick_state == "TITLE":
            draw_text_centered(frame, "IMAGINE GETTING", FRAME_H//2 - 60, 1.8)
            draw_text_centered(frame, "RICKROLLED.", FRAME_H//2 + 60, 2.4)
            if now - rick_timer > 3:
                rick_state = "BUT_IMAGINE"
                rick_timer = now

        elif rick_state == "BUT_IMAGINE":
            draw_text_centered(frame, "BUT IMAGINE A LIFE", FRAME_H//2 - 60, 1.6)
            draw_text_centered(frame, "WITHOUT GETTING RICKROLLED.", FRAME_H//2 + 40, 1.4)
            if now - rick_timer > 3:
                rick_state = "CLOSE_EYES"
                rick_timer = now

        elif rick_state == "CLOSE_EYES":
            draw_text_centered(frame, "CLOSE YOUR EYES.", FRAME_H//2, 2.0)
            if eyes_closed:
                pygame.mixer.music.pause()
                is_playing = False
                rick_state = "EYES_SHUT"
                rick_timer = now
                eyes_were_closed = True

        elif rick_state == "EYES_SHUT":
            draw_text_centered(frame, "...", FRAME_H//2, 2.5)
            if eyes_closed and is_playing:
                pygame.mixer.music.pause()
                is_playing = False
            if not eyes_closed and eyes_were_closed and now - rick_timer > 0.5:
                rick_state = "RIGHT"
                rick_timer = now

        elif rick_state == "RIGHT":
            draw_text_centered(frame, "RIGHT.", FRAME_H//2, 2.5)
            if now - rick_timer > 2:
                rick_state = "PUNCHLINE"
                rick_timer = now
                pygame.mixer.music.unpause()
                is_playing = True

        elif rick_state == "PUNCHLINE":
            draw_text_centered(frame, "THERE'S NO LIFE WITHOUT", FRAME_H//2 - 50, 1.5)
            draw_text_centered(frame, "GETTING RICKROLLED!", FRAME_H//2 + 50, 1.9)
            if now - rick_timer > 4:
                rick_state = "DONE"

        # ── HUD always visible ────────────────────────────────────────────────
        status       = "PLAYING" if is_playing else "PAUSED"
        status_color = (0, 255, 0) if is_playing else (0, 100, 255)
        cv2.rectangle(frame, (0, 0), (300, 130), (0, 0, 0), -1)
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        cv2.putText(frame, f"Yaw:   {current_yaw:+.1f}", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
        cv2.putText(frame, f"Pitch: {current_pitch:+.1f}", (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
        cv2.putText(frame, f"Speed: {playback_speed:.2f}x", (10, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,200,255), 1)
        cv2.putText(frame, f"Pos:   {track_position:.1f}s", (10, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
        cv2.putText(frame, "SPACE=pause  r=reset  q=quit", (10, FRAME_H-15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100,100,100), 1)

        cv2.imshow("FaceEQ", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" ") and rick_state in ("IDLE", "DONE"):
            if is_playing:
                pygame.mixer.music.pause()
                is_playing = False
            else:
                pygame.mixer.music.unpause()
                is_playing = True
        elif key == ord("r"):
            track_position = 0.0
            pygame.mixer.music.rewind()
            rick_state = "IDLE"
            is_playing = True

        if is_playing:
            track_position += (1/30.0) * playback_speed
            track_position  = min(track_position, TRACK_LENGTH)

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    pygame.mixer.quit()

if __name__ == "__main__":
    main()

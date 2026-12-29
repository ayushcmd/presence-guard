# PresenceGuard

A lightweight webcam presence monitor for online meetings and classes. It gives a spoken alert, using the participant's name, when that person is not visible.

## Author

- Name: Ayush Raj
- Roll number: 24a12res897
- Email: ayush_24a12res897@iitp.ac.in
- Program: PBEL Virtual Internship in Artificial Intelligence
- Internship ID: PBEL/MICR0/2026/007

## Problem statement

In online meetings and classes, a participant may switch off the camera, walk away, or place a still picture in front of the camera. A host cannot easily watch for this while presenting.

## Purpose

To notice these situations automatically, announce them by name, and keep a simple record of how long each one lasted. The project applies computer vision (week 7 of the internship) to an everyday problem.

## Features

| State | Meaning | When the alert is spoken |
|---|---|---|
| CHECKING | New face, waiting for a blink | No alert |
| PRESENT | A face is visible and has blinked | No alert |
| AWAY | No face in the frame | After 10 seconds |
| CAMERA_OFF | Frame is dark, frozen or unreadable | After 10 seconds |
| PHONE | The face is inside a detected mobile phone | After 3 seconds |
| STILL | No blink: 10 seconds for a new face, 15 seconds after that | When the limit is reached |

Alerts repeat every 30 seconds while the problem continues. Finished episodes are saved to `logs/events.csv`.

## How it works

```
Webcam -> OpenCV frame -> dark or frozen check -> MediaPipe Face Mesh
       -> eye aspect ratio (blink) -> state logic -> voice alert and CSV log
```

The eye aspect ratio compares the height of an eye with its width. It drops when the eye closes; a drop followed by a rise counts as one blink.

## Tech stack

| Tool | Use |
|---|---|
| Python 3.11 | Language |
| OpenCV | Camera capture and display |
| MediaPipe | Face landmarks and phone detection (EfficientDet-Lite0, pre-trained) |
| NumPy | Frame checks |
| pyttsx3 | Offline text to speech |
| csv (standard library) | Event log |

## Project structure

```
PresenceGuard/
  app.py            camera loop, face detection, voice and logging
  monitor.py        presence states, timers and blink logic
  test_monitor.py   unit tests
  requirements.txt  dependencies
  README.md         documentation
```

## Installation

1. Install Python 3.11.
2. Open a terminal in the project folder and create a virtual environment:
   `python -m venv .venv`
3. Activate it. Windows: `.venv\Scripts\activate`. Linux or macOS: `source .venv/bin/activate`
4. Run `pip install -r requirements.txt`
5. Linux only: `sudo apt install espeak-ng` for the voice.

## Usage

Run `python app.py`, type your name, and press `q` in the video window to quit.

## Testing

Run `python -m unittest` to test the state logic. These tests do not use a camera.

Manual checks to perform on your machine:

| Check | Expected | Result |
|---|---|---|
| Sit normally and blink | CHECKING, then PRESENT | Not yet tested |
| Leave the frame for 10 seconds | AWAY alert | Not yet tested |
| Cover the camera for 10 seconds | CAMERA_OFF alert | Not yet tested |
| Show a face on a phone screen | PHONE alert | Not yet tested |
| Show a still photo of a face for 10 seconds | STILL warning | Not yet tested |

## Limitations

- Phone detection can miss a phone held very close, partly out of frame or in poor light. Tablets, monitors and printed photos may not be detected.
- The first run needs internet to download the phone detection model.

- It detects that a face is present, not whose face it is. The name is the one typed at start.
- It watches one face from the local webcam only.
- A replayed video can pass the blink check.
- Poor light or glasses can cause missed blinks and false warnings.
- It does not connect to Zoom, Google Meet or Microsoft Teams.
- Another app may already be using the camera, which can stop it from opening.

## Privacy and consent

Video is processed on the computer and is not saved or uploaded. Only the name, event type, time and duration are logged. Tell people they are being monitored and get their agreement. Treat alerts as hints, not proof of misconduct.

## Future scope

- Screen capture to work alongside Zoom, Google Meet and Microsoft Teams
- Several participants with name labels read by OCR
- Official platform integration
- A report dashboard

## References

- OpenCV documentation: https://docs.opencv.org
- MediaPipe: https://github.com/google-ai-edge/mediapipe
- pyttsx3: https://github.com/nateshmbhat/pyttsx3
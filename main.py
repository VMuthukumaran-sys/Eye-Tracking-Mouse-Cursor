import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import pyautogui


HOST = "127.0.0.1"
PORT = 8000
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
BLINK_THRESHOLD = 0.009
HEAD_TURN_THRESHOLD = 0.18
HEAD_TURN_HOLD_SECONDS = 0.7
CURSOR_SMOOTHING = 0.2
pyautogui.PAUSE = 0


class EyeTracker:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.tracking_enabled = True
        self.camera_enabled = False
        self.sensitivity = 2.0
        self.camera_connected = False
        self.face_detected = False
        self.error: str | None = None
        self.frame: bytes | None = None
        self.screen_width, self.screen_height = pyautogui.size()

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "tracking_enabled": self.tracking_enabled,
                "camera_enabled": self.camera_enabled,
                "sensitivity": self.sensitivity,
                "camera_connected": self.camera_connected,
                "face_detected": self.face_detected,
                "error": self.error,
                "screen": {
                    "width": self.screen_width,
                    "height": self.screen_height,
                },
            }

    def update_settings(self, settings: dict[str, Any]) -> None:
        with self.lock:
            if "tracking_enabled" in settings:
                self.tracking_enabled = settings["tracking_enabled"]
            if "camera_enabled" in settings:
                self.camera_enabled = settings["camera_enabled"]
                if self.camera_enabled:
                    self.error = None
            if "sensitivity" in settings:
                self.sensitivity = settings["sensitivity"]

    def run(self) -> None:
        camera: cv2.VideoCapture | None = None
        face_mesh: Any = None
        smoothed_x: float | None = None
        smoothed_y: float | None = None
        head_turn_started_at: float | None = None
        head_turn_armed = True
        left_eye_was_closed = False

        try:
            while not self.stop_event.is_set():
                with self.lock:
                    camera_enabled = self.camera_enabled

                if not camera_enabled:
                    if camera is not None:
                        camera.release()
                        camera = None
                        face_mesh.close()
                        face_mesh = None
                        smoothed_x = None
                        smoothed_y = None
                        head_turn_started_at = None
                        head_turn_armed = True
                        left_eye_was_closed = False
                        with self.lock:
                            self.camera_connected = False
                            self.face_detected = False
                            self.frame = None
                    self.stop_event.wait(0.1)
                    continue

                if camera is None:
                    camera = cv2.VideoCapture(0)
                    if not camera.isOpened():
                        camera.release()
                        camera = None
                        with self.lock:
                            self.camera_enabled = False
                            self.camera_connected = False
                            self.error = (
                                "Camera unavailable. Check your camera connection and permissions."
                            )
                        continue
                    face_mesh = mp.solutions.face_mesh.FaceMesh(
                        refine_landmarks=True,
                        max_num_faces=1,
                    )
                    with self.lock:
                        self.camera_connected = True
                        self.error = None

                success, frame = camera.read()
                if not success:
                    with self.lock:
                        self.camera_enabled = False
                        self.camera_connected = False
                        self.error = "The camera stopped sending frames."
                    continue

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                output = face_mesh.process(rgb_frame)
                landmarks_found = output.multi_face_landmarks
                frame_height, frame_width, _ = frame.shape
                with self.lock:
                    tracking_enabled = self.tracking_enabled
                    sensitivity = self.sensitivity
                    self.face_detected = bool(landmarks_found)

                if landmarks_found:
                    landmarks = landmarks_found[0].landmark
                    eye_corners = (landmarks[33].x, landmarks[263].x)
                    eye_width = abs(eye_corners[1] - eye_corners[0])
                    if eye_width > 0:
                        eye_center_x = sum(eye_corners) / 2
                        nose_offset = (landmarks[1].x - eye_center_x) / eye_width
                        head_is_turned = abs(nose_offset) > HEAD_TURN_THRESHOLD
                    else:
                        head_is_turned = False

                    if head_is_turned:
                        if head_turn_started_at is None:
                            head_turn_started_at = time.monotonic()
                        elif (
                            head_turn_armed
                            and time.monotonic() - head_turn_started_at
                            >= HEAD_TURN_HOLD_SECONDS
                        ):
                            tracking_enabled = not tracking_enabled
                            head_turn_armed = False
                            smoothed_x = None
                            smoothed_y = None
                            with self.lock:
                                self.tracking_enabled = tracking_enabled
                    else:
                        head_turn_started_at = None
                        head_turn_armed = True

                    if tracking_enabled:
                        for index, landmark in enumerate(landmarks[474:478]):
                            x = int(landmark.x * frame_width)
                            y = int(landmark.y * frame_height)
                            cv2.circle(frame, (x, y), 3, (0, 255, 0))
                            if index == 1:
                                sensitive_x = (landmark.x - 0.5) * sensitivity + 0.5
                                sensitive_y = (landmark.y - 0.5) * sensitivity + 0.5
                                board_x = int(sensitive_x * self.screen_width)
                                board_y = int(sensitive_y * self.screen_height)
                                board_x = max(0, min(self.screen_width - 1, board_x))
                                board_y = max(0, min(self.screen_height - 1, board_y))
                                if smoothed_x is None:
                                    smoothed_x = board_x
                                    smoothed_y = board_y
                                else:
                                    smoothed_x += CURSOR_SMOOTHING * (board_x - smoothed_x)
                                    smoothed_y += CURSOR_SMOOTHING * (board_y - smoothed_y)
                                pyautogui.moveTo(round(smoothed_x), round(smoothed_y))

                    left_eye_top = landmarks[LEFT_EYE_TOP]
                    left_eye_bottom = landmarks[LEFT_EYE_BOTTOM]
                    eye_gap = abs(left_eye_bottom.y - left_eye_top.y)
                    left_eye_closed = eye_gap < BLINK_THRESHOLD
                    top_point = (
                        int(left_eye_top.x * frame_width),
                        int(left_eye_top.y * frame_height),
                    )
                    bottom_point = (
                        int(left_eye_bottom.x * frame_width),
                        int(left_eye_bottom.y * frame_height),
                    )
                    color = (0, 0, 255) if left_eye_closed else (255, 255, 0)
                    cv2.circle(frame, top_point, 3, color)
                    cv2.circle(frame, bottom_point, 3, color)

                    if tracking_enabled and left_eye_closed and not left_eye_was_closed:
                        pyautogui.click()
                    left_eye_was_closed = left_eye_closed

                cv2.rectangle(
                    frame,
                    (int(frame_width * 0.25), int(frame_height * 0.25)),
                    (int(frame_width * 0.75), int(frame_height * 0.75)),
                    (255, 0, 0),
                    2,
                )
                status_text = "TRACKING: ON" if tracking_enabled else "TRACKING: PAUSED"
                status_color = (0, 200, 0) if tracking_enabled else (0, 0, 255)
                cv2.putText(
                    frame,
                    status_text,
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    status_color,
                    2,
                )
                encoded, jpeg = cv2.imencode(".jpg", frame)
                if encoded:
                    with self.lock:
                        self.frame = jpeg.tobytes()
        finally:
            if camera is not None:
                camera.release()
            if face_mesh is not None:
                face_mesh.close()


class WebHandler(BaseHTTPRequestHandler):
    tracker: EyeTracker

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            page = Path(__file__).with_name("index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
        elif self.path == "/api/status":
            self._send_json(200, self.tracker.status())
        elif self.path == "/stream":
            self._stream_camera()
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/api/settings":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 4096:
                raise ValueError("Request body must be between 1 and 4096 bytes.")
            settings = json.loads(self.rfile.read(length))
            if not isinstance(settings, dict) or not settings:
                raise ValueError("Provide at least one setting to update.")
            if "tracking_enabled" in settings and type(settings["tracking_enabled"]) is not bool:
                raise ValueError("tracking_enabled must be a boolean.")
            if "camera_enabled" in settings and type(settings["camera_enabled"]) is not bool:
                raise ValueError("camera_enabled must be a boolean.")
            if "sensitivity" in settings:
                sensitivity = settings["sensitivity"]
                if (
                    isinstance(sensitivity, bool)
                    or not isinstance(sensitivity, (int, float))
                    or not 1 <= sensitivity <= 3
                ):
                    raise ValueError("sensitivity must be between 1 and 3.")
            if set(settings) - {"tracking_enabled", "camera_enabled", "sensitivity"}:
                raise ValueError("Unknown setting.")
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
            self._send_json(400, {"error": str(error)})
            return

        self.tracker.update_settings(settings)
        self._send_json(200, self.tracker.status())

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        response = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def _stream_camera(self) -> None:
        self.send_response(200)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while not self.tracker.stop_event.is_set():
                with self.tracker.lock:
                    frame = self.tracker.frame
                if frame:
                    self.wfile.write(
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
                        + frame
                        + b"\r\n"
                    )
                    self.wfile.flush()
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError):
            return

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[web] {self.address_string()} - {format % args}")


def main() -> None:
    tracker = EyeTracker()
    WebHandler.tracker = tracker
    tracking_thread = threading.Thread(target=tracker.run, daemon=True)
    tracking_thread.start()
    server = ThreadingHTTPServer((HOST, PORT), WebHandler)
    server.daemon_threads = True
    print(f"Eye Controller is ready at http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Eye Controller...")
    finally:
        tracker.stop_event.set()
        server.server_close()
        tracking_thread.join(timeout=3)


if __name__ == "__main__":
    main()

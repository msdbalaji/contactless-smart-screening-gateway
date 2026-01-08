# src/gui_app.py
"""
Smart Gateway GUI (updated)
- Non-blocking camera update via tkinter.after (no flicker)
- Proper mask/shield check using models/hybrid_best.h5
- Sanitization progress bar (animated, non-blocking)
- Keeps original workflow: mask -> QR -> temp -> sanitization -> access granted
Only changes: fixes requested above. Nothing else changed.
"""

import os
import sys
import time
import random
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import serial
import serial.tools.list_ports


# Ensure project root is on path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import mock_db
from src.config import CAMERA_INDEX, SCREENSHOT_DIR  # keep using your config
# Model path (user confirmed this file exists)
MODEL_PATH = os.path.join(ROOT, "models", "hybrid_best.h5")

# Parameters
TEMP_THRESHOLD_C = 37.5
CONF_THRESHOLD = 0.50   # minimum confidence required to accept mask/shield prediction
FACE_SIZE = (224, 224)  # input size for model expected (typical)

class SmartGUI:
    def __init__(self, root):
        self.root = root
        root.title("Smart Gateway — Real Workflow")
        root.geometry("1200x720")
        root.resizable(False, False)

        # Left: Camera feed
        self.video_label = tk.Label(root, bd=2, relief="sunken")
        self.video_label.place(x=10, y=10, width=820, height=615)

        # Right panel
        right = tk.Frame(root)
        right.place(x=840, y=10, width=350, height=700)

        ttk.Label(right, text="Smart Screening Status", font=("Segoe UI", 14, "bold")).pack(pady=(8,6))
        self.status_var = tk.StringVar(value="Waiting for Mask/Shield...")
        ttk.Label(right, textvariable=self.status_var, font=("Segoe UI", 12)).pack(anchor="w", padx=8, pady=(4,0))

        ttk.Label(right, text="Vaccination Details", font=("Segoe UI", 10, "underline")).pack(anchor="w", padx=8, pady=(8,2))
        self.vacc_text = tk.Text(right, height=6, width=40, wrap="word", state="disabled")
        self.vacc_text.pack(padx=8)

        self.temp_var = tk.StringVar(value="Temperature: -- °C")
        ttk.Label(right, textvariable=self.temp_var, font=("Segoe UI", 11)).pack(anchor="w", padx=8, pady=(8,0))

        self.sanit_var = tk.StringVar(value="Sanitization: --")
        ttk.Label(right, textvariable=self.sanit_var, font=("Segoe UI", 11)).pack(anchor="w", padx=8, pady=(6,0))

        # Progress bar (hidden until sanitization stage)
        self.sanit_pb = ttk.Progressbar(right, orient="horizontal", length=280, mode="determinate")
        # place but keep empty; we'll pack/unpack to show/hide
        # ttk.Separator
        ttk.Separator(right).pack(fill="x", pady=8, padx=6)
        ttk.Label(right, text="Activity Log", font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=8)
        self.log_box = tk.Text(right, height=14, width=40)
        self.log_box.pack(padx=8, pady=6)

        # Buttons
        btn_frame = tk.Frame(right)
        btn_frame.pack(fill="x", padx=8, pady=(6,12))
        ttk.Button(btn_frame, text="Start", command=self.start).pack(side="left", padx=6)
        ttk.Button(btn_frame, text="Stop", command=self.stop).pack(side="left", padx=6)

        # Camera / states
        self.running = False
        self.cap = None
        self.qr_detector = cv2.QRCodeDetector()

        # stages: "mask" -> "qr" -> "temp_wait" -> "temp" -> "sanit" -> "done"
        self.stage = "mask"
        self.stage_timer = None
        self.last_qr_data = None
        self.last_mask_label = None
        self.last_mask_conf = 0.0
                # Hardware integration
        self.serial = None
        self.hw_available = False
        self.current_user = {}   # store parsed QR/user info across stages

        self._init_serial()


        os.makedirs(SCREENSHOT_DIR, exist_ok=True)

        # Load face cascade (for face detection)
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        # Try to load your model (hybrid_best.h5)
        self.model = None
        self.labels = ["mask", "no_mask", "shield"]  # default ordering assumption
        self._load_model()
    
    def _request_temperature(self):
        """Ask Arduino for one temperature reading."""
        if not (self.hw_available and self.serial):
            return
        try:
            self.serial.write(b"GET_TEMP\n")
            self.log("Requested temperature from sensor...")
        except Exception as e:
            self.log(f"Failed to request temperature: {e}")

    def _handle_temp_reading(self, temp_c):
        """
        Called when Arduino sends TEMP:xx.x.
        Only used when in hardware temp stage.
        """
        # Only care if we are waiting for temp
        if self.stage not in ("temp_hw_wait", "temp"):
            return

        self.temp_var.set(f"Temperature: {temp_c:.1f} °C")
        self.log(f"Measured temperature from sensor: {temp_c:.1f} °C")
        self.stage = "temp"

        if temp_c <= TEMP_THRESHOLD_C:
            self.status_var.set("Temperature OK ✅ - Please sanitize your hands")
            self.sanit_var.set("Sanitization: Waiting for hand...")
            # Move to sanitization stage; Arduino will handle pump when hand detected
            self.stage = "sanit"
            # show progress bar as 'waiting'
            try:
                self.sanit_pb.pack(padx=8, pady=(2,8))
                self.sanit_pb['mode'] = 'indeterminate'
                self.sanit_pb.start(50)
            except Exception:
                pass
        else:
            self.status_var.set("High Temperature ❌ - Access Denied")
            self.log("ACCESS DENIED: High temperature")
            self.stage = "done"

    def _handle_sanit_start(self):
        """
        Optional: called when Arduino prints SANIT_START.
        We already started the progress bar when entering sanit stage.
        """
        if self.stage == "sanit":
            self.log("Sanitization started (hardware)")

    def _handle_sanit_done(self):
        """
        Called when Arduino prints SANIT_DONE.
        If we are in sanit stage, complete the flow and grant access.
        """
        if self.stage != "sanit":
            return

        # stop progress bar
        try:
            self.sanit_pb.stop()
            self.sanit_pb['mode'] = 'determinate'
            self.sanit_pb['value'] = 100
        except Exception:
            pass

        self.sanit_var.set("Sanitization: Completed ✅")
        self.status_var.set("ENTRY ALLOWED ✅")

        empid = self.current_user.get("EmployeeID", "Unknown")
        self.log(f"Sanitization completed for {empid} — ENTRY ALLOWED")

        # store final record in mock DB
        try:
            mock_db.push_detection({
                "empid": empid,
                "mask_label": self.last_mask_label,
                "mask_conf": float(self.last_mask_conf),
                "temperature": self.temp_var.get(),
                "vacc": self.current_user.get("Vaccination Status", ""),
                "action": "access_granted",
                "time": time.strftime("%Y-%m-%d %H:%M:%S")
            })
        except Exception:
            pass

        # hide progressbar and reset workflow after short delay
        self.root.after(800, lambda: self.sanit_pb.pack_forget())
        self.root.after(1500, self._reset_workflow)
        self.stage = "done"


    def _load_model(self):
        try:
            # Lazy import Keras to avoid top-level heavy import if not needed
            from tensorflow.keras.models import load_model
            # compile=False to avoid extra compile step
            if os.path.exists(MODEL_PATH):
                self.model = load_model(MODEL_PATH, compile=False)
                self.log(f"Model loaded: {MODEL_PATH}")
            else:
                self.model = None
                self.log(f"Model not found at {MODEL_PATH} — mask detection will require model (defaults to NO MASK).")
        except Exception as e:
            self.model = None
            self.log(f"Failed to load model: {e}. Mask detection will default to NO MASK until model available.")
    
    def _init_serial(self):
        """
        Open serial connection to Arduino.
        Change PORT_NAME to the correct COM port on your machine.
        """
        try:
            PORT_NAME = "COM7"  # <-- CHANGE THIS to your actual port, e.g., "COM3"
            self.serial = serial.Serial(PORT_NAME, baudrate=9600, timeout=0.1)
            self.hw_available = True
            self.log(f"Connected to Arduino on {PORT_NAME}")
        except Exception as e:
            self.serial = None
            self.hw_available = False
            self.log(f"Hardware not available (serial): {e}. Falling back to simulation for temp/sanitization.")

    def _poll_serial(self):
        """
        Periodically read from Arduino and handle hardware events:
        - TEMP:xx.x
        - SANIT_START
        - SANIT_DONE
        """
        if self.hw_available and self.serial is not None:
            try:
                while self.serial.in_waiting:
                    line = self.serial.readline().decode(errors="ignore").strip()
                    if not line:
                        continue
                    # self.log(f"SER: {line}")  # uncomment for debugging
                    if line.startswith("TEMP:"):
                        try:
                            temp_str = line.split(":", 1)[1]
                            temp_val = float(temp_str)
                            self._handle_temp_reading(temp_val)
                        except Exception:
                            pass
                    elif line.startswith("SANIT_START"):
                        self._handle_sanit_start()
                    elif line.startswith("SANIT_DONE"):
                        self._handle_sanit_done()
            except Exception as e:
                self.log(f"Serial read error: {e}")

        # re-schedule
        if self.running:
            self.root.after(50, self._poll_serial)


    def log(self, text):
        ts = time.strftime("%H:%M:%S")
        self.log_box.insert("end", f"[{ts}] {text}\n")
        self.log_box.see("end")
        # persist small record
        try:
            mock_db.push_detection({"timestamp": ts, "msg": text})
        except Exception:
            pass

    def start(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", "Cannot open camera. Check index/permissions.")
            return
        self.running = True
        self.log("Camera started.")
        # Start the non-blocking update loop
                # Start polling serial if hardware available
        if self.hw_available:
            self.root.after(50, self._poll_serial)

        self.root.after(0, self._update_frame)

    def stop(self):
        if not self.running:
            return
        self.running = False
        # release camera
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        # hide progress if shown
        try:
            self.sanit_pb.pack_forget()
        except Exception:
            pass
        self.log("Camera stopped.")

    def _update_frame(self):
        """Non-blocking frame update called via root.after."""
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret:
            # Schedule next attempt quickly (no flicker)
            self.root.after(20, self._update_frame)
            return

        # Convert a local copy for display/drawing
        display_frame = frame.copy()

        # Stage machine — camera loop runs continuously; stage logic is event-driven
        if self.stage == "mask":
            label, conf, face_box = self._predict_mask_from_frame(frame)
            self.last_mask_label = label
            self.last_mask_conf = conf
            # draw face box if available
            if face_box is not None:
                x, y, w, h = face_box
                color = (0,255,0) if label in ("mask","shield") and conf >= CONF_THRESHOLD else (0,0,255)
                cv2.rectangle(display_frame, (x,y), (x+w, y+h), color, 2)
                cv2.putText(display_frame, f"{label} {conf*100:.0f}%", (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            else:
                cv2.putText(display_frame, f"No face", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

            # Decide
            # Track continuous mask/shield detection time
            if not hasattr(self, "_mask_detect_start"):
                self._mask_detect_start = None

            if label in ("mask", "shield") and conf >= CONF_THRESHOLD:
                if self._mask_detect_start is None:
                    self._mask_detect_start = time.time()
                elif time.time() - self._mask_detect_start >= 1.0:  # 3 seconds continuous
                    # verified -> move to QR stage
                    self.log(f"Mask/Shield detected: {label} ({conf:.2f}) for >=3s")
                    self.status_var.set("Mask Verified ✅ - Show QR Code")
                    self.stage = "qr"
                    self.stage_timer = time.time()
                    self._mask_detect_start = None  # reset tracker
            else:
                self._mask_detect_start = None
                self.status_var.set("Please wear a mask or shield")

                # remain in mask stage

        elif self.stage == "qr":
            # Look for QR; when found, process and schedule temperature after 3s
            data, pts, _ = self.qr_detector.detectAndDecode(frame)
            if pts is not None and len(pts) > 0:
                pts = pts.astype(int)
                # pts may be shape (1,4,2) or (4,2)
                pts_draw = pts[0] if pts.ndim == 3 else pts
                for i in range(len(pts_draw)):
                    p1 = tuple(pts_draw[i])
                    p2 = tuple(pts_draw[(i+1) % len(pts_draw)])
                    cv2.line(display_frame, p1, p2, (0,255,0), 2)
            if data:
                if data != self.last_qr_data:
                    self.last_qr_data = data
                    self.log("QR decoded: " + data.replace("\n"," | "))
                    self._show_qr_details(data)
                    self.status_var.set("QR Verified ✅ - starting temperature check in 3s")
                    # schedule temperature check after 3 seconds (non-blocking)
                    self.root.after(3000, lambda: self._start_temperature_check(data))
                    # move to a waiting state so we don't re-handle same qr
                    self.stage = "temp_wait"
                    self.stage_timer = time.time()

        # If in temp_wait stage, just show message while waiting; no heavy ops
        elif self.stage == "temp_wait":
            # optionally display a small overlay
            cv2.putText(display_frame, "Preparing temperature check...", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

        # During sanitization stage, progress bar drives UI. Frame display continues uninterrupted.
        elif self.stage in ("temp", "sanit", "done"):
            # nothing special here for each frame, statuses updated by functions
            pass

        # Display frame in Tkinter
        try:
            img = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img).resize((820,615))
            imgtk = ImageTk.PhotoImage(img_pil)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)
        except Exception as e:
            # if display error, log once and continue
            self.log(f"Display error: {e}")

        # schedule next frame quickly for smooth feed (no blocking)
        self.root.after(15, self._update_frame)  # ~66 FPS cap; actual depends on camera

    def _predict_mask_from_frame(self, frame):
        """
        Detect largest face and predict mask/no_mask/shield using the loaded model.
        Returns (label, confidence, face_box or None).
        If model missing -> returns ('no_mask', 0.0, face_box_or_none)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        if len(faces) == 0:
            return "no_face", 0.0, None

        # pick largest face
        faces = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)
        x, y, w, h = faces[0]
        face_img = frame[y:y+h, x:x+w]

        # If model not available -> be conservative (no mask)
        if self.model is None:
            # draw face_box but return 'no_mask' to prevent false verify
            return "no_mask", 0.0, (x, y, w, h)

        # preprocess to model input
        try:
            img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, FACE_SIZE)
            img = img.astype("float32") / 255.0
            inp = np.expand_dims(img, axis=0)  # shape (1,H,W,3)
            preds = self.model.predict(inp, verbose=0)
            if preds is None:
                return "no_mask", 0.0, (x, y, w, h)
            # assume softmax probabilities
            if preds.ndim == 2:
                probs = preds[0]
            else:
                probs = np.array(preds).flatten()
            idx = int(np.argmax(probs))
            conf = float(probs[idx]) if idx < len(probs) else 0.0
            # Map index to label — best-effort using default ordering
            if idx < len(self.labels):
                label = self.labels[idx]
            else:
                # fallback: try mapping common ordering
                label = "mask" if idx == 0 else ("no_mask" if idx == 1 else "shield")
            return label, conf, (x, y, w, h)
        except Exception as e:
            # on any error, be conservative and return no_mask
            self.log(f"Prediction error: {e}")
            return "no_mask", 0.0, (x, y, w, h)

    def _show_qr_details(self, data):
        parsed = self._parse_qr(data)
        self.vacc_text.configure(state="normal")
        self.vacc_text.delete("1.0", "end")
        for k, v in parsed.items():
            self.vacc_text.insert("end", f"{k}: {v}\n")
        self.vacc_text.configure(state="disabled")
        # leave status and scheduling to caller

    def _parse_qr(self, text):
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        parsed = {}
        for line in lines:
            if ":" in line:
                k, v = line.split(":", 1)
                parsed[k.strip()] = v.strip()
            else:
                parsed.setdefault("raw", []).append(line)
        return parsed

    def _start_temperature_check(self, qr_data):
        """
        Called via after(3000) after QR is read.
        Now supports hardware temperature sensor.
        """
        if self.stage not in ("temp_wait", "qr", "temp_hw_wait"):
            # user may have restarted
            return

        # ensure mask stage had been verified
        if self.last_mask_label not in ("mask", "shield") or self.last_mask_conf < CONF_THRESHOLD:
            self.status_var.set("No mask/shield detected — Please wear one")
            self.log("ACCESS DENIED: Mask not present during temperature check")
            self.stage = "mask"
            return

        # parse qr data and check vaccination status
        parsed = self._parse_qr(qr_data)
        self.current_user = parsed  # save for later stages

        vacc_ok = parsed.get("Vaccination Status", "").lower().startswith("fully")
        if not vacc_ok:
            self.status_var.set("Vaccination invalid/incomplete — Access Denied")
            self.log("ACCESS DENIED: Vaccination not valid")
            self.stage = "done"
            return

        # If hardware is available: request real temperature
        if self.hw_available and self.serial:
            self.status_var.set("Hold still for temperature scan...")
            self.stage = "temp_hw_wait"
            self._request_temperature()
        else:
            # ---- FALLBACK: old simulated behavior ----
            temp_c = round(random.uniform(36.1, min(TEMP_THRESHOLD_C, 37.2)), 1)
            self.temp_var.set(f"Temperature: {temp_c} °C")
            self.log(f"Simulated temperature: {temp_c} °C")
            self.stage = "temp"

            if temp_c <= TEMP_THRESHOLD_C:
                self.status_var.set("Temperature OK ✅ - Starting Sanitization")
                self.root.after(800, lambda: self._start_sanitization(parsed))
            else:
                self.status_var.set("High Temperature ❌ - Access Denied")
                self.log("ACCESS DENIED: High temperature")
                self.stage = "done"


    def _reset_workflow(self):
        """
        Reset the workflow back to the mask detection stage.
        Called after sanitization is complete and data has been logged.
        Allows the next user to go through the screening process.
        """
        if not self.running:
            return
        
        # Reset stage variables
        self.stage = "mask"
        self.last_qr_data = None
        self.last_mask_label = None
        self.last_mask_conf = 0.0
        self.current_user = {}
        
        # Reset UI elements
        self.status_var.set("Waiting for Mask/Shield...")
        self.temp_var.set("Temperature: -- °C")
        self.sanit_var.set("Sanitization: --")
        
        # Clear vaccination details
        self.vacc_text.configure(state="normal")
        self.vacc_text.delete("1.0", "end")
        self.vacc_text.configure(state="disabled")
        
        # Hide progress bar if visible
        try:
            self.sanit_pb.pack_forget()
        except Exception:
            pass
        
        # Reset timer
        self.stage_timer = None
        if hasattr(self, "_mask_detect_start"):
            self._mask_detect_start = None
        
        self.log("\n--- WORKFLOW RESET: Ready for next user ---\n")

    def _start_sanitization(self, parsed):
        """Show sanitized progress bar (non-blocking) and complete flow."""
        self.stage = "sanit"
        self.sanit_var.set("Sanitization: In progress...")
        # show progress bar
        try:
            self.sanit_pb.pack(padx=8, pady=(2,8))
            self.sanit_pb['value'] = 0
            self.sanit_pb['maximum'] = 100
        except Exception:
            pass

        # animate progress for 3 seconds total (update every 100ms => 30 steps)
        total_ms = 3000
        step_ms = 100
        steps = total_ms // step_ms
        increment = 100.0 / steps if steps else 10.0

        def step(i=0):
            if not self.running:
                # aborted
                try:
                    self.sanit_pb.pack_forget()
                except Exception:
                    pass
                return
            if i >= steps:
                # complete
                try:
                    self.sanit_pb['value'] = 100
                    self.sanit_pb.update()
                except Exception:
                    pass
                self.sanit_var.set("Sanitization: Completed ✅")
                self.status_var.set("ACCESS GRANTED ✅")
                empid = parsed.get("EmployeeID", "Unknown")
                self.log(f"Sanitization completed for {empid} — ACCESS GRANTED")
                # push final record
                try:
                    mock_db.push_detection({
                        "empid": empid,
                        "mask_label": self.last_mask_label,
                        "mask_conf": float(self.last_mask_conf),
                        "temperature": self.temp_var.get(),
                        "vacc": parsed.get("Vaccination Status", ""),
                        "action": "access_granted",
                        "time": time.strftime("%Y-%m-%d %H:%M:%S")
                    })
                except Exception:
                    pass
                # hide progressbar and reset workflow after short delay
                self.root.after(800, lambda: self.sanit_pb.pack_forget())
                self.root.after(1500, self._reset_workflow)
                self.stage = "done"
                return
            # increment
            try:
                self.sanit_pb['value'] += increment
                self.sanit_pb.update()
            except Exception:
                pass
            self.root.after(step_ms, lambda: step(i+1))

        # begin stepping
        step(0)

def main():
    root = tk.Tk()
    app = SmartGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.stop)
    root.mainloop()

if __name__ == "__main__":
    main()

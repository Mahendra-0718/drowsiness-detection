import base64
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import urllib.request
from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image, ImageTk
except ImportError:  # pragma: no cover - optional dependency
    Image = None
    ImageTk = None


class DrowsinessDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Drowsiness Detection")
        self.root.geometry("1100x700")
        self.root.configure(bg="#0f172a")

        self.face_cascades = [
            cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml"),
            cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"),
            cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml"),
        ]
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )
        
        # Age and gender model setup
        self.age_net = None
        self.gender_net = None
        self.age_list = ["(0-2)", "(4-6)", "(8-12)", "(15-20)", "(25-32)", "(38-43)", "(48-53)", "(60-100)"]
        self.gender_list = ["Male", "Female"]

        self.video_capture = None
        # DNN model placeholders
        self.dnn_net = None
        self.model_dir = Path(os.path.join(os.path.dirname(__file__), "models"))
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_dnn_model()
        self.is_running = False
        self.current_path = None
        self.last_summary = "No analysis yet"

        self._build_ui()

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main)
        left.pack(side="left", fill="both", expand=True)

        self.preview_label = ttk.Label(
            left,
            text="Preview will appear here",
            anchor="center",
            relief="sunken",
            padding=10,
        )
        self.preview_label.pack(fill="both", expand=True)

        right = ttk.Frame(main, width=320)
        right.pack(side="right", fill="y")

        title = ttk.Label(
            right,
            text="Drowsiness Detection",
            font=("Segoe UI", 18, "bold"),
        )
        title.pack(anchor="w", pady=(0, 12))

        info = ttk.Label(
            right,
            text=(
                "Upload an image or video to detect multiple people. "
                "Sleeping people are highlighted in red and their estimated ages are shown."
            ),
            wraplength=280,
            justify="left",
        )
        info.pack(anchor="w", pady=(0, 16))

        buttons = ttk.Frame(right)
        buttons.pack(fill="x")

        ttk.Button(buttons, text="Open Image", command=self.open_image).pack(fill="x", pady=4)
        ttk.Button(buttons, text="Open Video", command=self.open_video).pack(fill="x", pady=4)
        ttk.Button(buttons, text="Use Webcam", command=self.use_webcam).pack(fill="x", pady=4)
        ttk.Button(buttons, text="Stop", command=self.stop_process).pack(fill="x", pady=4)
        ttk.Button(buttons, text="Exit", command=self.root.destroy).pack(fill="x", pady=4)

        summary_title = ttk.Label(right, text="Results", font=("Segoe UI", 13, "bold"))
        summary_title.pack(anchor="w", pady=(18, 6))

        self.summary_var = tk.StringVar(value=self.last_summary)
        ttk.Label(right, textvariable=self.summary_var, wraplength=280, justify="left").pack(anchor="w")

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(right, textvariable=self.status_var, foreground="#0f766e").pack(anchor="w", pady=(8, 0))

    def open_image(self):
        path = filedialog.askopenfilename(
            title="Select image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if not path:
            return
        self.current_path = path
        self.stop_process()
        self.process_image(path)

    def open_video(self):
        path = filedialog.askopenfilename(
            title="Select video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv")],
        )
        if not path:
            return
        self.current_path = path
        self.stop_process()
        self.process_video(path)

    def use_webcam(self):
        self.stop_process()
        self.video_capture = cv2.VideoCapture(0)
        if not self.video_capture.isOpened():
            messagebox.showerror("Camera error", "Could not access the webcam.")
            return
        self.is_running = True
        self.status_var.set("Webcam live")
        self._update_video_loop()

    def stop_process(self):
        self.is_running = False
        if self.video_capture is not None:
            self.video_capture.release()
            self.video_capture = None
        self.status_var.set("Stopped")

    def process_image(self, path):
        frame = cv2.imread(path)
        if frame is None:
            messagebox.showerror("Input error", "Unable to read the selected image.")
            return
        annotated = self._analyze_frame(frame)
        self._show_frame(annotated)
        self._show_popup(annotated)

    def process_video(self, path):
        self.video_capture = cv2.VideoCapture(path)
        if not self.video_capture.isOpened():
            messagebox.showerror("Video error", "Unable to read the selected video.")
            return

        self.is_running = True
        self.status_var.set("Processing video")
        self._update_video_loop()

    def _update_video_loop(self):
        if not self.is_running:
            return
        ret, frame = self.video_capture.read()
        if not ret:
            self.stop_process()
            messagebox.showinfo("Processing complete", self.last_summary)
            return

        annotated = self._analyze_frame(frame)
        self._show_frame(annotated)
        self.root.after(10, self._update_video_loop)

    def _analyze_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._detect_faces(frame)

        sleeping_people = []
        sleeping_count = 0
        ages = []

        for (x, y, w, h) in faces:
            roi_gray = gray[y : y + h, x : x + w]
            roi_bgr = frame[y : y + h, x : x + w]
            eyes = self.eye_cascade.detectMultiScale(roi_gray, 1.1, 5, minSize=(20, 20))

            eye_areas = [ew * eh for _, _, ew, eh in eyes]
            avg_eye_area = sum(eye_areas) / max(1, len(eye_areas)) if eye_areas else 0
            face_area = w * h
            eye_ratio = avg_eye_area / max(1, face_area)

            sleeping = len(eyes) < 2 or eye_ratio < 0.02

            color = (0, 0, 255) if sleeping else (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            label = "Sleeping" if sleeping else "Awake"
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

            age_estimate = self._estimate_age(roi_bgr)
            ages.append(age_estimate)
            if sleeping:
                sleeping_count += 1
                sleeping_people.append(age_estimate)

            cv2.putText(
                frame,
                f"Age: {age_estimate}",
                (x, y + h + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

        total_people = len(faces)
        age_summary = ", ".join(sleeping_people) if sleeping_people else "None"
        self.last_summary = (
            f"People detected: {total_people}\n"
            f"Sleeping people: {sleeping_count}\n"
            f"Sleeping ages: {age_summary}"
        )
        self.summary_var.set(self.last_summary)
        self.status_var.set(f"Detected {total_people} people")
        return frame

    def _detect_faces(self, gray_frame):
        # If DNN is available prefer it (more robust), else use rotated Haar probes
        try:
            # if caller passed BGR frame, detect with DNN
            if self.dnn_net is not None and gray_frame.ndim == 3 and gray_frame.shape[2] == 3:
                faces, scores = self._detect_faces_dnn(gray_frame)
                if len(faces) == 0:
                    return []
                faces = self._nms_boxes(faces, scores, iou_thresh=0.3)
                return faces
        except Exception:
            pass

        # Try detection on multiple rotations and flips to handle profiles/tilts
        faces = []
        h, w = gray_frame.shape[:2]
        center = (w // 2, h // 2)
        angles = [0, -30, -15, 15, 30]

        for angle in angles:
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(gray_frame, M, (w, h))

            for do_flip in (False, True):
                probe = rotated.copy()
                if do_flip:
                    probe = cv2.flip(probe, 1)

                for cascade in self.face_cascades:
                    if cascade.empty():
                        continue
                    detected = cascade.detectMultiScale(
                        probe, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
                    )
                    for (x, y, fw, fh) in detected:
                        # If flipped, mirror x back
                        if do_flip:
                            x = w - x - fw

                        # Map detected box back to original image coordinates
                        pts = np.array([[x, y], [x + fw, y], [x + fw, y + fh], [x, y + fh]], dtype=np.float32)
                        ones = np.ones((pts.shape[0], 1), dtype=np.float32)
                        pts_h = np.hstack([pts, ones])
                        # inverse rotation matrix
                        Minv = cv2.getRotationMatrix2D(center, -angle, 1.0)
                        mapped = Minv.dot(pts_h.T).T
                        mx = int(np.min(mapped[:, 0]))
                        my = int(np.min(mapped[:, 1]))
                        mw = int(np.max(mapped[:, 0]) - mx)
                        mh = int(np.max(mapped[:, 1]) - my)

                        # Clip to image bounds
                        mx = max(0, mx)
                        my = max(0, my)
                        mw = min(w - mx, mw)
                        mh = min(h - my, mh)

                        candidate = np.array([mx, my, mw, mh])
                        faces.append(candidate)

        # apply small-box filter and NMS
        if not faces:
            return []
        faces = np.array(faces)
        # score Haar detections by area
        areas = faces[:, 2] * faces[:, 3]
        frame_area = max(1, w * h)
        min_area = frame_area * 0.002  # discard very small faces (~0.2% of frame area)
        keep_idx = areas >= min_area
        if not np.any(keep_idx):
            return []
        faces = faces[keep_idx]
        scores = areas[keep_idx]
        # Use lower NMS threshold (0.5) to merge nearby detections more aggressively
        faces = self._nms_boxes(faces, scores, iou_thresh=0.5)
        return faces

    def _nms_boxes(self, boxes, scores, iou_thresh=0.3):
        # boxes: array of [x,y,w,h], scores: array
        if len(boxes) == 0:
            return []
        x1 = boxes[:, 0].astype(float)
        y1 = boxes[:, 1].astype(float)
        x2 = (boxes[:, 0] + boxes[:, 2]).astype(float)
        y2 = (boxes[:, 1] + boxes[:, 3]).astype(float)
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = np.argsort(scores)[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(ovr <= iou_thresh)[0]
            order = order[inds + 1]

        kept = boxes[keep]
        return kept

    def _ensure_dnn_model(self):
        proto = self.model_dir / "deploy.prototxt"
        model = self.model_dir / "res10_300x300_ssd_iter_140000.caffemodel"

        proto_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
        model_url = "https://github.com/opencv/opencv_3rdparty/raw/master/res10_300x300_ssd_iter_140000.caffemodel"

        try:
            if not proto.exists():
                urllib.request.urlretrieve(proto_url, proto)
            if not model.exists():
                urllib.request.urlretrieve(model_url, model)

            # load network
            self.dnn_net = cv2.dnn.readNetFromCaffe(str(proto), str(model))
        except Exception:
            # network or file issues — keep dnn_net as None and fallback to Haar
            self.dnn_net = None
        
        # Load age and gender estimation models
        self._load_age_gender_models()
    
    def _load_age_gender_models(self):
        """Load pre-trained age and gender estimation models."""
        try:
            age_proto = self.model_dir / "age_deploy.prototxt"
            age_model = self.model_dir / "age_net.caffemodel"
            gender_proto = self.model_dir / "gender_deploy.prototxt"
            gender_model = self.model_dir / "gender_net.caffemodel"
            
            # URLs for age and gender models
            age_proto_url = "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/gender_and_age_estimation/age_deploy.prototxt"
            age_model_url = "https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/gender_and_age_estimation/age_net.caffemodel"
            gender_proto_url = "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/gender_and_age_estimation/gender_deploy.prototxt"
            gender_model_url = "https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/gender_and_age_estimation/gender_net.caffemodel"
            
            # Download age model
            if not age_proto.exists():
                urllib.request.urlretrieve(age_proto_url, age_proto)
            if not age_model.exists():
                urllib.request.urlretrieve(age_model_url, age_model)
            
            # Download gender model
            if not gender_proto.exists():
                urllib.request.urlretrieve(gender_proto_url, gender_proto)
            if not gender_model.exists():
                urllib.request.urlretrieve(gender_model_url, gender_model)
            
            # Load models
            self.age_net = cv2.dnn.readNetFromCaffe(str(age_proto), str(age_model))
            self.gender_net = cv2.dnn.readNetFromCaffe(str(gender_proto), str(gender_model))
        except Exception as e:
            # Models not available, will use fallback
            self.age_net = None
            self.gender_net = None

    def _detect_faces_dnn(self, bgr_frame, conf_thresh=0.5):
        h, w = bgr_frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(bgr_frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        self.dnn_net.setInput(blob)
        detections = self.dnn_net.forward()
        faces = []
        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence > conf_thresh:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w - 1, x2)
                y2 = min(h - 1, y2)
                faces.append(np.array([x1, y1, x2 - x1, y2 - y1]))
        if not faces:
            return []
        return np.array(faces)

    def _estimate_age(self, face_roi):
        """
        Estimate age using pre-trained CNN model.
        
        Args:
            face_roi: BGR face region of interest (numpy array)
        
        Returns:
            age_group: Age group string
        """
        if face_roi is None or face_roi.size == 0:
            return "Unknown"
        
        try:
            # If CNN models are loaded, use them for better accuracy
            if self.age_net is not None:
                # Prepare blob for age estimation (typical input size: 227x227)
                blob = cv2.dnn.blobFromImage(
                    cv2.resize(face_roi, (227, 227)),
                    1.0,
                    (227, 227),
                    [78.4263377603, 87.7689143744, 114.895847746],
                    swapRB=False,
                    crop=False
                )
                
                self.age_net.setInput(blob)
                age_pred = self.age_net.forward()
                age_idx = age_pred[0].argmax()
                return self.age_list[age_idx]
            else:
                # Fallback: Use improved heuristic based on face histogram
                return self._estimate_age_heuristic(face_roi)
        except Exception as e:
            # If model fails, use heuristic
            return self._estimate_age_heuristic(face_roi)
    
    def _estimate_age_heuristic(self, face_roi):
        """
        Fallback heuristic for age estimation when CNN model unavailable.
        Uses basic facial characteristics.
        """
        if face_roi is None or face_roi.size == 0:
            return "Unknown"
        
        h, w = face_roi.shape[:2]
        
        # Analyze skin texture using Laplacian variance (rough estimate of skin roughness)
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Analyze brightness distribution
        avg_brightness = np.mean(gray)
        
        # Heuristic based on texture and brightness
        # (Higher variance = more textured/older, lower = smoother/younger)
        if laplacian_var < 50:
            if avg_brightness > 100:
                return "(0-2)"
            else:
                return "(4-6)"
        elif laplacian_var < 150:
            if avg_brightness > 120:
                return "(8-12)"
            else:
                return "(15-20)"
        elif laplacian_var < 400:
            if avg_brightness > 100:
                return "(25-32)"
            else:
                return "(38-43)"
        else:
            if laplacian_var > 600:
                return "(60-100)"
            else:
                return "(48-53)"

    def _show_frame(self, frame):
        resized = self._resize_frame(frame)
        photo = self._frame_to_photo(resized)
        if photo is None:
            return
        self.preview_label.configure(image=photo)
        self.preview_label.image = photo

    def _resize_frame(self, frame):
        h, w = frame.shape[:2]
        target_w = 760
        if w > target_w:
            scale = target_w / w
            new_w = int(w * scale)
            new_h = int(h * scale)
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return frame

    def _frame_to_photo(self, frame):
        if ImageTk is not None and Image is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            image = image.resize((frame.shape[1], frame.shape[0]))
            return ImageTk.PhotoImage(image=image)

        success, buffer = cv2.imencode(".png", frame)
        if not success:
            return None
        encoded = base64.b64encode(buffer).decode("ascii")
        return tk.PhotoImage(data=encoded)

    def _show_popup(self, frame):
        messagebox.showinfo("Detection complete", self.last_summary)


if __name__ == "__main__":
    root = tk.Tk()
    app = DrowsinessDetectionApp(root)
    root.mainloop()

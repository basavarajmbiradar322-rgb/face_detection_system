import argparse
import json
import os
import time

import cv2

from config import get_google_ai_studio_api_key


def load_recognizer(model_path, labels_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(model_path)

    with open(labels_path, "r", encoding="utf-8") as f:
        label_map = json.load(f)

    inverse_labels = {int(v): k for k, v in label_map.items()}
    return recognizer, inverse_labels


def detect_faces(frame, face_cascade):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(80, 80),
    )
    return gray, faces


def draw_prediction(frame, rect, label_text, confidence, verify_text=None):
    x, y, w, h = rect
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
    cv2.putText(
        frame,
        f"{label_text} ({confidence:.1f})",
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    if verify_text:
        cv2.putText(
            frame,
            verify_text,
            (x, y + h + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )


def capture_probe_image(camera_id, face_cascade, width=200, height=200):
    capture = cv2.VideoCapture(camera_id)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open camera {camera_id}")

    print("Press SPACE to capture the probe image, or ESC to cancel.")
    while True:
        ret, frame = capture.read()
        if not ret:
            break

        cv2.imshow("Capture Probe", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == 32:
            capture.release()
            cv2.destroyAllWindows()
            return frame

    capture.release()
    cv2.destroyAllWindows()
    raise RuntimeError("Probe image capture cancelled or failed.")


def save_probe_image(camera_id, save_path, face_cascade, width=200, height=200):
    frame = capture_probe_image(camera_id, face_cascade, width, height)
    gray, faces = detect_faces(frame, face_cascade)
    if len(faces) == 0:
        raise RuntimeError("No face detected in probe capture.")

    x, y, w, h = faces[0]
    probe_face = frame[y : y + h, x : x + w]
    cv2.imwrite(save_path, probe_face)
    print(f"Probe image saved to {save_path}")
    return save_path


def extract_face_from_frame(frame, face_cascade, width=200, height=200):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(80, 80),
    )
    if len(faces) == 0:
        raise RuntimeError("No face detected in frame.")

    x, y, w, h = faces[0]
    face = gray[y : y + h, x : x + w]
    return cv2.resize(face, (width, height))


def compare_faces_direct(face1, face2):
    if face1.shape != face2.shape:
        face2 = cv2.resize(face2, (face1.shape[1], face1.shape[0]))

    face1 = cv2.equalizeHist(face1)
    face2 = cv2.equalizeHist(face2)

    diff = cv2.absdiff(face1, face2)
    diff_score = max(0.0, 100.0 - float(diff.mean()) / 255.0 * 100.0)

    hist1 = cv2.calcHist([face1], [0], None, [256], [0, 256])
    hist2 = cv2.calcHist([face2], [0], None, [256], [0, 256])
    cv2.normalize(hist1, hist1)
    cv2.normalize(hist2, hist2)
    hist_corr = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    hist_score = max(0.0, min(100.0, (hist_corr + 1.0) * 50.0))

    orb = cv2.ORB_create(800)
    kp1, des1 = orb.detectAndCompute(face1, None)
    kp2, des2 = orb.detectAndCompute(face2, None)
    orb_score = 0.0
    if des1 is not None and des2 is not None and len(des1) > 0 and len(des2) > 0:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        matches = matcher.knnMatch(des1, des2, k=2)
        good_matches = [m for m, n in matches if m.distance < 0.75 * n.distance]
        orb_score = min(100.0, 100.0 * len(good_matches) / max(1, len(matches)))

    return (diff_score * 0.3) + (hist_score * 0.4) + (orb_score * 0.3)


def run_direct_compare(camera_id, face_cascade, threshold):
    print("Capture the first face. Press SPACE when ready.")
    first_frame = capture_probe_image(camera_id, face_cascade)
    first_face = extract_face_from_frame(first_frame, face_cascade)
    cv2.imwrite("direct_face_1.jpg", first_frame)
    print("First face captured and saved to direct_face_1.jpg")

    print("Capture the second face. Press SPACE when ready.")
    second_frame = capture_probe_image(camera_id, face_cascade)
    second_face = extract_face_from_frame(second_frame, face_cascade)
    cv2.imwrite("direct_face_2.jpg", second_frame)
    print("Second face captured and saved to direct_face_2.jpg")

    score = compare_faces_direct(first_face, second_face)
    result = "MATCH" if score >= threshold else "NO MATCH"
    print(f"Direct face similarity: {score:.1f}%")
    print(f"Result: {result} (threshold {threshold:.1f}%)")


def verify_capture(camera_id, recognizer, labels, face_cascade, threshold, save_path=None):
    print("Capture the verification face. Press SPACE when ready.")
    frame = capture_probe_image(camera_id, face_cascade)
    face = extract_face_from_frame(frame, face_cascade)
    if save_path:
        cv2.imwrite(save_path, frame)
        print(f"Verification capture saved to {save_path}")

    label, confidence, percent = recognize_probe_face(recognizer, labels, face, threshold)
    if label == "Unknown":
        print("Verification face is not recognized in the database.")
    else:
        print(
            f"Verification face recognized as {label} "
            f"(confidence {confidence:.1f}, match {percent:.0f}%)."
        )


def load_probe_image(image_path, face_cascade, width=200, height=200):
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Unable to open probe image {image_path}")

    gray, faces = detect_faces(frame, face_cascade)
    if len(faces) == 0:
        raise RuntimeError("No face detected in probe image.")

    x, y, w, h = faces[0]
    probe_face = gray[y : y + h, x : x + w]
    probe_face = cv2.resize(probe_face, (width, height))
    return probe_face


def confidence_to_percentage(confidence, threshold):
    if confidence >= threshold:
        return 0.0
    return max(0.0, min(100.0, 100.0 * (threshold - confidence) / threshold))


def recognize_probe_face(recognizer, labels, probe_face, threshold):
    label_id, confidence = recognizer.predict(probe_face)
    if confidence <= threshold:
        label_text = labels.get(label_id, "Unknown")
    else:
        label_text = "Unknown"
    percentage = confidence_to_percentage(confidence, threshold)
    return label_text, confidence, percentage


def parse_args():
    parser = argparse.ArgumentParser(description="Run face recognition on images or camera.")
    parser.add_argument("--model-path", default="models/face_recognizer.yml")
    parser.add_argument("--labels-path", default="models/labels.json")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--image", help="Single image file to recognize")
    parser.add_argument("--threshold", type=float, default=90.0, help="Confidence threshold for recognition")
    parser.add_argument("--probe-image", help="Path to a saved probe image for comparison")
    parser.add_argument("--capture-probe", action="store_true", help="Capture a probe image from the camera and save it")
    parser.add_argument("--save-path", default="probe.jpg", help="File path to save the captured probe image")
    parser.add_argument("--compare-probe", action="store_true", help="Compare the saved probe image against live camera faces")
    parser.add_argument("--wait-seconds", type=int, default=0, help="Wait seconds before starting live comparison")
    parser.add_argument("--direct-compare", action="store_true", help="Capture two faces directly and compare them without using the recognition model")
    parser.add_argument("--direct-threshold", type=float, default=40.0, help="Similarity threshold percentage for direct face comparison")
    parser.add_argument("--verify-capture", action="store_true", help="Capture a new face and verify it against the trained database")
    parser.add_argument("--probe-threshold", type=float, default=90.0, help="Confidence threshold for probe image recognition")
    parser.add_argument("--verify-name", help="Name to verify against identified face")
    return parser.parse_args()


def recognize_frame(frame, recognizer, labels, face_cascade, threshold, verify_name=None, probe_label=None):
    gray, faces = detect_faces(frame, face_cascade)
    margin = 40
    for (x, y, w, h) in faces:
        face = gray[y : y + h, x : x + w]
        face = cv2.resize(face, (200, 200))
        label_id, confidence = recognizer.predict(face)

        if confidence <= threshold:
            label_text = labels.get(label_id, "Unknown")
        else:
            label_text = "Unknown"

        verify_texts = []
        if verify_name:
            if label_text == verify_name and label_text != "Unknown":
                verify_texts.append("Verified")
            else:
                verify_texts.append("Not verified")

        if probe_label is not None:
            if label_text == probe_label and label_text != "Unknown":
                percentage = confidence_to_percentage(confidence, threshold)
                verify_texts.append(f"Probe match {percentage:.0f}%")
            else:
                verify_texts.append("Probe match 0%")

        verify_text = " | ".join(verify_texts) if verify_texts else None
        draw_prediction(frame, (x, y, w, h), label_text, confidence, verify_text)

    return frame


def run_camera(recognizer, labels, threshold, verify_name, camera_id, probe_label=None):
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    capture = cv2.VideoCapture(camera_id)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open camera {camera_id}")

    while True:
        ret, frame = capture.read()
        if not ret:
            break

        frame = recognize_frame(frame, recognizer, labels, face_cascade, threshold, verify_name, probe_label)
        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) == 27:
            break

    capture.release()
    cv2.destroyAllWindows()


def run_image(image_path, recognizer, labels, threshold, verify_name):
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Unable to open image {image_path}")

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    frame = recognize_frame(frame, recognizer, labels, face_cascade, threshold, verify_name)
    cv2.imshow("Face Recognition", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    args = parse_args()
    recognizer, labels = load_recognizer(args.model_path, args.labels_path)

    try:
        api_key = get_google_ai_studio_api_key()
        print("Google AI Studio API key loaded from environment.")
    except EnvironmentError:
        api_key = None

    if api_key:
        print("AI bot support is enabled and ready to use with your environment key.")
    else:
        print("No Google AI Studio API key found. Local face recognition will still work.")

    if args.probe_image and args.capture_probe:
        raise ValueError("Use either --probe-image or --capture-probe, not both.")
    if args.verify_capture and args.direct_compare:
        raise ValueError("Use either --verify-capture or --direct-compare, not both.")
    if args.compare_probe and not (args.probe_image or args.save_path):
        raise ValueError("Provide --probe-image or use default --save-path when comparing probe image.")

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    if args.direct_compare:
        run_direct_compare(args.camera, face_cascade, args.direct_threshold)
        exit(0)

    if args.verify_capture:
        verify_capture(args.camera, recognizer, labels, face_cascade, args.probe_threshold, save_path=args.save_path)
        exit(0)

    probe_label = None
    if args.capture_probe:
        save_probe_image(args.camera, args.save_path, face_cascade)
        exit(0)

    if args.compare_probe:
        probe_path = args.probe_image if args.probe_image else args.save_path
        probe_face = load_probe_image(probe_path, face_cascade)
        probe_label, probe_confidence, probe_percent = recognize_probe_face(
            recognizer, labels, probe_face, args.probe_threshold
        )
        if probe_label == "Unknown":
            print("Probe face is not recognized in the database.")
        else:
            print(
                f"Probe face recognized in database as {probe_label} "
                f"(confidence {probe_confidence:.1f}, match {probe_percent:.0f}%)."
            )
        if args.wait_seconds > 0:
            print(f"Waiting {args.wait_seconds} seconds before live comparison...")
            time.sleep(args.wait_seconds)

    if args.image:
        run_image(args.image, recognizer, labels, args.threshold, args.verify_name)
    else:
        run_camera(recognizer, labels, args.threshold, args.verify_name, args.camera, probe_label)

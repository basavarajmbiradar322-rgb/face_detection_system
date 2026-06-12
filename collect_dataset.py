import argparse
import os
import cv2


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def capture_face_samples(name, output_dir, camera_id, count, width, height):
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    ensure_dir(output_dir)

    capture = cv2.VideoCapture(camera_id)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open camera {camera_id}")

    saved = 0
    print(f"Collecting dataset for '{name}'. Press ESC to stop early.")

    while saved < count:
        ret, frame = capture.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(80, 80),
        )

        for (x, y, w, h) in faces:
            face = gray[y : y + h, x : x + w]
            face = cv2.resize(face, (width, height))
            filename = os.path.join(output_dir, f"{name}_{saved + 1:03d}.png")
            cv2.imwrite(filename, face)
            saved += 1

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Saved {saved}/{count}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            if saved >= count:
                break

        cv2.imshow("Collecting Faces", frame)
        if cv2.waitKey(1) == 27:
            break

    capture.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} face images to {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Collect face images for a subject."
    )
    parser.add_argument("--name", required=True, help="Person name or label")
    parser.add_argument(
        "--output-dir",
        default="dataset",
        help="Root folder for dataset output",
    )
    parser.add_argument("--count", type=int, default=50, help="Number of face samples")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--width", type=int, default=200, help="Saved face width")
    parser.add_argument("--height", type=int, default=200, help="Saved face height")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    subject_dir = os.path.join(args.output_dir, args.name)
    capture_face_samples(
        args.name,
        subject_dir,
        args.camera,
        args.count,
        args.width,
        args.height,
    )

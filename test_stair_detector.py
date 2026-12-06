
import cv2

from perception.stair_detector import StairDetector


def main():

    print("\nStarting PathSense stair detection test...")

    detector = StairDetector(
        confidence_threshold=0.40,
        device="cpu"
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not open webcam.")
        return

    print("\nWebcam started.")
    print("Press Q to quit.")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Could not read camera frame.")
                break

            detections = detector.detect(frame)

            output = detector.draw_detections(
                frame,
                detections
            )

            for detection in detections:

                print(
                    detection["label"],
                    detection["confidence"]
                )

            cv2.imshow(
                "PathSense - Stair Detection",
                output
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("\nStair detection test stopped.")


if __name__ == "__main__":
    main()

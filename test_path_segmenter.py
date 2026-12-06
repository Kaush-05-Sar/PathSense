
import cv2
import time

from perception.path_segmenter import PathSegmenter


def display_class_information(segmenter):

    print("\n========================================")
    print(" PATHSENSE - WALKABLE CLASS VERIFICATION")
    print("========================================")

    if not segmenter.walkable_class_ids:

        print("WARNING: No walkable classes were found.")

    else:

        for class_id in sorted(segmenter.walkable_class_ids):

            label = segmenter.id2label[class_id]

            print(
                f"Class ID: {class_id} | Label: {label}"
            )

    print("========================================\n")


def main():

    # -----------------------------------------
    # INITIALIZE PATHSEGMENTER
    # -----------------------------------------

    print("Initializing PathSense PathSegmenter...")

    segmenter = PathSegmenter(device="cpu")

    # Display the selected semantic classes.
    display_class_information(segmenter)

    # -----------------------------------------
    # INITIALIZE WEBCAM
    # -----------------------------------------

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        print("ERROR: Could not open webcam.")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Webcam initialized.")
    print("Press Q to exit.")

    frame_count = 0
    start_time = time.perf_counter()

    try:

        while True:

            # -----------------------------------------
            # CAPTURE FRAME
            # -----------------------------------------

            success, frame = camera.read()

            if not success:

                print("ERROR: Could not read webcam frame.")
                break

            frame_rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # -----------------------------------------
            # RUN SEGMENTATION
            # -----------------------------------------

            result = segmenter.segment(frame_rgb)

            walkable_mask = result["walkable_mask"]

            # -----------------------------------------
            # CREATE GREEN WALKABLE OVERLAY
            # -----------------------------------------

            overlay = frame.copy()

            overlay[walkable_mask == 1] = (
                0, 200, 0
            )

            output = cv2.addWeighted(
                frame,
                0.65,
                overlay,
                0.35,
                0
            )

            # -----------------------------------------
            # DRAW CORRIDOR BOUNDARIES
            # -----------------------------------------

            corridor = result["corridor"]

            if corridor is not None:

                left = corridor["left"]
                right = corridor["right"]
                center = corridor["center"]

                corridor_top = int(
                    frame.shape[0] * 0.65
                )

                # Left boundary.
                cv2.line(
                    output,
                    (left, frame.shape[0] - 1),
                    (left, corridor_top),
                    (255, 0, 0),
                    2
                )

                # Right boundary.
                cv2.line(
                    output,
                    (right, frame.shape[0] - 1),
                    (right, corridor_top),
                    (255, 0, 0),
                    2
                )

                # Estimated corridor centre.
                cv2.line(
                    output,
                    (center, frame.shape[0] - 1),
                    (center, corridor_top),
                    (0, 0, 255),
                    2
                )

            # -----------------------------------------
            # CALCULATE FPS
            # -----------------------------------------

            frame_count += 1

            elapsed = time.perf_counter() - start_time

            fps = frame_count / max(elapsed, 1e-6)

            # -----------------------------------------
            # DISPLAY INFORMATION
            # -----------------------------------------

            walkable_ratio = result["walkable_area_ratio"]

            direction = result["path_direction"]

            cv2.putText(
                output,
                f"Walkable area: {walkable_ratio:.2f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                output,
                f"Path direction: {direction}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                output,
                f"FPS: {fps:.2f}",
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            # -----------------------------------------
            # DISPLAY WINDOWS
            # -----------------------------------------

            cv2.imshow(
                "PathSense - Walkable Area and Corridor",
                output
            )

            cv2.imshow(
                "PathSense - Binary Segmentation Mask",
                walkable_mask * 255
            )

            # -----------------------------------------
            # KEYBOARD INPUT
            # -----------------------------------------

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:

        print("\nWebcam test interrupted.")

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("Webcam released.")
        print("PathSegmenter test completed.")


if __name__ == "__main__":
    main()



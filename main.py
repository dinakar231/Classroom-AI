import cv2
from ultralytics import YOLO
import math


# ============================================
# 1. LOAD AI MODELS
# ============================================

print("Loading AI models...")

# Normal YOLO model
# Used for detecting people and phones
object_model = YOLO("yolo11n.pt")

# Pose YOLO model
# Used for detecting body keypoints
pose_model = YOLO("yolo11n-pose.pt")

print("Models loaded!")


# ============================================
# 2. OPEN CLASSROOM VIDEO
# ============================================

video_path = "videos/classroom.mp4"

video = cv2.VideoCapture(video_path)

if not video.isOpened():
    print("ERROR: Could not open the video.")
    print("Check that your video is inside:")
    print("videos/classroom.mp4")
    exit()


# ============================================
# 3. GET VIDEO INFORMATION
# ============================================

fps = video.get(cv2.CAP_PROP_FPS)

width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Video FPS:", fps)
print("Video width:", width)
print("Video height:", height)


# ============================================
# 4. STATISTICS
# ============================================

total_people_detected = set()

phone_count = 0
head_down_count = 0

frame_number = 0


# ============================================
# 5. PROCESS VIDEO
# ============================================

while True:

    success, frame = video.read()

    if not success:
        break

    frame_number += 1

    # ----------------------------------------
    # OBJECT DETECTION + TRACKING
    # ----------------------------------------

    results = object_model.track(
        frame,
        persist=True,
        classes=[0, 67],   # 0 = person, 67 = cell phone
        verbose=False
    )

    # ----------------------------------------
    # POSE DETECTION
    # ----------------------------------------

    pose_results = pose_model(
        frame,
        classes=[0],
        verbose=False
    )


    # ========================================
    # PROCESS OBJECT DETECTION
    # ========================================

    current_phone_count = 0

    if results[0].boxes is not None:

        boxes = results[0].boxes

        for i, box in enumerate(boxes):

            # Get object class
            class_id = int(box.cls[0])

            # Get confidence
            confidence = float(box.conf[0])

            if confidence < 0.4:
                continue

            # Get coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # --------------------------------
            # PERSON
            # --------------------------------

            if class_id == 0:

                # Get tracking ID
                if box.id is not None:
                    person_id = int(box.id[0])
                else:
                    person_id = -1

                if person_id != -1:
                    total_people_detected.add(person_id)

                label = f"Student {person_id}"

                # Draw box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            # --------------------------------
            # CELL PHONE
            # --------------------------------

            elif class_id == 67:

                current_phone_count += 1

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "PHONE",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )


    phone_count += current_phone_count


    # ========================================
    # PROCESS POSE
    # ========================================

    current_head_down = 0

    if pose_results[0].keypoints is not None:

        keypoints = pose_results[0].keypoints.xy

        for person_points in keypoints:

            # We need enough body points
            if len(person_points) < 11:
                continue

            # COCO keypoints:
            # 0 = nose
            # 5 = left shoulder
            # 6 = right shoulder

            nose_x = float(person_points[0][0])
            nose_y = float(person_points[0][1])

            left_shoulder_y = float(person_points[5][1])
            right_shoulder_y = float(person_points[6][1])

            shoulder_y = (
                left_shoulder_y + right_shoulder_y
            ) / 2


            # --------------------------------
            # ROUGH HEAD-DOWN DETECTION
            # --------------------------------

            if nose_y > shoulder_y + 35:

                current_head_down += 1

                cv2.putText(
                    frame,
                    "HEAD DOWN",
                    (
                        int(nose_x),
                        int(nose_y)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    2
                )


    head_down_count += current_head_down


    # ========================================
    # DISPLAY STATISTICS
    # ========================================

    cv2.rectangle(
        frame,
        (10, 10),
        (350, 125),
        (30, 30, 30),
        -1
    )

    cv2.putText(
        frame,
        f"Students: {len(total_people_detected)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Phones: {current_phone_count}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Head Down: {current_head_down}",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    # ========================================
    # SHOW VIDEO
    # ========================================

    cv2.imshow(
        "Classroom AI",
        frame
    )


    # ========================================
    # PRESS Q TO STOP
    # ========================================

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================
# 6. CLEAN UP
# ============================================

video.release()

cv2.destroyAllWindows()

print()
print("================================")
print("CLASSROOM AI FINISHED")
print("================================")
print(
    "Students detected:",
    len(total_people_detected)
)
print(
    "Total phone detections:",
    phone_count
)
print(
    "Total head-down detections:",
    head_down_count
)
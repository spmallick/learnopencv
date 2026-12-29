import cv2
import mediapipe as mp

from mp_models import detect_faces

mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles
connections = mp.tasks.vision.FaceLandmarksConnections

keypnt_68 = [127, 93, 58, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 288, 323, 356, 70, 63, 105, 66, 55,
             285, 296, 334, 293, 300, 168, 6, 195, 4, 64, 60, 94, 290, 439, 33, 160, 158, 173, 153, 144, 398, 385, 387,
             466, 373, 380, 61, 40, 39, 0, 269, 270, 291, 321, 405, 17, 181, 91, 78, 81, 13, 311, 306, 402, 14, 178,
             162, 54, 67, 10, 297, 284, 389]

# For static images:
IMAGE_FILES = []
for idx, file in enumerate(IMAGE_FILES):
    image = cv2.imread(file)
    if image is None:
        raise OSError(f"Cannot read {file}")
    faces = detect_faces(image)
    if not faces:
        continue
    annotated_image = image.copy()
    for face_landmarks in faces:
        for edges, style in (
            (connections.FACE_LANDMARKS_TESSELATION, mp_drawing_styles.get_default_face_mesh_tesselation_style()),
            (connections.FACE_LANDMARKS_CONTOURS, mp_drawing_styles.get_default_face_mesh_contours_style()),
            (connections.FACE_LANDMARKS_LEFT_IRIS + connections.FACE_LANDMARKS_RIGHT_IRIS,
             mp_drawing_styles.get_default_face_mesh_iris_connections_style()),
        ):
            mp_drawing.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks,
                connections=edges,
                landmark_drawing_spec=None,
                connection_drawing_spec=style,
            )
    cv2.imwrite('/tmp/annotated_image' + str(idx) + '.png', annotated_image)

# For webcam input:
cap = cv2.VideoCapture(0)
while cap.isOpened():
    success, image = cap.read()
    if not success:
        break
    height, width = image.shape[:2]
    for face_landmarks in detect_faces(image):
        for idx in keypnt_68:
            landmark = face_landmarks[idx]
            point = (int(landmark.x * width), int(landmark.y * height))
            cv2.circle(image, point, 1, (255, 0, 0), -1)
            cv2.putText(image, str(idx), point, cv2.FONT_HERSHEY_SIMPLEX, .3, (255, 255, 255), 1)
    cv2.imshow('MediaPipe Face Mesh', image)
    if cv2.waitKey(5) & 0xFF == 27:
        break
cap.release()
cv2.destroyAllWindows()

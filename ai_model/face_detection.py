import cv2
import os

INPUT_FOLDER = "ai_model/extracted_frames"
OUTPUT_FOLDER = "dataset/cropped_faces"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def extract_faces():

    for filename in os.listdir(INPUT_FOLDER):

        image_path = os.path.join(INPUT_FOLDER, filename)
        image = cv2.imread(image_path)

        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        for index, (x, y, w, h) in enumerate(faces):

            face = image[y:y+h, x:x+w]

            face_path = os.path.join(
                OUTPUT_FOLDER,
                f"{os.path.splitext(filename)[0]}_face_{index}.jpg"
            )

            cv2.imwrite(face_path, face)

    print("Face extraction completed!")


if __name__ == "__main__":
    extract_faces()
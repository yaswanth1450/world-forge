
import cv2
import os

# Input video path
video_path = "input_videos/sample.mp4"

# Output folder
output_folder = "extracted_frames"

# Create output folder if it does not exist
os.makedirs(output_folder, exist_ok=True)

# Open the video
video = cv2.VideoCapture(video_path)

# Check whether the video opened successfully
if not video.isOpened():
    print("Error: Could not open video.")
    exit()

frame_count = 0

# Extract frames
while True:
    success, frame = video.read()

    if not success:
        break

    filename = os.path.join(
        output_folder,
        f"frame_{frame_count:04d}.jpg"
    )

    cv2.imwrite(filename, frame)
    frame_count += 1

# Release video
video.release()

print("Frame extraction completed!")
print("Total frames extracted:", frame_count)

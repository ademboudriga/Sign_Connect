import cv2
import os

dataset_path = r'C:\Users\boudr\OneDrive\Desktop\deaf\dataset'
for video in os.listdir(dataset_path):
    if video.endswith('.mp4'):
        cap = cv2.VideoCapture(os.path.join(dataset_path, video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        print(f"Video: {video}, Frames: {frame_count}, FPS: {fps:.2f}, Duration: {duration:.2f}s")
        cap.release()

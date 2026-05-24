import mediapipe as mp
print(f"MediaPipe Version: {mp.__version__}")
print(f"MediaPipe path: {mp.__file__}")

try:
    import mediapipe.solutions.holistic as holistic
    print("Direct import 'mediapipe.solutions.holistic' SUCCESS")
except Exception as e:
    print(f"Direct import 'mediapipe.solutions.holistic' FAILED: {e}")

try:
    from mediapipe.python.solutions import holistic
    print("Import 'mediapipe.python.solutions.holistic' SUCCESS")
except Exception as e:
    print(f"Import 'mediapipe.python.solutions.holistic' FAILED: {e}")

try:
    from mediapipe import solutions
    print("Import 'solutions' from 'mediapipe' SUCCESS")
    print(dir(solutions))
except Exception as e:
    print(f"Import 'solutions' from 'mediapipe' FAILED: {e}")

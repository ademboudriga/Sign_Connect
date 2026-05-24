try:
    import mediapipe.solutions.holistic as mp_holistic
    import mediapipe.solutions.drawing_utils as mp_drawing
    print(f"Imported holistic: {mp_holistic}")
    print(f"Imported drawing_utils: {mp_drawing}")
except Exception as e:
    print(f"Error: {e}")

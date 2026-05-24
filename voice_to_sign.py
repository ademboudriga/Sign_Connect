import speech_recognition as sr
import cv2
import os
import traceback
import difflib

# Configuration
dataset_path = r'C:\Users\boudr\OneDrive\Desktop\deaf\dataset'

# Broadened mapping to handle phonetic variations and synonyms
sign_map = {
    # Hello / Hi
    "hello": "hello.mp4", "hallo": "hello.mp4", "helo": "hello.mp4", "ellow": "hello.mp4", "hi": "hello.mp4", "hey": "hello.mp4", "hi there": "hello.mp4",
    # Good Morning
    "good morning": "good morning.mp4", "morning": "good morning.mp4", "gmorning": "good morning.mp4", "goodmorning": "good morning.mp4", 
    "morning ": "good morning.mp4", "morning ": "good morning.mp4",
    # I am Adem (High variation)
    "i am adem": "I m adem.mp4", "im adem": "I m adem.mp4", "i'm adem": "I m adem.mp4", "adem": "I m adem.mp4",
    "i am adam": "I m adem.mp4", "im adam": "I m adem.mp4", "i'm adam": "I m adem.mp4", "adam": "I m adem.mp4",
    "i am eden": "I m adem.mp4", "im eden": "I m adem.mp4", "i'm eden": "I m adem.mp4", "eden": "I m adem.mp4",
    "i am aiden": "I m adem.mp4", "im aiden": "I m adem.mp4", "i'm aiden": "I m adem.mp4", "aiden": "I m adem.mp4",
    "i am aidan": "I m adem.mp4", "im aidan": "I m adem.mp4", "i'm aidan": "I m adem.mp4", "aidan": "I m adem.mp4",
    "i am item": "I m adem.mp4", "item": "I m adem.mp4", "idm": "I m adem.mp4", "i am idm": "I m adem.mp4",
    "i am": "I m adem.mp4", "i m": "I m adem.mp4", # Added partials for "I am"
    "adem": "I m adem.mp4", "adem": "I m adem.mp4", # Added partials for "I am"
    # I will present
    "i will": "i will present.mp4", "i'll": "i will present.mp4", "i will present": "i will present.mp4", 
    "i'll present": "i will present.mp4", "will present": "i will present.mp4", "will": "i will present.mp4", 
    "i well": "i will present.mp4", "i well present": "i will present.mp4", "wheel present": "i will present.mp4",
    # Our
    "our": "our.mp4", "hour": "our.mp4", "are": "our.mp4", "ower": "our.mp4", "or": "our.mp4",
    # Project
    "project": "project.mp4", "proyect": "project.mp4", "projek": "project.mp4", "projets": "project.mp4", "broject": "project.mp4",
    # Today
    "today": "today.mp4", "todey": "today.mp4", "toda": "today.mp4", "to day": "today.mp4", "two day": "today.mp4"
}

def play_video_sequence(video_names):
    if not video_names:
        return

    cv2.namedWindow('Voice Translation - Sign Language', cv2.WINDOW_NORMAL)

    for video_name in video_names:
        video_file = os.path.join(dataset_path, video_name)
        if not os.path.exists(video_file):
            continue

        cap = cv2.VideoCapture(video_file)
        if not cap.isOpened():
            continue

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # UI Overlay
            cv2.rectangle(frame, (0, 0), (640, 60), (255, 80, 0), -1)
            cv2.putText(frame, f"Sign: {video_name.replace('.mp4', '').upper()}", (15, 40), 
                       cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 255), 2)
            cv2.imshow('Voice Translation - Sign Language', frame)
            
            if cv2.waitKey(20) & 0xFF == ord('q'):
                cap.release()
                return

        cap.release()
    
    cv2.waitKey(600)

def find_best_matches(transcript):
    words = transcript.lower().split()
    found_signs = []
    
    # 1. Try exact phrase matching (longest first)
    sorted_keys = sorted(sign_map.keys(), key=len, reverse=True)
    temp_transcript = transcript.lower()
    
    while True:
        best_match = None
        earliest_pos = 9999
        
        for key in sorted_keys:
            pos = temp_transcript.find(key)
            if pos != -1 and pos < earliest_pos:
                earliest_pos = pos
                best_match = key
        
        if best_match:
            found_signs.append(sign_map[best_match])
            temp_transcript = temp_transcript[:earliest_pos] + " " * len(best_match) + temp_transcript[earliest_pos + len(best_match):]
        else:
            break
            
    # 2. If no exact match, try fuzzy matching for EACH word
    if not found_signs:
        for word in words:
            matches = difflib.get_close_matches(word, sign_map.keys(), n=1, cutoff=0.8)
            if matches:
                found_signs.append(sign_map[matches[0]])
                
    return found_signs

def listen_and_translate():
    print("\n--- ROBUST Voice to Sign Language Translator ---")
    
    try:
        recognizer = sr.Recognizer()
        recognizer.energy_threshold = 250 # More sensitive
        recognizer.dynamic_energy_threshold = True
        recognizer.pause_threshold = 1.0 # Allow for longer pauses in speech
        recognizer.non_speaking_duration = 0.5
        
        mic = sr.Microphone()
        
        with mic as source:
            print("[*] Adjusting for background noise... Please stay quiet.")
            recognizer.adjust_for_ambient_noise(source, duration=1.5) # Longer calibration
            print("[*] Calibration complete. Energy Threshold: ", recognizer.energy_threshold)

        print("\n[*] Listening... Speak clearly.")
        print("[*] Support: Hello, Good Morning, Adem, I will, Our, Project, Today.")
        print("[*] Press Ctrl+C to stop.")

        cv2.namedWindow('Voice Translation - Sign Language')

        while True:
            try:
                with mic as source:
                    audio = recognizer.listen(source, timeout=None, phrase_time_limit=5)
                
                print("... processing ...", end="\r")
                transcript = recognizer.recognize_google(audio).lower()
                print(f"Heard: '{transcript}'")
                
                found_signs = find_best_matches(transcript)
                
                if found_signs:
                    unique_signs = []
                    for s in found_signs:
                        if not unique_signs or s != unique_signs[-1]:
                            unique_signs.append(s)
                            
                    print(f"MATCH: {unique_signs}")
                    play_video_sequence(unique_signs)
                else:
                    print("DEBUG: No sign match found.")
                    
            except sr.WaitTimeoutError:
                continue
            except sr.UnknownValueError:
                continue
            except sr.RequestError as e:
                print(f"CRITICAL: API error: {e}")
                break
            except Exception as e:
                print(f"Error in loop: {e}")
                continue

    except KeyboardInterrupt:
        print("\n[*] Exiting...")
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        traceback.print_exc()
    finally:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    listen_and_translate()

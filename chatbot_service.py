import ollama
import re
from db_manager import DatabaseManager

class ChatbotService:
    def __init__(self, model="phi"):
        self.model = model
        self.db = DatabaseManager()
        self.system_prompt = (
            "You are an expert Sign Language Tutor. Your goal is to help deaf and hearing people learn "
            "sign languages like ASL (American Sign Language) and ARSL (Arabic Sign Language). "
            "Be patient, encouraging, and clear. If a user asks for a specific sign or word, "
            "provide a brief explanation and mention the word clearly so the system can fetch the media."
        )

    def get_response(self, user_input, language="ASL"):
        """Gets a response from Ollama and attaches sign language media if found."""
        try:
            # Call Ollama
            response = ollama.chat(model=self.model, messages=[
                {'role': 'system', 'content': self.system_prompt},
                {'role': 'user', 'content': user_input},
            ])
            text_content = response['message']['content']
            
            # Simple heuristic: Look for words in the response that might have signs in our DB
            # For a more robust version, we could explicitly ask the LLM to tag words.
            signs_found = []
            
            # Extract common words from the user input or response to check DB
            words_to_check = re.findall(r'\b\w+\b', user_input.lower() + " " + text_content.lower())
            seen_words = set()
            
            for word in words_to_check:
                if word in seen_words or len(word) < 3:
                    continue
                seen_words.add(word)
                
                sign_data = self.db.get_sign_by_word(word, language)
                if sign_data:
                    signs_found.append({
                        "word": word,
                        "type": sign_data['type'],
                        "url": f"/dataset/{sign_data['url']}"
                    })

            return {
                "text": text_content,
                "signs": signs_found
            }
        except Exception as e:
            print(f"Ollama Error: {e}")
            return {"text": "I'm sorry, I'm having trouble connecting to my brain right now.", "signs": []}

chatbot_service = ChatbotService()

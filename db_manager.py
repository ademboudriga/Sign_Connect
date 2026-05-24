import mysql.connector
from mysql.connector import Error

class DatabaseManager:
    def __init__(self, host="localhost", user="root", password="", database="sign_language_db"):
        self.config = {
            'host': host,
            'user': user,
            'password': password,
            'database': database
        }

    def get_connection(self):
        try:
            connection = mysql.connector.connect(**self.config)
            return connection
        except Error as e:
            print(f"Error connecting to MySQL: {e}")
            return None

    def get_sign_by_word(self, word, language_name="ASL"):
        """Fetches sign media for a specific word and language."""
        query = """
            SELECT e.word, m.url, m.type, sl.name as language
            FROM dictionary_entries e
            JOIN sign_languages sl ON e.language_id = sl.id
            JOIN media m ON e.id = m.entry_id
            WHERE LOWER(e.word) = %s AND LOWER(sl.name) = %s
        """
        conn = self.get_connection()
        if not conn: return None
        
        try:
            cursor = conn.cursor(dictionary=True)
            cursor.execute(query, (word.lower(), language_name.lower()))
            result = cursor.fetchone()
            return result
        except Error as e:
            print(f"Query error: {e}")
            return None
        finally:
            conn.close()

    def get_all_languages(self):
        query = "SELECT * FROM sign_languages"
        conn = self.get_connection()
        if not conn: return []
        
        try:
            cursor = conn.cursor(dictionary=True)
            cursor.execute(query)
            return cursor.fetchall()
        except Error as e:
            print(f"Query error: {e}")
            return []
        finally:
            conn.close()

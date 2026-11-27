"""
High-Precision Roman Urdu to Perso-Arabic Urdu Transliterator
Combines a 20,000+ curated dictionary lookup with phonetic rule-based grapheme conversion.
Designed for mental-health social media text processing.
"""

import os
import re
import pandas as pd

class RomanToUrduTransliterator:
    def __init__(self, dict_paths=None):
        self.word_map = {}
        self._load_dictionaries(dict_paths)
        self._init_phonetic_rules()

    def _load_dictionaries(self, dict_paths):
        # Default paths inside project
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        if dict_paths is None:
            dict_paths = [
                os.path.join(base_dir, "src", "utils", "urduify", "application", "dataset_1.txt"),
                os.path.join(base_dir, "src", "utils", "urduify", "preprocessing", "data", "urdu roman.tsv")
            ]
        
        # Priority manual mappings for high-frequency mental health and social terms
        core_overrides = {
            "bohat": "بہت", "bht": "بہت", "boht": "بہت",
            "mein": "میں", "main": "میں", "mahinn": "میں", "me": "میں",
            "nahi": "نہیں", "nahin": "نہیں", "nhn": "نہیں", "nahy": "نہیں", "ni": "نہیں",
            "hai": "ہے", "hahy": "ہے", "he": "ہے", "hain": "ہیں", "hn": "ہیں",
            "hun": "ہوں", "hon": "ہوں", "ho": "ہو", "hote": "ہوتے", "hoti": "ہوتی", "hoty": "ہوتی",
            "kuch": "کچھ", "kch": "کچھ",
            "zindagi": "زندگی", "zindgi": "زندگی",
            "pareshan": "پریشان", "pareshaan": "پریشان", "preshan": "پریشان", "parishan": "پریشان",
            "akela": "اکیلا", "akele": "اکیلے", "akeli": "اکیلی",
            "dil": "دل", "dilchaspi": "دلچسپی",
            "udas": "اداس", "udaas": "اداس",
            "dard": "درد", "drd": "درد",
            "khushi": "خوشی", "khush": "خوش",
            "khudkushi": "خودکشی", "khud": "خود", "khatam": "ختم", "khtm": "ختم",
            "rona": "رونا", "roya": "رویا", "ansu": "آنسو", "aansu": "آنسو",
            "neend": "نیند", "nend": "نیند",
            "thakawat": "تھکاوٹ", "thak": "تھک", "thaka": "تھکا",
            "umeed": "امید", "ummid": "امید", "naumidi": "ناامیدی",
            "muskurahat": "مسکراہٹ", "muskurana": "مسکرانا",
            "tanha": "تنہا", "tanhai": "تنہائی", "tanhahi": "تنہائی",
            "bebas": "بےبس", "bechaeni": "بےچینی", "bechahi": "بےچینی",
            "mushkil": "مشکل", "mushkilein": "مشکلیں",
            "toota": "ٹوٹا", "toot": "ٹوٹ", "tot": "ٹوٹ",
            "himmat": "ہمت", "har": "ہر", "hr": "ہر",
            "subah": "صبح", "raat": "رات", "raatein": "راتیں", "din": "دن",
            "ghar": "گھر", "kamra": "کمرہ", "kamre": "کمرے",
            "dost": "دوست", "doston": "دوستوں",
            "insan": "انسان", "duniya": "دنیا",
            "kaash": "کاش", "kash": "کاش",
            "waqt": "وقت", "saal": "سال", "aaj": "آج", "aj": "آج",
            "koi": "کوئی", "koyi": "کوئی", "kisi": "کسی", "kise": "کسے",
            "apne": "اپنے", "apna": "اپنا", "apni": "اپنی",
            "meri": "میری", "mera": "میرا", "mere": "میرے",
            "teri": "تیری", "tera": "تیرا", "tere": "تیرے",
            "hamari": "ہماری", "hamara": "ہمارا", "hum": "ہم",
            "yeh": "یہ", "ye": "یہ", "woh": "وہ", "wo": "وہ",
            "kyun": "کیوں", "kyu": "کیوں", "kese": "کیسے", "kaise": "کیسے",
            "shuru": "شروع", "khatam": "ختم",
            "gaya": "گیا", "gayi": "گئی", "gayy": "گئی", "gaye": "گئے"
        }
        self.word_map.update(core_overrides)

        for p in dict_paths:
            if not os.path.exists(p):
                continue
            try:
                if p.endswith('.tsv'):
                    tdf = pd.read_csv(p, sep='\t', encoding='utf-8')
                    if 'Roman-Urdu' in tdf.columns and 'Urdu' in tdf.columns:
                        for _, row in tdf.dropna(subset=['Roman-Urdu', 'Urdu']).iterrows():
                            r_w = str(row['Roman-Urdu']).strip().lower()
                            u_w = str(row['Urdu']).strip()
                            if r_w and u_w and r_w not in self.word_map:
                                self.word_map[r_w] = u_w
                elif p.endswith('.txt') or p.endswith('.csv'):
                    tdf = pd.read_csv(p, encoding='utf-8')
                    if 'Roman-Urdu' in tdf.columns and 'Urdu' in tdf.columns:
                        for _, row in tdf.dropna(subset=['Roman-Urdu', 'Urdu']).iterrows():
                            r_w = str(row['Roman-Urdu']).strip().lower()
                            u_w = str(row['Urdu']).strip()
                            # Only keep single-word clean mappings
                            if r_w and u_w and len(r_w.split()) == 1 and len(u_w.split()) == 1:
                                if r_w not in self.word_map:
                                    self.word_map[r_w] = u_w
            except Exception as e:
                print(f"Warning loading {p}: {e}")
                
        print(f"Transliterator loaded {len(self.word_map)} dictionary entries.")

    def _init_phonetic_rules(self):
        # Multi-character rules ordered by length (longest match first)
        self.multi_rules = [
            ("kh", "خ"), ("gh", "غ"), ("sh", "ش"), ("ch", "چ"),
            ("zh", "ژ"), ("th", "تھ"), ("ph", "پھ"), ("bh", "بھ"),
            ("dh", "دھ"), ("jh", "جھ"), ("chh", "چھ"),
            ("aa", "آ"), ("ee", "ی"), ("oo", "و"), ("ai", "ے"),
            ("ay", "ے"), ("au", "او"), ("ei", "ی")
        ]
        
        self.char_map = {
            'a': 'ا', 'b': 'ب', 'p': 'پ', 't': 'ت', 'j': 'ج', 'c': 'ک',
            'd': 'د', 'r': 'ر', 'z': 'ز', 's': 'س', 'f': 'ف', 'q': 'ق',
            'k': 'ک', 'g': 'گ', 'l': 'ل', 'm': 'م', 'n': 'ن', 'w': 'و',
            'v': 'و', 'h': 'ہ', 'y': 'ی', 'i': 'ی', 'u': 'و', 'o': 'و',
            'e': 'ے', 'x': 'کس'
        }

    def transliterate_word(self, word):
        word_clean = word.lower().strip()
        if not word_clean:
            return ""
            
        # 1. Exact dictionary match
        if word_clean in self.word_map:
            return self.word_map[word_clean]
            
        # 2. Rule-based phonetic transliteration
        res = ""
        i = 0
        n = len(word_clean)
        
        # Check initial 'aa' or 'a'
        if word_clean.startswith('aa'):
            res += 'آ'
            i = 2
        elif word_clean.startswith('a'):
            res += 'ا'
            i = 1
            
        while i < n:
            matched = False
            # Check 3-char rules
            if i + 3 <= n:
                sub3 = word_clean[i:i+3]
                for pat, rep in self.multi_rules:
                    if sub3 == pat:
                        res += rep
                        i += 3
                        matched = True
                        break
            if matched:
                continue
                
            # Check 2-char rules
            if i + 2 <= n:
                sub2 = word_clean[i:i+2]
                for pat, rep in self.multi_rules:
                    if sub2 == pat:
                        res += rep
                        i += 2
                        matched = True
                        break
            if matched:
                continue
                
            # 1-char rule
            c = word_clean[i]
            res += self.char_map.get(c, c)
            i += 1
            
        return res

    def transliterate_text(self, text):
        if not isinstance(text, str):
            return ""
        tokens = re.findall(r'\w+|[^\w\s]', text, re.UNICODE)
        out_tokens = []
        for t in tokens:
            if re.match(r'^\w+$', t):
                out_tokens.append(self.transliterate_word(t))
            else:
                # Punctuation
                out_tokens.append(t)
        return " ".join(out_tokens)

if __name__ == "__main__":
    t = RomanToUrduTransliterator()
    samples = [
        "majbor wrna kab khudkushi li hoty",
        "dil mahinn drd aur himmat hr gayy",
        "mere muskurahat peche chhupi mahromi prda kholta ja tha",
        "zindagi mein kabhi kabhi akela pan bohat barh jata hai"
    ]
    print("\n--- Testing Transliterator Samples ---")
    for s in samples:
        print(f"Roman: {s}")
        print(f"Urdu:  {t.transliterate_text(s)}\n")


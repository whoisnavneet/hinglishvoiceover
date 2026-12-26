"""Language checks for reels. Free-form Voice Studio input is independent."""
import re
import unicodedata

RULES = """Write entirely in simple, conversational Hindi using only Devanagari for all narration, headings and captions. Speak directly to the viewer as आप. Start with a specific, interesting question or useful fact, then explain what changed and why it matters in short, natural sentences, as if speaking to a friend. Prefer everyday Hindi, not Hinglish, formulaic introductions or stiff literal translations. For style only: “क्या आप भी हर दिन एक ही काम कई बार करते हैं?” Never reuse the example as a news item.
Translate ordinary English terms by meaning, e.g. “नई जानकारी”, “कीमत”, “सुरक्षा”, “कंपनी ने बताया”. When necessary write proper nouns, product names and unavoidable technical terms in their spoken Devanagari form: Google → गूगल, Microsoft → माइक्रोसॉफ्ट, AI → ए आई, 5G → पाँचवीं पीढ़ी का मोबाइल नेटवर्क, TechWestNews → टेकवेस्टन्यूज़. Always keep the brand joined. Avoid unnecessary acronyms.
Spell out all dates, years, times, amounts, units, decimals, model numbers and percentages in Hindi words. For example, 26 December 2026 → छब्बीस दिसंबर दो हज़ार छब्बीस, 8:30 AM → सुबह साढ़े आठ बजे, ₹1,250 → एक हज़ार दो सौ पचास रुपये, 12.5% → बारह दशमलव पाँच प्रतिशत. Don't read out URLs or codes. Check the source values after converting them. Do not guess an ambiguous date or invent a figure. No Latin letters, digits of any script, abbreviations with dots, currency signs, symbols, emojis, markdown or stage directions. Use only Devanagari words, spaces and the punctuation । , ? !  Use the Hindi danda । as the full stop. End with “तकनीक की ऐसी ही खबरों के लिए टेकवेस्टन्यूज़ से जुड़े रहिए। धन्यवाद!”"""

# Accept Hindi letters and combining marks (including nukta), never numerals.
ALLOWED = re.compile(r"[\u0900-\u0964\u0971-\u097f ,?!\n]+")
LETTERS = re.compile(r"[\u0904-\u0939\u0958-\u0961]")


def hindi_text(value, field="narration"):
    value = unicodedata.normalize("NFC", value).strip()
    value = value.replace("\u200d", "").replace("\u200c", "").replace("\u00a0", " ")
    value = value.replace(".", "।").replace("॥", "।")
    if not ALLOWED.fullmatch(value) or not LETTERS.search(value):
        raise ValueError(f"{field}: write only Hindi words in Devanagari, including numbers and dates")
    return value


MONTHS = "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split()
NUMBERS = """शून्य एक दो तीन चार पाँच छह सात आठ नौ
दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस
बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस
तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस
चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास
पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ
साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर
सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी
अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सतासी अट्ठासी नवासी
नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे""".split()


def hindi_date(day):
    thousands, tail = divmod(day.year, 1000)
    hundreds, units = divmod(tail, 100)
    words = [NUMBERS[day.day], MONTHS[day.month - 1]]
    if thousands:
        words.extend([NUMBERS[thousands], "हज़ार"])
    if hundreds:
        words.extend([NUMBERS[hundreds], "सौ"])
    if units:
        words.append(NUMBERS[units])
    return " ".join(words)

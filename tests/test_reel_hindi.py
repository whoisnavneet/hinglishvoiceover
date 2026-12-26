import datetime
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from voice_engine.hindi import hindi_date, hindi_text
from voice_engine.reel import load_edition


class HindiReelTests(unittest.TestCase):
    def test_dates_and_names(self):
        self.assertEqual(hindi_date(datetime.date(2026, 12, 26)),
                         'छब्बीस दिसंबर दो हज़ार छब्बीस')
        hindi_text('गूगल ने बताया कि नई सुविधा सुबह साढ़े आठ बजे से मिलेगी।')
        hindi_text('क्या आप भी हर दिन एक ही काम कई बार करते हैं?')
        for invalid in ('Google', 'एआई 5G', '२६ दिसंबर', '26/12/2026', 'पाँच %', 'कीमत ₹', '।'):
            with self.assertRaises(ValueError):
                hindi_text(invalid)

    def test_segment_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / '2026-12-26'
            folder.mkdir()
            source = 'https://example.org/2026/12/26'
            line = 'क्या आप भी हर दिन एक ही काम कई बार करते हैं?'
            parts = [dict(title='नई सुविधा', text=line, spoken=line, url=source)
                     for i in range(7)]
            def load():
                (folder/'reel.json').write_text(json.dumps({'segments': parts}))
                return load_edition(folder)
            self.assertEqual(load()[1]['url'], source)
            for field, bad in [('title','News'),('spoken','एक अलग वाक्य।'),('text','26 दिसंबर')]:
                original = parts[1][field]
                parts[1][field] = bad
                with self.assertRaises(ValueError):
                    load()
                parts[1][field] = original

    def test_manual_retry(self):
        deps = {name: MagicMock() for name in ('edge_tts','feedparser','google',
                'google.genai','gtts','requests')}
        with patch.dict('sys.modules',deps):
            import daily_news_to_audio as manual
            with patch.object(manual,'create_gemini_client') as client:
                model = client.return_value.models.generate_content
                good = 'छब्बीस दिसंबर को क्या बदला?'
                model.side_effect = [MagicMock(text='26 December'), MagicMock(text=good)]
                self.assertEqual(manual.generate_hinglish_script('headline',''),good)
                self.assertEqual(model.call_count,2)
                model.side_effect = [MagicMock(text='AI') for i in range(3)]
                with self.assertRaises(ValueError):
                    manual.generate_hinglish_script('headline','','topic')

"""Kiểm tra quy tắc ngoài nguồn sản phẩm và phản hồi cục bộ."""
import sys
import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

SRC = Path(__file__).resolve().parents[1]/"src"
sys.path.insert(0, str(SRC))
from inference import clean, promo_signal, evaluate, load_all, predict
from ui_parts import positive_terms


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = load_all()

    def test_signals(self):
        for text in ("MUA NGAY!", "Liên hệ Zalo", "Đang giảm 20%", "giam gia cuoi tuan"):
            self.assertTrue(promo_signal(clean(text)))
        for text in ("tôi đồng ý", "Đây là bài viết", "https://shop.test", "nonsales"):
            self.assertFalse(promo_signal(clean(text)))

    def test_product_unchanged(self):
        texts = ["Cảm ơn bạn", "Tôi đồng ý với ý kiến này", "Bài viết nên ghi rõ nguồn số liệu.",
                 "Mua ngay giảm giá 50% liên hệ zalo để nhận ưu đãi nhé mọi người"]
        ref = predict(self.models["spam"], list(map(clean, texts)), "spam")
        product, _ = evaluate(self.models, texts, ("spam",))
        self.assertEqual([r["spam"] for r in product], ref["verdict"].tolist())
        for source in ("toxic", "toxic_social"):
            combined, d = evaluate(self.models, texts, (source, "spam"))
            self.assertEqual([r["spam"] for r in combined], [0, 0, 0, 1])
            self.assertEqual(d["spam"]["ungated"].tolist(), ref["verdict"].tolist())

    def test_explanation(self):
        vector, model = self.models["toxic"][:2]
        text = "bạn đúng là đồ ngu, chẳng hiểu gì cả"
        terms = positive_terms(vector, model, text)
        self.assertTrue(terms)
        self.assertTrue(set(terms).issubset(vector.build_analyzer()(text)))
        self.assertEqual(positive_terms(vector, model, "!!!"), [])

    def test_feedback(self):
        a = AppTest.from_file(str(SRC/"app.py"), default_timeout=100).run()
        a.button(key="eg1").click().run()
        self.assertTrue(a.button(key="save_review").disabled)
        for label in ["Xúc phạm", "Bình thường"]:
            a.selectbox(key="corrected_label").set_value(label).run()
            a.button(key="save_review").click().run()
            self.assertFalse(a.exception)
            self.assertEqual(len(a.session_state.reviews), 1)
            self.assertEqual(list(a.session_state.reviews.values())[0]["nguoi_duyet"], label)
        a.text_area(key="text").set_value("Ngu").run()
        a.button(key="go").click().run()
        self.assertIsNone(a.selectbox(key="corrected_label").value)
        a.selectbox(key="corrected_label").set_value("Xúc phạm").run()
        a.button(key="save_review").click().run()
        self.assertFalse(a.exception)
        self.assertEqual(len(a.session_state.reviews), 2)
        self.assertTrue(any(b.key == "export_reviews" for b in a.get("download_button")))

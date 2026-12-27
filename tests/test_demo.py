"""Kiểm tra tích hợp. Chạy từ thư mục gốc bằng python -m unittest discover -s tests."""
import os
import sys
import unittest
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"
os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
from streamlit.testing.v1 import AppTest

SRC = Path(__file__).resolve().parents[1]/'src'
sys.path.insert(0, str(SRC))


class Demo(unittest.TestCase):
    def test_examples(self):
        a = AppTest.from_file(str(SRC/'app.py'), default_timeout=100).run()
        a.radio(key='batch_source').set_value('Mạng xã hội').run()
        if not any(r.key == 'batch_extra' for r in a.checkbox):
            self.fail("Thiếu tùy chọn thử bộ lọc spam")
        a.checkbox(key='batch_extra').check().run()
        a.checkbox(key='use_demo').check().run()
        a.button(key='run_batch').click().run()
        self.assertFalse(a.exception)
        df = a.session_state.batch_df
        self.assertEqual(df.doc_hai[:3].tolist(), [0, 0, 0])
        self.assertEqual(df.spam[:5].tolist(), [0, 1, 0, 0, 0])
        self.assertEqual(df.ket_luan.eq("Không đủ dữ liệu").sum(), 2)
        a.radio(key='single_source').set_value('Mạng xã hội').run()
        a.checkbox(key='single_extra').check().run()
        for row in df.iloc[:3].itertuples():
            a.text_area(key='text').set_value(row.comment).run()
            a.button(key='go').click().run()
            self.assertEqual(a.session_state.res[0]['ket_luan'], row.ket_luan)

    def test_clear_and_simple_results(self):
        a = AppTest.from_file(str(SRC/'app.py'), default_timeout=100).run()
        self.assertEqual(a.radio(key="single_source").options,
                         ["Tin tức", "Mạng xã hội", "Đánh giá sản phẩm"])
        a.button(key="eg1").click().run()
        self.assertTrue(a.session_state.text)
        a.button(key="wipe").click().run()
        self.assertFalse(a.exception)
        self.assertEqual(a.session_state.text, "")
        self.assertNotIn("res", a.session_state)
        a.checkbox(key="use_demo").check().run()
        a.button(key="run_batch").click().run()
        self.assertFalse(a.exception)
        shown = a.dataframe[0].value
        self.assertEqual(list(shown.columns), ["Bình luận", "Lời lẽ xúc phạm"])
        self.assertEqual(shown.iloc[-1, 1], "Quá ngắn")
        self.assertIn("Có dấu hiệu", shown.iloc[:, 1].values)
        self.assertEqual([x.label for x in a.get("download_button")][:2],
                         ["Tải bảng kết quả", "Tải dữ liệu đầy đủ"])

    def test_switching(self):
        a = AppTest.from_file(str(SRC/'app.py'), default_timeout=100).run()
        self.assertFalse(a.exception)
        a.button(key="eg0").click().run()
        self.assertIsNone(a.session_state.res[0]["spam"])
        a.radio(key="single_source").set_value("Mạng xã hội").run()
        self.assertNotIn("res",a.session_state)
        a.checkbox(key="single_extra").check().run()
        a.button(key="eg1").click().run()
        self.assertEqual(a.session_state.res[0]['spam'],1)
        a.text_area(key='text').set_value("Chúc bạn ngủ ngon").run()
        self.assertNotIn("res",a.session_state)
        a.text_area(key='text').set_value("...").run()
        a.button(key='go').click().run()
        self.assertEqual(a.session_state.res[0]['ket_luan'],'Không đủ dữ liệu')
        self.assertFalse(any(r.key == "target" for r in a.radio))
        self.assertIn("Thống kê kết quả", a.tabs[2].label)
        self.assertFalse(a.exception)

    def test_research(self):
        a = AppTest.from_file(str(SRC/'app.py'), default_timeout=100)
        a.query_params["view"] = "research"
        a.run()
        self.assertFalse(a.exception)
        self.assertEqual(len(a.tabs), 0)
        self.assertEqual(a.dataframe[0].value["Phát hiện đúng"].tolist(), [141, 744])
        a.radio(key="target").set_value("ViCTSD").run()
        self.assertFalse(a.exception)
        self.assertEqual(a.dataframe[0].value["Phát hiện đúng"].tolist(), [55, 28])

    def test_statistics(self):
        a = AppTest.from_file(str(SRC/'app.py'), default_timeout=100).run()
        a.radio(key='batch_source').set_value("Mạng xã hội").run()
        a.checkbox(key="batch_extra").check().run()
        a.button(key="try_stats").click().run()
        self.assertFalse(a.exception)
        self.assertEqual(len(a.dataframe[-1].value), 7)
        for label, n in [("Cần xem lại", 2), ("Chưa thấy dấu hiệu", 3),
                         ("Quá ngắn", 2), ("Lời lẽ xúc phạm", 1),
                         ("Tin rác", 1), ("Cả hai dấu hiệu", 0)]:
            a.selectbox(key="stats_filter").set_value(label).run()
            self.assertFalse(a.exception)
            if n:
                self.assertEqual(len(a.dataframe[-1].value), n)
            else:
                self.assertFalse(any(b.key == "stats_download" for b in a.get("download_button")))
        a.selectbox(key="stats_filter").set_value("Chưa thấy dấu hiệu").run()
        a.text_input(key="stats_search").set_value("CẢM ƠN").run()
        self.assertEqual(a.dataframe[-1].value["STT"].tolist(), [3])
        a.text_input(key="stats_search").set_value("[.*").run()
        self.assertFalse(a.exception)
        self.assertFalse(any(b.key=="stats_download" for b in a.get("download_button")))
        a.button(key="eg0").click().run()
        self.assertFalse(a.exception)
        self.assertEqual(a.radio(key="stats_view").value,"Một bình luận")
        self.assertEqual(len(a.dataframe[-1].value),1)
        a.radio(key="stats_view").set_value("Nhiều bình luận").run()
        self.assertEqual(len(a.dataframe[-1].value),7)
        a.button(key="wipe").click().run()
        a.checkbox(key="use_demo").uncheck().run()
        self.assertNotIn("batch_info",a.session_state)
        self.assertNotIn("stats_dataset",a.session_state)
        self.assertFalse(a.exception)

    def test_csv(self):
        a = AppTest.from_file(str(SRC/'app.py'), default_timeout=100).run()
        def upload(s):
            a.file_uploader[0].set_value(('file.csv',s.encode('utf-8-sig'),'text/csv')).run()
            self.assertFalse(a.exception)
        a.radio(key='batch_source').set_value("Đánh giá sản phẩm").run()
        upload("comment,spam\nđồ đẹp,3\nhàng hàng hàng hàng hàng hàng hàng hàng hàng hàng,2\n,1\n👍,0\n")
        a.button(key="run_batch").click().run()
        self.assertFalse(a.exception)
        df=a.session_state.batch_df
        self.assertEqual(df.spam.isna().sum(),2)
        self.assertTrue(df.doc_hai.isna().all())
        self.assertEqual(df.spam_goc.tolist(),['3','2','1','0'])
        a.radio(key='single_source').set_value("Đánh giá sản phẩm").run()
        a.text_area(key='text').set_value('đồ đẹp').run()
        a.button(key='go').click().run()
        self.assertEqual(a.session_state.res[0]['spam'],df.spam.iloc[0])
        a.selectbox(key='col').set_value("spam").run()
        self.assertNotIn('batch_df',a.session_state)
        a.button(key='run_batch').click().run()
        upload("comment,spam\nmẫu mới,1\n")
        self.assertNotIn('batch_df',a.session_state)
        a.button(key='run_batch').click().run()
        a.radio(key='batch_source').set_value("Tin tức").run()
        self.assertNotIn('batch_df',a.session_state)
        upload('comment\n"abc\n')
        self.assertTrue(a.error)
        self.assertNotIn('batch_df',a.session_state)


if __name__=="__main__":
    unittest.main()

import unicodedata
import unittest

from features.entities import MARKET, default_linker, name_surfaces


class LinkerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.L = default_linker()

    def t(self, text, **kw):
        return self.L.tickers(text, **kw)

    def test_longest_match_wins(self):
        self.assertEqual(self.t("Chứng khoán BIDV báo lãi, BIDV tăng vốn"), ["BSI", "BID"])
        self.assertEqual(self.t("FPT Retail mở thêm nhà thuốc Long Châu, FPT lãi lớn"), ["FRT", "FPT"])
        self.assertEqual(self.t("Masan Consumer chia cổ tức, Masan tái cấu trúc"), ["MCH", "MSN"])
        self.assertEqual(self.t("Gelex Electric và Gelex"), ["GEE", "GEX"])

    def test_ambiguous_codes_need_context(self):
        self.assertEqual(self.t("TP.HCM mưa lớn, giá 25.000 VND/kg, HCM City"), [])
        self.assertEqual(self.t("Cổ phiếu HCM tăng, mã VND giảm"), ["HCM", "VND"])
        self.assertEqual(self.t("Chứng khoán HSC (HCM) và VNDirect"), ["HCM", "VND"])

    def test_blockers_and_case(self):
        self.assertEqual(self.t("MBS lãi lớn"), [])            # MBS không phải MBB
        self.assertEqual(self.t("Xanh SM mở rộng"), [])        # không phải VIC
        self.assertEqual(self.t("MB tăng vốn"), ["MBB"])
        self.assertEqual(self.t("vic và fpt"), [])             # mã viết thường không nhận
        self.assertEqual(self.t("ngân hàng tmcp á châu"), ["ACB"])  # tên dài: không phân biệt hoa thường

    def test_word_boundaries_unicode(self):
        self.assertEqual(self.t("HPGX và VCBS"), [])
        self.assertEqual(self.t("Hòa Phátđược"), [])
        decomposed = unicodedata.normalize("NFD", "Hòa Phát lãi lớn")  # văn bản dạng tổ hợp vẫn khớp
        self.assertEqual(self.t(decomposed), ["HPG"])

    def test_sources_and_market(self):
        text = "Theo SSI Research, VN-Index có thể lên 1.900 điểm; Vietcap khuyến nghị mua HPG. VietinBank cho biết dư nợ tăng."
        self.assertEqual(self.t(text), ["HPG", "CTG"])
        self.assertEqual(self.t(text, with_sources=True, with_market=True), ["SSI", MARKET, "VCI", "HPG", "CTG"])

    def test_name_surfaces(self):
        s = name_surfaces("Công ty Cổ phần Tập đoàn Hòa Phát")
        self.assertIn("Tập đoàn Hòa Phát", s)
        self.assertIn("CTCP Tập đoàn Hòa Phát", s)
        self.assertNotIn("Hòa Phát", s)  # lõi đứng một mình chỉ dùng khi có trong alias
        self.assertIn("Ngân hàng TMCP Quân đội", name_surfaces("Ngân hàng Thương mại Cổ phần Quân đội"))
        self.assertNotIn("Quân đội", name_surfaces("Ngân hàng Thương mại Cổ phần Quân đội"))


if __name__ == "__main__":
    unittest.main()

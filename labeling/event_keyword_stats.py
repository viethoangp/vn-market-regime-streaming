"""Tần suất từ khóa của các loại sự kiện (v0.1 + ứng viên) trên tiêu đề + sapo: toàn bộ tin, mẫu silver, pool gold.

Cơ sở cho bộ loại của guideline v0.2. Ước lượng thô, chỉ để so độ lớn giữa các loại.
Chạy: python -m labeling.event_keyword_stats [số bài không khớp in ra làm ví dụ]
"""
import csv, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KW = {
    # current guideline v0.1
    "earnings": r"lãi ròng|lợi nhuận|doanh thu|báo lỗ|lỗ ròng|lỗ \w* ?tỷ|kết quả kinh doanh|kqkd|lãi trước thuế|lãi sau thuế|lãi quý|lãi \d|lãi kỷ lục|lãi tăng|lãi giảm",
    "dividend": r"cổ tức|chốt quyền|cổ phiếu thưởng",
    "issuance": r"phát hành (thêm )?\d*.{0,20}cổ phiếu|chào bán|\bipo\b|\besop\b|tăng vốn|cổ phiếu quỹ",
    "mna": r"sáp nhập|thâu tóm|mua lại|thoái vốn|\bm&a\b|chuyển nhượng (dự án|cổ phần|vốn)",
    "leadership": r"bổ nhiệm|từ nhiệm|miễn nhiệm|từ chức|rời ghế|tân (chủ tịch|tổng giám đốc|ceo)|ghế nóng",
    "legal": r"khởi tố|bắt tạm giam|bị bắt|xử phạt|bị phạt|thanh tra|đình chỉ|hạn chế giao dịch|diện cảnh báo|diện kiểm soát|truy tố|xét xử|hủy niêm yết|huỷ niêm yết|lừa đảo|thao túng",
    "interest_rate": r"lãi suất",
    "fx": r"tỷ giá|usd/vnd|giá usd|đô la|đồng usd|ngoại tệ",
    "liquidity": r"thanh khoản|\bmargin\b|khối ngoại|mua ròng|bán ròng|dòng tiền|ký quỹ|cho vay chứng khoán",
    "global": r"\bfed\b|thuế quan|thuế đối ứng|phố wall|dow jones|nasdaq|s&p 500|chiến tranh|\becb\b|chứng khoán (mỹ|châu á|thế giới)|kinh tế (mỹ|thế giới|toàn cầu)|ông trump",
    "bond": r"trái phiếu",
    "insider": r"đăng ký (mua|bán)|muốn (mua|bán)|cổ đông lớn|người nhà|người có liên quan|con (trai|gái) (chủ tịch|ông|bà)|vợ (chủ tịch|ông)|gom (thêm )?cổ phiếu",
    # candidates
    "macro (ứng viên)": r"\bgdp\b|\bcpi\b|lạm phát|tăng trưởng kinh tế|xuất khẩu|nhập khẩu|giải ngân|đầu tư công|\bfdi\b|tăng trưởng tín dụng|\bpmi\b|thu ngân sách|kiều hối|bán lẻ hàng hóa",
    "policy (ứng viên)": r"nghị định|thông tư|\bluật\b(?! sư)|dự thảo|quốc hội|nghị quyết|chính sách|bộ tài chính|ủy ban chứng khoán|ubcknn",
    "commodity (ứng viên)": r"giá vàng|vàng miếng|vàng nhẫn|giá dầu|dầu thô|giá thép|giá xăng|cà phê|giá lúa|giá gạo|cao su|quặng sắt|giá đồng\b|hồ tiêu|giá heo|giá lợn",
    "market_structure (ứng viên)": r"nâng hạng|\bftse\b|\bmsci\b|\bkrx\b|hệ thống giao dịch|chu kỳ thanh toán|\bt\+0\b|giao dịch trong ngày|niêm yết (mới|lần đầu)|lên sàn|chuyển sàn",
    "contract/business (ứng viên)": r"hợp đồng|trúng thầu|gói thầu|khởi công|khánh thành|đơn hàng|ra mắt|mở rộng nhà máy|đi vào hoạt động",
    "bankruptcy/credit (ứng viên)": r"phá sản|vỡ nợ|mất khả năng|nợ xấu|chậm trả|nợ quá hạn",
    "analyst_view (ứng viên)": r"khuyến nghị|giá mục tiêu|định giá|triển vọng|nhận định|dự báo|chiến lược đầu tư",
    "market_update (ứng viên)": r"vn-index|vnindex|vn30|hnx-index|upcom-index|phiên (sáng|chiều|giao dịch)|chốt phiên|tăng trần|giảm sàn|nhịp (hồi|chỉnh)",
    "real_estate (chủ đề ngành)": r"bất động sản|chung cư|căn hộ|giá nhà|nhà ở xã hội|đất nền",
}
CUR = list(KW)[:12]
RX = {k: re.compile(v, re.I) for k, v in KW.items()}

def load():
    docs = {}
    for s in ("cafef", "vnexpress"):
        with open(ROOT / f"data/raw/news/listing/{s}.jsonl", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                docs.setdefault(d["url_hash"], (d["source"], f"{d.get('title') or ''}. {d.get('sapo') or ''}".lower()))
    return docs

def hashes(p):
    with open(p, encoding="utf-8") as f:
        return [r["url_hash"] for r in csv.DictReader(f)]

def stats(docs, keys):
    n = len(keys); c = {k: 0 for k in KW}; none_cur = none_all = 0
    for h in keys:
        t = docs[h][1]
        hit = {k for k, rx in RX.items() if rx.search(t)}
        for k in hit: c[k] += 1
        none_cur += not (hit & set(CUR)); none_all += not hit
    return n, c, none_cur, none_all

docs = load()
sets = {
    "toàn bộ": list(docs),
    "toàn bộ CafeF": [h for h, v in docs.items() if v[0] == "cafef"],
    "toàn bộ VnExpress": [h for h, v in docs.items() if v[0] == "vnexpress"],
    "mẫu silver": hashes(ROOT / "labeling/silver_sample_v1.csv"),
    "pool gold": hashes(ROOT / "labeling/gold_pool_v1.csv"),
}
res = {name: stats(docs, ks) for name, ks in sets.items()}
names = list(sets)
print("| Loại | " + " | ".join(f"{n} (n={res[n][0]:,})" for n in names) + " |")
print("|---|" + "---:|" * len(names))
for k in KW:
    print(f"| {k} | " + " | ".join(f"{100*res[n][1][k]/res[n][0]:.1f}%" for n in names) + " |")
print("| **không khớp loại hiện có nào** | " + " | ".join(f"{100*res[n][2]/res[n][0]:.1f}%" for n in names) + " |")
print("| **không khớp loại nào kể cả ứng viên** | " + " | ".join(f"{100*res[n][3]/res[n][0]:.1f}%" for n in names) + " |")
if len(sys.argv) > 1:  # print random examples of unmatched-all from silver sample
    import random; random.seed(0)
    um = [h for h in sets["mẫu silver"] if not any(rx.search(docs[h][1]) for rx in RX.values())]
    for h in random.sample(um, int(sys.argv[1])):
        print("-", docs[h][1][:110])

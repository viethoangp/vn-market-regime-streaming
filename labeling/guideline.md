# Hướng dẫn gán nhãn sự kiện và sentiment

- **Phiên bản:** v0.1 (nháp, 05/12/2026). Chốt thành v1.0 sau khi gán thử 30 bài. Đổi quy tắc thì tăng phiên bản và ghi ở mục 6.
- **Đầu vào:** chỉ **tiêu đề + sapo**. Không mở bài gốc, không tra giá cổ phiếu sau ngày đăng.
- **Gán độc lập:** không xem nhãn của LLM và không hỏi AI trước khi gán.
- Mỗi nhãn lưu kèm: `url_hash`, phiên bản guideline, người gán, ngày gán.

## 1. Mỗi bài trả lời 2 câu

1. **Sự kiện:** chọn mọi loại đúng (thường 1, tối đa 3). Không có loại nào đúng thì chọn `none`.
2. **Sentiment:** với từng đối tượng được nhắc tới, tin này tốt hay xấu cho đối tượng đó?

Không quyết được trong khoảng 2 phút: chọn phương án hợp lý nhất và đánh dấu **khó**.

Tiêu đề + sapo không đủ thông tin để gán chắc chắn (giấu tên đối tượng, thiếu số liệu để phân biệt ±1 với ±2, bài tổng hợp nhiều tin): vẫn gán theo những gì đọc được và đánh dấu **cần đọc thân bài**. Không mở bài gốc.

## 2. Các loại sự kiện

| Mã | Gồm | Không gồm |
|---|---|---|
| `earnings` | Kết quả kinh doanh, lãi/lỗ, doanh thu, kế hoạch lợi nhuận của doanh nghiệp | Số liệu GDP, xuất khẩu cả nước (`none`) |
| `dividend` | Cổ tức tiền mặt hoặc cổ phiếu, ngày chốt quyền | |
| `issuance` | Phát hành/chào bán cổ phiếu, IPO, ESOP, tăng vốn, mua cổ phiếu quỹ | Cổ phiếu trả cổ tức (`dividend`); trái phiếu (`bond`) |
| `mna` | Mua bán, sáp nhập, thoái vốn khỏi công ty con, chuyển nhượng dự án lớn | Cá nhân mua bán cổ phiếu (`insider`) |
| `leadership` | Bổ nhiệm, từ nhiệm lãnh đạo doanh nghiệp | Nhân sự cơ quan nhà nước (`none`) |
| `legal` | Khởi tố, bắt giữ, xử phạt, thanh tra, cảnh báo/hạn chế/đình chỉ giao dịch | Luật, nghị định mới chưa nhắm vào ai (`none`) |
| `interest_rate` | Lãi suất điều hành, huy động, cho vay **trong nước** | Lãi suất của Fed, ECB (`global`) |
| `fx` | Tỷ giá USD/VND, can thiệp ngoại hối | Giá vàng (`none`) |
| `liquidity` | Margin, dòng tiền, thanh khoản thị trường chứng khoán, khối ngoại mua/bán ròng | Một mã bị cắt margin do vi phạm (`legal`) |
| `global` | Fed, thuế quan, chiến tranh, chứng khoán và kinh tế thế giới | Chuyện nội bộ của công ty nước ngoài (`none`) |
| `bond` | Trái phiếu doanh nghiệp: phát hành, chậm trả, quy định | Trái phiếu chính phủ (`none`) |
| `insider` | Lãnh đạo, người thân, cổ đông lớn mua/bán cổ phiếu | Doanh nghiệp mua cổ phiếu quỹ (`issuance`) |
| `none` | Không thuộc loại nào ở trên | Không chọn cùng loại khác |

**Quy tắc chọn:**
- Chỉ chọn sự kiện là **nội dung chính** của tin. Chi tiết nhắc thêm ở cuối sapo thì bỏ qua.
- Dự định, đề xuất, tin đồn có nguồn vẫn tính. Bài nhận định chung chung của chuyên gia thì không, trừ khi bàn về đúng một loại sự kiện.

## 3. Sentiment

**Đối tượng:**
- **Doanh nghiệp:** chọn mã trong danh sách VN100 nếu bài có mã hoặc bạn biết chắc mã. Doanh nghiệp ngoài VN100 thì gõ mã (nếu biết chắc) hoặc tên.
- **Ngành:** khi tin nói về cả ngành; chọn trong danh sách ngành ICB cấp 2 (`labeling/schema.json`), ví dụ thép thuộc "Tài nguyên cơ bản", chứng khoán thuộc "Dịch vụ tài chính". Không tự đặt tên ngành mới.
- **`MARKET`:** khi tin nói về cả thị trường chứng khoán, hoặc vĩ mô có ảnh hưởng rõ tới thị trường Việt Nam.
- Tối đa 3 đối tượng chính. Không có đối tượng nào thì để trống.

**Thang điểm:**

| Điểm | Nghĩa | Ví dụ |
|---|---|---|
| +2 | Rất tích cực, có thể tác động mạnh tới giá | Lãi gấp nhiều lần, được nâng hạng |
| +1 | Tích cực | Lãi tăng, cổ tức cao hơn thường lệ |
| 0 | Trung lập, hoặc tốt xấu ngang nhau, hoặc không rõ | Bổ nhiệm theo kế hoạch, thông báo thủ tục |
| −1 | Tiêu cực | Lãi giảm, bị phạt hành chính |
| −2 | Rất tiêu cực | Lãnh đạo bị bắt, chậm trả nợ, đình chỉ giao dịch |

**Quy tắc chấm:**
- Đứng ở góc nhìn **cổ đông của đối tượng đó**, theo nội dung tin, không theo giọng giật tít.
- Không dùng điều bạn biết xảy ra sau này (ví dụ công ty về sau phá sản).
- Cùng một tin có thể tốt cho bên này, xấu cho bên kia.

## 4. Ví dụ

Tiêu đề thật, đã rút gọn. Các bài này **không được** nằm trong gold hay silver (mã ở `guideline_examples.txt`).

| Tin | Sự kiện | Sentiment | Vì sao |
|---|---|---|---|
| "Vua tôm" lần đầu báo lỗ sau 8 năm | `earnings` | công ty: −2 | Lỗ lần đầu sau nhiều năm |
| TCBS sẽ phát hành hơn 462 triệu cổ phiếu trả cổ tức | `dividend` | TCX: 0 | Trả bằng cổ phiếu, không phải `issuance`; giá trị cổ đông không đổi |
| SHS dự kiến chào bán 5.000 tỷ đồng trái phiếu | `bond` | SHS: 0 | Là trái phiếu nên không phải `issuance` |
| MWG đăng ký mua 10 triệu cổ phiếu quỹ | `issuance` | MWG: +1 | Doanh nghiệp tự mua, không phải `insider` |
| Vừa rời ghế chủ tịch Novaland, ông Bùi Xuân Huy đăng ký bán gần 15 triệu cổ phiếu | `insider` | NVL: −1 | Việc rời ghế đã xảy ra trước, không phải nội dung chính |
| HoSE xem xét đình chỉ giao dịch cổ phiếu FLC Faros | `legal` | ROS: −2 | |
| 56 mã chứng khoán bị HoSE cắt margin trong tháng 8 | `legal` | để trống | Cắt do vi phạm; quá nhiều mã, không mã nào là chính |
| Một ngân hàng tư nhân lớn tăng lãi suất tiết kiệm | `interest_rate` | MARKET: −1 | Lãi suất huy động tăng kéo tiền khỏi chứng khoán |
| Fed vẫn để ngỏ khả năng giảm lãi suất cuối năm | `global` | MARKET: +1 | Lãi suất nước ngoài là `global` |
| NHNN tăng mạnh tỷ giá USD, đô la tự do cao kỷ lục | `fx` | MARKET: −1 | |
| NHNN bổ nhiệm lãnh đạo Cơ quan thanh tra, giám sát | `none` | để trống | Nhân sự cơ quan nhà nước |
| Thương vụ sáp nhập 7-Eleven và công ty mẹ Circle K đổ bể | `none` | để trống | Công ty nước ngoài, không liên quan thị trường Việt Nam |

## 5. Quy trình

1. Gán thử 30 bài, ghi lại chỗ khó, sửa guideline rồi chốt v1.0. 30 bài này không tính vào gold.
2. Gán gold: ít nhất 300 bài, khoảng 60 bài/ngày.
3. Sau 1 tuần, gán lại 10% số bài mà không xem nhãn cũ, để đo độ nhất quán.
4. Prompt của LLM dùng đúng định nghĩa ở mục 2 và 3.

## 6. Lịch sử thay đổi

- **v0.1 (05/12/2026):** bản nháp đầu.
- **v0.1 (08/12/2026), bổ sung khi làm app:** đối tượng chọn từ danh sách chuẩn (mã VN100, ngành ICB cấp 2, MARKET), ngoài danh sách thì gõ tự do và được ghi loại `other`; thêm ô **cần đọc thân bài**.

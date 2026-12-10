# Hướng dẫn gán nhãn sự kiện và sentiment

- **Phiên bản:** v0.2 (nháp, 10/12/2026). Chốt thành v1.0 sau khi gán thử 30 bài. Đổi quy tắc thì tăng phiên bản và ghi ở mục 6.
- **Đầu vào:** chỉ **tiêu đề + sapo**. Không mở bài gốc, không tra giá cổ phiếu sau ngày đăng.
- **Gán độc lập:** không xem nhãn của LLM và không hỏi AI trước khi gán.
- Mỗi nhãn lưu kèm: `url_hash`, phiên bản guideline, người gán, ngày gán.

## 1. Mỗi bài trả lời 2 câu

1. **Sự kiện:** chọn mọi loại đúng (thường 1, tối đa 3). Không có loại nào đúng thì chọn `none`.
2. **Sentiment:** với từng đối tượng được nhắc tới, tin này tốt hay xấu cho đối tượng đó? Bài `none` vẫn chấm sentiment nếu có đối tượng rõ ràng.

Không quyết được trong khoảng 2 phút: chọn phương án hợp lý nhất và đánh dấu **khó**.

Tiêu đề + sapo không đủ thông tin để gán chắc chắn (giấu tên đối tượng, thiếu số liệu để phân biệt ±1 với ±2, bài tổng hợp nhiều tin): vẫn gán theo những gì đọc được và đánh dấu **cần đọc thân bài**. Không mở bài gốc.

## 2. Các loại sự kiện

14 loại, chia 3 nhóm, cộng thêm `none`.

**Nhóm A: Doanh nghiệp** (một hay vài doanh nghiệp cụ thể)

| Mã | Gồm | Không gồm |
|---|---|---|
| `earnings` | Kết quả kinh doanh, lãi/lỗ, doanh thu, sản lượng bán, kế hoạch lợi nhuận của doanh nghiệp | Số liệu GDP, xuất khẩu cả nước (`macro`) |
| `dividend` | Cổ tức tiền mặt hoặc cổ phiếu, cổ phiếu thưởng, ngày chốt quyền, hoãn/hủy cổ tức | Cổ đông phải bỏ tiền mua cổ phiếu phát hành thêm (`issuance`); bài nhận định chung về "cổ phiếu cổ tức" không nêu doanh nghiệp nào (`none`) |
| `issuance` | Phát hành/chào bán cổ phiếu, IPO, niêm yết lần đầu, chuyển sàn, ESOP, tăng vốn, mua cổ phiếu quỹ | Cổ phiếu trả cổ tức, cổ phiếu thưởng (`dividend`); trái phiếu (`bond`) |
| `mna` | Mua bán, sáp nhập, thoái vốn khỏi công ty con, chuyển nhượng dự án lớn | Cá nhân mua bán cổ phiếu (`insider`); hợp đồng kinh doanh thông thường (`contract`) |
| `contract` | Hợp đồng lớn, trúng thầu, đơn hàng, khởi công/khánh thành dự án hay nhà máy của doanh nghiệp, ra mắt sản phẩm | Chuyển nhượng dự án (`mna`); dự án đầu tư công không gắn với doanh nghiệp cụ thể (`macro`) |
| `leadership` | Bổ nhiệm, từ nhiệm lãnh đạo doanh nghiệp | Nhân sự cơ quan nhà nước (`none`) |
| `insider` | Lãnh đạo, người thân, cổ đông lớn (kể cả quỹ đầu tư) mua/bán cổ phiếu | Doanh nghiệp mua cổ phiếu quỹ (`issuance`) |

**Nhóm B: Thị trường và rủi ro**

| Mã | Gồm | Không gồm |
|---|---|---|
| `legal` | Khởi tố, bắt giữ, xử phạt, thanh tra, phá sản, cảnh báo/hạn chế/đình chỉ giao dịch một mã | Văn bản pháp luật mới áp dụng chung, chưa nhắm vào ai (`policy`) |
| `bond` | Trái phiếu doanh nghiệp: phát hành, chậm trả, vỡ nợ, quy định | Trái phiếu chính phủ (`macro`) |
| `liquidity` | Margin, dòng tiền, thanh khoản thị trường chứng khoán, khối ngoại mua/bán ròng, dòng vốn ETF | Một mã bị cắt margin do vi phạm (`legal`); tin chỉ tả điểm số VN-Index tăng/giảm (`none`) |

**Nhóm C: Vĩ mô và chính sách**

| Mã | Gồm | Không gồm |
|---|---|---|
| `macro` | Số liệu kinh tế trong nước: GDP, CPI, lạm phát, xuất nhập khẩu, FDI, đầu tư công, thu ngân sách, trái phiếu chính phủ, số liệu cả ngành | Tín dụng (`monetary`); số liệu kinh tế nước ngoài (`global`) |
| `monetary` | Điều hành của NHNN và thị trường tiền tệ: lãi suất điều hành/huy động/cho vay, tỷ giá USD/VND, room và tăng trưởng tín dụng, bơm/hút tiền, can thiệp ngoại hối | Lãi suất của Fed, ECB (`global`); giá vàng (`commodity`) |
| `policy` | Luật, nghị định, thông tư, nghị quyết, dự thảo, chính sách thuế/đất đai/bất động sản; quy định và hạ tầng của thị trường chứng khoán (KRX, giao dịch T+0, nâng hạng thị trường) | Quyết định về lãi suất, tỷ giá, tín dụng (`monetary`); xử phạt một doanh nghiệp (`legal`); văn bản không liên quan doanh nghiệp hay thị trường, như phạt giao thông, BHXH (`none`) |
| `global` | Fed, thuế quan, chiến tranh, chứng khoán và kinh tế thế giới | Chuyện nội bộ của công ty nước ngoài (`none`); giá hàng hóa thế giới (`commodity`) |
| `commodity` | Giá vàng, dầu, xăng, thép, quặng, phân bón, nông sản (cà phê, gạo, cao su, heo…), trong nước hoặc thế giới | Tiền số (`none`, trừ khi là chính sách thì `policy`) |

**Không thuộc nhóm nào**

| Mã | Gồm | Không gồm |
|---|---|---|
| `none` | Không thuộc loại nào ở trên. Ví dụ: tin chỉ tả diễn biến điểm số, nhận định chung của chuyên gia, PR, CSR, đời sống, hạ tầng không gắn doanh nghiệp | Không chọn cùng loại khác |

**Quy tắc chọn:**
- Chỉ chọn sự kiện là **nội dung chính** của tin. Chi tiết nhắc thêm ở cuối sapo thì bỏ qua. Nếu tiêu đề nêu ngang nhau hai sự kiện (ví dụ kế hoạch lợi nhuận và cổ tức) thì chọn cả hai.
- Dự định, đề xuất, tin đồn có nguồn vẫn tính. Bài nhận định của chuyên gia chỉ tính khi bàn về đúng một sự kiện cụ thể đã hoặc sắp xảy ra (ví dụ "NHNN sẽ giữ lãi suất" là `monetary`); nhận định chung về thị trường là `none`.
- **Phân biệt nhóm C:** số liệu đã xảy ra là `macro`; quyết định của NHNN hay biến động lãi suất, tỷ giá, tín dụng là `monetary`; văn bản và chính sách của Quốc hội, Chính phủ, bộ ngành, UBCKNN là `policy`.
- Có doanh nghiệp cụ thể là chủ thể chính thì ưu tiên loại của nhóm A hoặc B.

## 3. Sentiment

**Đối tượng:**
- **Doanh nghiệp:** chọn mã trong danh sách VN100 nếu bài có mã hoặc bạn biết chắc mã. Doanh nghiệp ngoài VN100 thì gõ mã (nếu biết chắc) hoặc tên.
- **Ngành:** khi tin nói về cả ngành; chọn trong danh sách ngành ICB cấp 2 (`labeling/schema.json`), ví dụ thép thuộc "Tài nguyên cơ bản", chứng khoán thuộc "Dịch vụ tài chính". Không tự đặt tên ngành mới.
- **`MARKET`:** khi tin nói về cả thị trường chứng khoán, hoặc vĩ mô có ảnh hưởng rõ tới thị trường Việt Nam. Tin nhóm C thường có đối tượng `MARKET` hoặc một ngành.
- Tin chỉ tả diễn biến giá, điểm số đã xảy ra: để trống đối tượng, vì giá đã có sẵn trong dữ liệu thị trường.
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
| FPT đặt mục tiêu tăng trưởng lợi nhuận 20%, cổ tức dự kiến 40% | `earnings`, `dividend` | FPT: +1 | Tiêu đề nêu ngang nhau hai sự kiện |
| TCBS sẽ phát hành hơn 462 triệu cổ phiếu trả cổ tức | `dividend` | TCX: 0 | Trả bằng cổ phiếu, không phải `issuance`; giá trị cổ đông không đổi |
| SHS dự kiến chào bán 5.000 tỷ đồng trái phiếu | `bond` | SHS: 0 | Là trái phiếu nên không phải `issuance` |
| MWG đăng ký mua 10 triệu cổ phiếu quỹ | `issuance` | MWG: +1 | Doanh nghiệp tự mua, không phải `insider` |
| Liên danh Sơn Hải trúng thầu cao tốc hơn 5.000 tỷ đồng | `contract` | Sơn Hải: +1 | Doanh nghiệp được hợp đồng; không phải `macro` vì có chủ thể cụ thể |
| Vừa rời ghế chủ tịch Novaland, ông Bùi Xuân Huy đăng ký bán gần 15 triệu cổ phiếu | `insider` | NVL: −1 | Việc rời ghế đã xảy ra trước, không phải nội dung chính |
| HoSE xem xét đình chỉ giao dịch cổ phiếu FLC Faros | `legal` | ROS: −2 | |
| 56 mã chứng khoán bị HoSE cắt margin trong tháng 8 | `legal` | để trống | Cắt do vi phạm; quá nhiều mã, không mã nào là chính |
| Một ngân hàng tư nhân lớn tăng lãi suất tiết kiệm | `monetary` | MARKET: −1 | Lãi suất huy động tăng kéo tiền khỏi chứng khoán |
| NHNN tăng mạnh tỷ giá USD, đô la tự do cao kỷ lục | `monetary` | MARKET: −1 | |
| NHNN bơm ròng 50.000 tỷ đồng trong tuần này | `monetary` | MARKET: +1 | Bơm tiền là quyết định của NHNN |
| CPI tháng 10 tăng 0,2% | `macro` | MARKET: 0 | Số liệu đã xảy ra, mức tăng bình thường |
| Quốc hội thông qua gói miễn, giảm thuế cho doanh nghiệp 21.000 tỷ đồng | `policy` | MARKET: +1 | Văn bản của Quốc hội |
| UBCKNN nghiên cứu giao dịch chứng khoán xuyên trưa, nới biên độ giá | `policy` | MARKET: +1 | Quy định của thị trường chứng khoán; đề xuất vẫn tính |
| 500 chủ xe bị phạt nguội theo Nghị định 168 | `none` | để trống | Văn bản không liên quan doanh nghiệp hay thị trường |
| Fed vẫn để ngỏ khả năng giảm lãi suất cuối năm | `global` | MARKET: +1 | Lãi suất nước ngoài là `global` |
| Lạm phát ở Mỹ lần đầu không tăng trong hơn nửa năm | `global` | MARKET: +1 | Số liệu nước ngoài là `global`, không phải `macro` |
| Giá vàng nhẫn, vàng SJC tiếp tục giảm | `commodity` | để trống | Không có đối tượng chứng khoán rõ ràng |
| VN-Index giảm gần 60 điểm | `none` | để trống | Chỉ tả diễn biến điểm số |
| NHNN bổ nhiệm lãnh đạo Cơ quan thanh tra, giám sát | `none` | để trống | Nhân sự cơ quan nhà nước |
| Thương vụ sáp nhập 7-Eleven và công ty mẹ Circle K đổ bể | `none` | để trống | Công ty nước ngoài, không liên quan thị trường Việt Nam |

## 5. Quy trình

1. Gán thử 30 bài, ghi lại chỗ khó, sửa guideline rồi chốt v1.0. 30 bài này không tính vào gold.
2. Gán gold: ít nhất 300 bài, khoảng 60 bài/ngày.
3. Sau 1 tuần, gán lại 10% số bài mà không xem nhãn cũ, để đo độ nhất quán.
4. Prompt của LLM dùng đúng định nghĩa ở mục 2 và 3.
5. Đánh giá loại sự kiện theo 2 cấp:
   - **Chính:** F1 theo nhóm (A, B, C, `none`).
   - **Phụ:** macro-F1 trên 14 loại, không tính `none`; ghi kèm số bài gold của từng loại, vì loại nhỏ chỉ có vài bài.
   - Không báo accuracy: `none` chiếm khoảng một nửa số bài nên accuracy không có ý nghĩa.

## 6. Lịch sử thay đổi

- **v0.1 (05/12/2026):** bản nháp đầu.
- **v0.1 (08/12/2026), bổ sung khi làm app:** đối tượng chọn từ danh sách chuẩn (mã VN100, ngành ICB cấp 2, MARKET), ngoài danh sách thì gõ tự do và được ghi loại `other`; thêm ô **cần đọc thân bài**.
- **v0.2 (10/12/2026):** sửa bộ loại sự kiện, dựa trên đếm từ khóa ở tiêu đề + sapo của khoảng 198 nghìn bài (theo v0.1, khoảng 71% số bài không khớp loại nào) và đối chiếu với EDT (Zhou và cộng sự, 2021) và SENTiVENT (Jacobs và Hoste, 2022).
  - Thêm `macro`, `policy`, `contract`, `commodity`. Trước đây các tin này rơi vào `none`.
  - Gộp `interest_rate` và `fx` thành `monetary`, vì riêng `fx` chỉ khoảng 1% số bài.
  - Chia 14 loại thành 3 nhóm; đánh giá theo 2 cấp (mục 5).
  - Làm rõ ranh giới: `dividend` gồm cổ phiếu thưởng; tin chỉ tả điểm số là `none` và để trống đối tượng; phân biệt `macro` / `monetary` / `policy`.
  - Thêm 10 ví dụ.

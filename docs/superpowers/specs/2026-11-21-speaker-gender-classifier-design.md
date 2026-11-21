# Đặc tả Thiết kế Kỹ thuật Giai đoạn 3: Bộ Phân loại Giới tính Người nói Lai Hai Tầng

Tài liệu này quy định kiến trúc, mô hình toán học, giao diện lập trình và tiêu chí nghiệm thu cho Giai đoạn 3: Phân loại giới tính người nói dựa trên sự kết hợp giữa quy tắc âm học vật lý chống nhiễu thanh điệu tiếng Việt và mô hình học máy trên không gian vector đặc trưng người nói CAM++ 192 chiều.

---

## 1. Bối cảnh và Vấn đề Cần Giải quyết

1. **Hạn chế của luật ngưỡng cứng hiện tại:**
   - Trong `src/ai_engines/tts_engine.py`, `AcousticClassifier.classify` đang phân định nam và nữ bằng ngưỡng cứng đơn biến trên tần số cơ bản trung vị (`median_f0 < 165.0` là nam, `median_f0 > 185.0` là nữ).
   - Tiếng Việt là ngôn ngữ có 6 thanh điệu. Khi nhân vật nam nói câu ngắn chứa nhiều thanh sắc, hỏi, ngã hoặc câu cảm thán, tần số cơ bản trung vị thường vọt lên $170\text{--}195\text{ Hz}$, dẫn tới bị phân loại nhầm thành nữ.
   - Ngược lại, nhân vật nữ có chất giọng trầm hoặc nói thanh huyền, nặng có tần số cơ bản trung vị hạ xuống $155\text{--}165\text{ Hz}$, dễ bị gán nhầm thành giọng nam.
   - Mặc dù bước phân đoạn người nói CAM++ (`src/ai_engines/speaker_diarization.py`) đã trích xuất sẵn vector đặc trưng 192 chiều (`prototypes`) phản ánh cấu trúc giải phẫu đường thanh âm bất biến với thanh điệu, nhưng bước phân loại giới tính phía sau hoàn toàn bỏ qua nguồn dữ liệu này.

2. **Mục tiêu của Giai đoạn 3:**
   - Xây dựng mô-đun `SpeakerGenderClassifier` tại `src/ai_engines/speaker_gender_classifier.py` theo kiến trúc lai hai tầng.
   - Tiêu thụ **0 MB bộ nhớ đồ họa bổ sung**, thời gian suy luận dưới `0,1 mili giây` mỗi nhân vật.
   - Giữ nguyên 100% tính tương thích ngược với `AcousticClassifier.classify`, `CharacterVoiceProfile` và `GlobalVoiceAllocator`.

---

## 2. Kiến trúc Giải thuật Lai Hai Tầng

### 2.1. Tầng 1: Sàng lọc Giọng Trẻ em bằng Quy tắc Âm học Vật lý
- Giữ nguyên rào chắn vật lý đối với giọng trẻ em:
  - Khi `allow_child is None`: $F_{0,\text{median}} \ge 250,0\text{ Hz}$ và trọng tâm phổ $\text{centroid} > 2350,0\text{ Hz}$, hoặc $F_{0,\text{median}} \ge 285,0\text{ Hz}$.
  - Khi `allow_child is True`: $F_{0,\text{median}} \ge 240,0\text{ Hz}$ và $\text{centroid} > 2000,0\text{ Hz}$, hoặc $F_{0,\text{median}} \ge 265,0\text{ Hz}$.
  - Khi `allow_child is False`: bỏ qua nhánh trẻ em.
- Khi được xác định là trẻ em:
  - `age_group = "child"`, `style_tag = "hoat_hinh"`, `pitch_level = "very_high"` (nếu $F_{0,\text{median}} > 275,0\text{ Hz}$) hoặc `"high"`.
  - Phân định giới tính trẻ em dựa trên tỷ lệ năng lượng dải trầm/cao (`low_high_ratio < 0.9` hoặc `centroid > 2300.0` là `"female"`, ngược lại là `"male"`), `gender_confidence = 0.70`, `review_needed = True`.

### 2.2. Tầng 2: Phân định Nam và Nữ cho Người lớn bằng Học máy Kết hợp

#### A. Kênh Âm học Đa biến Chống Nhiễu Thanh điệu Tiếng Việt ($P_{\text{ac}}$)
1. **Cao độ nền thanh quản ($F_{0,\text{base}}$):**
   - Với danh sách các mẫu tần số cơ bản $F_0$ của nhân vật, tính phân vị thứ 25 ($P_{25}$) và trung vị ($P_{50}$):
     $$F_{0,\text{base}} = 0,45 \cdot P_{25}(F_0) + 0,55 \cdot P_{50}(F_0)$$
   - Khi một câu thoại tiếng Việt có thanh sắc hoặc câu hỏi đẩy phần đuôi phân phối $F_0$ lên cao, phân vị $P_{25}$ vẫn neo giữ ở tần số nghỉ của dây thanh quản, giúp triệt tiêu hiện tượng nhảy giới tính giả.
2. **Đặc trưng phổ và cộng hưởng lồng ngực:**
   - Tỷ lệ năng lượng dải trầm ($100\text{--}450\text{ Hz}$) trên dải thanh sáng ($1500\text{--}3800\text{ Hz}$):
     $$R_{\text{lh}} = \frac{E_0 + E_1}{E_5 + E_6 + E_7 + 10^{-6}}$$
   - Độ dốc formant trầm - trung ($S_{\text{formant}}$) từ 8 dải năng lượng chuẩn hóa:
     $$S_{\text{formant}} = (E_4 + E_5 + E_6) - (E_0 + E_1 + E_2)$$
3. **Hàm xác suất Logistic Âm học:**
   $$z_{\text{ac}} = w_{f0} \cdot \frac{F_{0,\text{base}} - 172,0}{22,0} + w_{c} \cdot \frac{\text{centroid} - 1620,0}{350,0} - w_{r} \cdot \frac{R_{\text{lh}} - 1,18}{0,45} + w_{s} \cdot S_{\text{formant}}$$
   $$P_{\text{ac}}(\text{female}) = \sigma(z_{\text{ac}}) = \frac{1}{1 + \exp(-z_{\text{ac}})}$$

#### B. Kênh Học máy trên Vector Đặc trưng CAM++ 192 chiều ($P_{\text{emb}}$)
1. **Trích xuất vector đại diện nhân vật ($e \in \mathbb{R}^{192}$):**
   - Ưu tiên lấy vector `prototypes["mean"]` hoặc tổ hợp có trọng số đã chuẩn hóa L2 từ `prototypes["normal"]`, `prototypes["low_energy"]`, `prototypes["high_energy"]` (hoặc tham số `embedding` truyền trực tiếp).
   - Kiểm tra tính hợp lệ: `isinstance(vec, np.ndarray)`, kích thước 1 chiều bằng `192`, không chứa `NaN`/`Inf`, chuẩn L2 $\|vec\|_2 > 10^{-6}$.
2. **Mô hình phân loại tuyến tính hiệu chuẩn trên không gian CAM++ 192 chiều:**
   - Sử dụng siêu phẳng phân lớp $w_{\text{emb}} \in \mathbb{R}^{192}$, độ lệch $b_{\text{emb}} \in \mathbb{R}$ và hai tâm mẫu giới tính chuẩn hóa L2 ($\mu_{\text{male}}, \mu_{\text{female}} \in \mathbb{R}^{192}$) được hiệu chuẩn trực tiếp qua mô hình `campplus.onnx`:
     $$z_{\text{emb}} = w_{\text{emb}}^\top e + b_{\text{emb}} + \gamma \cdot \left(e^\top \mu_{\text{female}} - e^\top \mu_{\text{male}}\right)$$
     $$P_{\text{emb}}(\text{female}) = \sigma(z_{\text{emb}})$$

#### C. Hợp nhất Xác suất Thích ứng và Cơ chế Dự phòng
1. **Trường hợp 1 — Có đủ cả đặc trưng âm học ($F_0$) và vector CAM++ 192 chiều:**
   - Khi $F_{0,\text{base}}$ nằm trong vùng giao thoa nhạy cảm thanh điệu ($155,0\text{ Hz} \le F_{0,\text{base}} \le 195,0\text{ Hz}$), tăng trọng số kênh vector CAM++ lên $w_e = 0,60$; ngoài vùng giao thoa (giọng nam trầm rõ rệt $< 155\text{ Hz}$ hoặc giọng nữ cao rõ rệt $> 195\text{ Hz}$), đặt $w_e = 0,35$ để ưu tiên bằng chứng vật lý rõ ràng:
     $$P(\text{female}) = w_e \cdot P_{\text{emb}}(\text{female}) + (1 - w_e) \cdot P_{\text{ac}}(\text{female})$$
2. **Trường hợp 2 — Chỉ có đặc trưng âm học (thiếu vector CAM++):**
   - Tự động dự phòng 100% về kênh âm học: $P(\text{female}) = P_{\text{ac}}(\text{female})$.
3. **Trường hợp 3 — Chỉ có vector CAM++ 192 chiều (danh sách $F_0$ rỗng):**
   - Phân loại trực tiếp qua kênh vector CAM++: $P(\text{female}) = P_{\text{emb}}(\text{female})$, ước lượng cao độ mặc định tương ứng với giới tính dự đoán (`135.0 Hz` cho nam, `205.0 Hz` cho nữ).
4. **Trường hợp 4 — Thiếu cả hai nguồn dữ liệu:**
   - Trả về giá trị mặc định an toàn (`gender = "male"`, `gender_confidence = 0.50`, `review_needed = False`) để giữ tương thích ngược.

#### D. Quyết định Nhãn, Độ tin cậy và Cờ Rà soát
- `gender = "female"` nếu $P(\text{female}) \ge 0,50$, ngược lại `"male"`.
- `raw_conf = max(P(female), 1.0 - P(female))`
- `gender_confidence = round(min(0.98, max(0.50, raw_conf)), 2)`
- `channel_conflict = (has_acoustic and has_embedding and abs(P_emb - P_ac) > 0.45)`
- `review_needed = (gender_confidence < 0.75) or channel_conflict`

---

## 3. Hợp đồng Dữ liệu và Tích hợp Hệ thống

1. **`src/ai_engines/speaker_gender_classifier.py`:**
   - Cung cấp lớp `SpeakerGenderClassifier` với các phương thức tĩnh:
     - `extract_representative_embedding(embedding=None, prototypes=None) -> Optional[np.ndarray]`
     - `predict_from_embedding(embedding: np.ndarray) -> float`
     - `predict_from_acoustics(f0_list: List[float], centroid: float, iqr_f0: float, band_energies: Optional[np.ndarray]) -> Tuple[float, float, float]`
     - `classify(f0_list, centroid=1500.0, iqr_f0=15.0, band_energies=None, allow_child=None, embedding=None, prototypes=None) -> Dict[str, Any]`
2. **`src/ai_engines/speaker_diarization.py`:**
   - Khi xây dựng `profile.prototypes` trong `SpeakerDiarizationCoordinator.process_video_subtitles`, tính thêm vector trung bình chuẩn hóa L2 `profile.prototypes["mean"]` từ tất cả các đoạn thoại tin cậy của nhân vật.
   - Lưu danh sách vector `embeddings` vào ánh xạ theo chỉ số khối để `_sync_profiles_after_visual_verification` cập nhật lại `profile.prototypes["mean"]` nếu bộ kiểm chứng thị giác Giai đoạn 2 điều chỉnh nhãn người nói.
3. **`src/ai_engines/tts_engine.py`:**
   - Mở rộng `AcousticClassifier.classify` nhận thêm `embedding: Optional[np.ndarray] = None` và `prototypes: Optional[Dict[str, Any]] = None`, gọi thẳng `SpeakerGenderClassifier.classify`.
   - Trong `TTSEngine.detect_speakers_from_video`, truyền `prototypes=prof_data.get("prototypes") or getattr(prof, "prototypes", None)` vào `AcousticClassifier.classify`.

---

## 4. Tiêu chí Nghiệm thu

1. Giọng nam tiếng Việt có đỉnh thanh điệu cao ($F_0$ trung vị $172\text{--}182\text{ Hz}$ nhưng $P_{25}(F_0) \le 145\text{ Hz}$ và năng lượng trầm cao hoặc vector CAM++ nam) được phân loại chính xác là `"male"`.
2. Giọng nữ trầm ($F_0$ trung vị $158\text{--}168\text{ Hz}$ nhưng trọng tâm phổ sáng $\ge 1720\text{ Hz}$ và thiếu năng lượng ngực hoặc vector CAM++ nữ) được phân loại chính xác là `"female"`.
3. Khi chỉ có vector CAM++ 192 chiều mà `f0_list=[]`, bộ phân loại vẫn dự đoán đúng giới tính `"male"` / `"female"` theo vector CAM++.
4. Khi hai kênh âm học và vector CAM++ xung đột mạnh ($|P_{\text{emb}} - P_{\text{ac}}| > 0,45$), cờ `review_needed` tự động bật `True`.
5. Không phát sinh bất kỳ lỗi hồi quy nào trên toàn bộ bộ kiểm thử hiện có.

# -*- coding: utf-8 -*-
# EN: Estimates the gender and age group of a speaker, which helps to suggest a suitable
# voice.
# VI: Ước lượng giới tính và nhóm tuổi của người nói để gợi ý giọng phù hợp.
"""
Bộ phân loại giới tính người nói lai hai tầng (Giai đoạn 3).

Kết hợp:
- Tầng 1: Sàng lọc giọng trẻ em bằng quy tắc âm học vật lý.
- Tầng 2: Phân định Nam / Nữ bằng mô hình học máy kết hợp giữa đặc trưng âm học
  chống nhiễu thanh điệu tiếng Việt (cao độ nền thanh quản P25 + P50, trọng tâm phổ,
  tỷ lệ cộng hưởng ngực - thanh quản, độ dốc formant) và siêu phẳng phân lớp tuyến tính
  trên vector đặc trưng người nói CAM++ 192 chiều.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Tâm mẫu giới tính 192 chiều chuẩn hóa L2 và hướng phân lớp tuyến tính hiệu chuẩn từ mô hình campplus.onnx
_MALE_CENTROID_192D = np.array([
    -0.09533, -0.04953, 0.06093, -0.09753, -0.04626, 0.0469, -0.02033, -0.02478, -0.04843, 0.0807,
    -0.01877, 0.08565, 0.0782, -0.03457, 0.04809, 0.0285, -0.00164, 0.00702, -0.02145, -0.01569,
    0.14086, 0.01519, -0.15618, 0.15306, 0.0218, -0.11615, 0.0518, 0.07991, 0.03064, -0.02739,
    0.02567, -0.02423, 0.02554, -0.08902, -0.08282, -0.14055, -0.0838, 0.03502, 0.0742, 0.04777,
    0.11725, 0.06579, -0.04146, 0.02739, 0.07426, 0.00309, -0.02749, -0.01899, 0.00546, 0.04292,
    0.05264, -0.02572, 0.07656, -0.0207, 0.09615, -0.04726, 0.09158, -0.03576, -0.09536, -0.09061,
    -0.03381, 0.15367, 0.02328, 0.00316, -0.02152, 0.01925, 0.06322, 0.14913, 0.03322, -0.12222,
    0.00219, 0.15674, 0.02402, -0.02983, -0.07607, -0.04029, 0.16913, 0.05749, 0.00349, 0.02267,
    0.09332, -0.01559, 0.04877, 0.06324, 0.02085, 0.08177, 0.13571, 0.05189, -0.06611, -0.07718,
    0.01193, 0.01441, -0.11827, 0.0958, -0.0189, 0.02406, 0.02746, -0.03498, -0.05935, -0.03801,
    0.14318, -0.0686, 0.14061, -0.13468, 0.09284, 0.03428, 0.00981, -0.02009, 0.17343, -0.03962,
    -0.00907, -0.05735, 0.09582, 0.02826, 0.10953, 0.08441, 0.08367, 0.13802, 0.05745, 0.00832,
    0.00199, 0.01855, -0.05645, 0.06234, -0.08992, 0.09918, 0.06131, 0.085, -0.01915, 0.06473,
    0.0931, -0.01358, 0.07053, 0.07187, 0.01159, 0.0573, -0.07902, 0.01371, -0.0441, 0.03336,
    0.14292, -0.08663, 0.01436, 0.034, -0.05266, -0.04064, 0.12637, 0.12879, -0.0706, -0.06429,
    -0.01047, 0.0813, 0.02613, 0.05561, -0.10535, -0.06016, 0.01788, -0.00317, 0.02604, 0.06187,
    0.01134, -0.01159, 0.0643, -0.03638, 0.07554, -0.15014, 0.10795, 0.01593, -0.04669, -0.13649,
    -0.06493, -0.08693, 0.05265, 0.05508, -0.09385, 0.04023, -0.00732, -0.01226, 0.13163, 0.00306,
    -0.00741, -0.01329, 0.01661, -0.0031, -0.08319, -0.1148, 0.10545, -0.03066, -0.00614, 0.06072,
    -0.0585, 0.05468,
], dtype=np.float32)

_FEMALE_CENTROID_192D = np.array([
    -0.10163, -0.04267, 0.04134, -0.11873, -0.05068, 0.01949, -0.02909, -0.01781, 0.01512, 0.06021,
    -0.04202, 0.09031, 0.07951, -0.04192, 0.04756, 0.03874, 0.02322, 0.01139, 0.00751, 0.01265,
    0.15236, 0.03521, -0.13541, 0.16428, 0.00375, -0.12171, 0.03949, 0.04242, -0.00595, -0.00213,
    0.0542, -0.00278, 0.00549, -0.03885, -0.10452, -0.11361, -0.07299, 0.05786, 0.08532, -0.00174,
    0.11609, 0.05336, -0.05884, 0.08323, 0.1049, -0.02741, -0.03501, -0.03767, 0.03871, 0.01973,
    0.00588, -0.04274, 0.03981, -0.02224, 0.09791, -0.05181, 0.09462, -0.03929, -0.11029, -0.07165,
    -0.04957, 0.10978, 0.04654, -0.0069, -0.01442, -0.02117, 0.08272, 0.14354, 0.02817, -0.12377,
    0.02533, 0.16829, 0.03015, -0.01065, -0.11408, -0.03332, 0.15611, 0.06384, -0.01015, 0.00714,
    0.11455, -0.01305, 0.05193, 0.09909, 0.00216, 0.06481, 0.10981, 0.07357, -0.03761, -0.10548,
    0.03988, -0.00119, -0.13501, 0.07293, -0.00225, 0.0388, 0.01317, -0.06353, -0.09044, -0.08815,
    0.11804, -0.05751, 0.08312, -0.10052, 0.09305, 0.01973, -0.00257, -0.03558, 0.13468, 0.00107,
    -0.02281, -0.09527, 0.0743, 0.02819, 0.1222, 0.09349, 0.07913, 0.14387, 0.04448, -0.01855,
    -0.01406, -0.01453, -0.05361, 0.05117, -0.15327, 0.12333, 0.05441, 0.05387, -0.02014, 0.06099,
    0.03231, 0.04422, 0.0836, 0.03319, 0.03916, 0.10343, -0.11154, -0.01411, -0.03097, 0.06914,
    0.14142, -0.10773, 0.03834, 0.04413, -0.04626, -0.06482, 0.09125, 0.13487, -0.03832, -0.05025,
    -0.02893, 0.05183, 0.01574, 0.09854, -0.09962, -0.04726, 0.02297, 0.04106, 0.01383, 0.05213,
    0.0096, -0.03253, 0.00917, -0.07958, 0.07974, -0.12458, 0.08225, 0.02158, -0.05004, -0.15364,
    -0.04802, -0.06742, 0.05043, 0.04456, -0.10785, 0.05893, 0.01557, 0.02002, 0.14027, 0.00708,
    -0.00586, -0.02781, 0.00681, 0.01566, -0.05799, -0.1285, 0.07409, -0.0422, -0.0051, 0.04822,
    -0.06139, 0.0846,
], dtype=np.float32)

_MALE_CENTROID_192D /= max(float(np.linalg.norm(_MALE_CENTROID_192D)), 1e-12)
_FEMALE_CENTROID_192D /= max(float(np.linalg.norm(_FEMALE_CENTROID_192D)), 1e-12)
_W_EMB_192D = _FEMALE_CENTROID_192D - _MALE_CENTROID_192D
_W_EMB_192D /= max(float(np.linalg.norm(_W_EMB_192D)), 1e-12)
_B_EMB_192D = -0.5 * float(np.dot(_W_EMB_192D, _FEMALE_CENTROID_192D + _MALE_CENTROID_192D))


def _sigmoid(x: float) -> float:
    x_clamped = max(-20.0, min(20.0, float(x)))
    return float(1.0 / (1.0 + np.exp(-x_clamped)))


class SpeakerGenderClassifier:
    """
    Bộ phân loại giới tính và nhóm tuổi lai hai tầng kết hợp đặc trưng âm học
    chống nhiễu thanh điệu tiếng Việt và vector đặc trưng người nói CAM++ 192 chiều.
    """

    EMBEDDING_DIM = 192

    @classmethod
    def get_male_centroid(cls) -> np.ndarray:
        """Trả về bản sao vector tâm mẫu giới tính nam 192 chiều đã chuẩn hóa L2."""
        return _MALE_CENTROID_192D.copy()

    @classmethod
    def get_female_centroid(cls) -> np.ndarray:
        """Trả về bản sao vector tâm mẫu giới tính nữ 192 chiều đã chuẩn hóa L2."""
        return _FEMALE_CENTROID_192D.copy()

    @classmethod
    def _validate_and_normalize_embedding(cls, vec: Any) -> Optional[np.ndarray]:
        if vec is None:
            return None
        try:
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        except Exception:
            return None
        if arr.size != cls.EMBEDDING_DIM or not np.all(np.isfinite(arr)):
            return None
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-6:
            return None
        return (arr / norm).astype(np.float32)

    @classmethod
    def extract_representative_embedding(
        cls,
        embedding: Optional[np.ndarray] = None,
        prototypes: Optional[Dict[str, Any]] = None,
    ) -> Optional[np.ndarray]:
        """
        Trích xuất vector đại diện 192 chiều chuẩn hóa L2 từ tham số embedding trực tiếp
        hoặc từ bảng mẫu nòng cốt prototypes của nhân vật.
        """
        direct = cls._validate_and_normalize_embedding(embedding)
        if direct is not None:
            return direct

        if not prototypes or not isinstance(prototypes, dict):
            return None

        mean_proto = cls._validate_and_normalize_embedding(prototypes.get("mean"))
        if mean_proto is not None:
            return mean_proto

        weighted_sum = np.zeros(cls.EMBEDDING_DIM, dtype=np.float32)
        total_weight = 0.0
        key_weights = [("normal", 0.60), ("high_energy", 0.20), ("low_energy", 0.20)]
        for k, w in key_weights:
            v = cls._validate_and_normalize_embedding(prototypes.get(k))
            if v is not None:
                weighted_sum += w * v
                total_weight += w

        if total_weight <= 0.0:
            for v_raw in prototypes.values():
                v = cls._validate_and_normalize_embedding(v_raw)
                if v is not None:
                    weighted_sum += v
                    total_weight += 1.0

        if total_weight <= 0.0:
            return None
        return cls._validate_and_normalize_embedding(weighted_sum)

    @classmethod
    def predict_from_embedding(cls, embedding: np.ndarray) -> float:
        """
        Tính xác suất hậu nghiệm P(female) từ vector đặc trưng CAM++ 192 chiều đã chuẩn hóa L2.
        """
        norm_emb = cls._validate_and_normalize_embedding(embedding)
        if norm_emb is None:
            return 0.5
        proj = float(np.dot(_W_EMB_192D, norm_emb)) + _B_EMB_192D
        cos_diff = float(np.dot(norm_emb, _FEMALE_CENTROID_192D) - np.dot(norm_emb, _MALE_CENTROID_192D))
        # Hệ số khuếch đại hiệu chuẩn theo biên phân tách cos(mu_m, mu_f) = 0.9437 (độ rộng chiếu ~0.336)
        logit = 10.5 * proj + 6.0 * cos_diff
        return _sigmoid(logit)

    @classmethod
    def predict_from_acoustics(
        cls,
        f0_list: List[float],
        centroid: float = 1500.0,
        iqr_f0: float = 15.0,
        band_energies: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, float]:
        """
        Tính xác suất P(female) từ đặc trưng âm học đa biến chống nhiễu thanh điệu tiếng Việt.
        Trả về bộ 3: (p_female_acoustic, f0_base_hz, low_high_ratio).
        """
        clean_f0 = [float(f) for f in f0_list if f is not None and np.isfinite(f) and f > 40.0]
        if not clean_f0:
            return 0.5, 150.0, 1.0

        median_f0 = float(np.median(clean_f0))
        if len(clean_f0) >= 4:
            p25_f0 = float(np.percentile(clean_f0, 25))
            # Cao độ nền thanh quản: neo giữ tần số nghỉ dây thanh khi câu thoại có dấu sắc/hỏi/ngã
            f0_base = 0.45 * p25_f0 + 0.55 * median_f0
        else:
            f0_base = median_f0

        low_high_ratio = 1.0
        formant_slope = 0.0
        if band_energies is not None and len(band_energies) >= 8:
            b_arr = np.asarray(band_energies, dtype=np.float32).reshape(-1)
            if np.all(np.isfinite(b_arr)):
                low_energy = float(np.sum(b_arr[0:2]))
                high_energy = float(np.sum(b_arr[5:8])) + 1e-6
                low_high_ratio = low_energy / high_energy
                b_norm = b_arr[:8] / (float(np.linalg.norm(b_arr[:8])) + 1e-6)
                formant_slope = float(np.sum(b_norm[4:7]) - np.sum(b_norm[0:3]))

        # Hàm quyết định Logistic đa biến
        z_f0 = 1.65 * ((f0_base - 172.0) / 18.0)
        z_cent = 0.65 * ((float(centroid) - 1620.0) / 320.0)
        z_ratio = -0.75 * ((low_high_ratio - 1.18) / 0.45)
        z_slope = 0.85 * formant_slope

        logit_ac = z_f0 + z_cent + z_ratio + z_slope
        return _sigmoid(logit_ac), f0_base, low_high_ratio

    @classmethod
    def classify(
        cls,
        f0_list: List[float],
        centroid: float = 1500.0,
        iqr_f0: float = 15.0,
        band_energies: Optional[np.ndarray] = None,
        allow_child: Optional[bool] = None,
        embedding: Optional[np.ndarray] = None,
        prototypes: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Phân loại giới tính, độ tuổi, mức cao độ và phong cách giọng nói theo kiến trúc lai hai tầng.
        Tương thích ngược 100% với đầu ra của AcousticClassifier.classify.
        """
        clean_f0 = [float(f) for f in (f0_list or []) if f is not None and np.isfinite(f) and f > 40.0]
        rep_emb = cls.extract_representative_embedding(embedding=embedding, prototypes=prototypes)
        has_ac = len(clean_f0) > 0
        has_emb = rep_emb is not None

        if not has_ac and not has_emb:
            return {
                "gender": "male",
                "gender_confidence": 0.5,
                "age_group": "young_adult",
                "pitch_level": "moderate",
                "pitch_hz": 150.0,
                "style_tag": "natural",
                "review_needed": False,
            }

        # Tính tỷ lệ năng lượng dải trầm / dải cao phục vụ cả Tầng 1 và Tầng 2
        low_high_ratio = 1.0
        if band_energies is not None and len(band_energies) >= 8:
            b_arr = np.asarray(band_energies, dtype=np.float32).reshape(-1)
            if np.all(np.isfinite(b_arr)):
                low_energy = float(np.sum(b_arr[0:2]))
                high_energy = float(np.sum(b_arr[5:8])) + 1e-6
                low_high_ratio = low_energy / high_energy

        if has_ac:
            median_f0 = float(np.median(clean_f0))
            pitch_hz = round(median_f0, 1)

            # Tầng 1: Phát hiện giọng trẻ em bằng rào chắn âm học vật lý
            if allow_child is None:
                is_child = (median_f0 >= 250.0 and centroid > 2350.0) or (median_f0 >= 285.0)
            elif allow_child is True:
                is_child = (median_f0 >= 240.0 and centroid > 2000.0) or (median_f0 >= 265.0)
            else:
                is_child = False

            if is_child:
                age_group = "child"
                pitch_level = "very_high" if median_f0 > 275.0 else "high"
                style_tag = "hoat_hinh"
                gender = "female" if (low_high_ratio < 0.9 or centroid > 2300.0) else "male"
                return {
                    "gender": gender,
                    "gender_confidence": 0.70,
                    "age_group": age_group,
                    "pitch_level": pitch_level,
                    "pitch_hz": pitch_hz,
                    "style_tag": style_tag,
                    "review_needed": True,
                }

        # Tầng 2: Phân định giới tính người lớn bằng học máy kết hợp
        p_ac, f0_base, _ = cls.predict_from_acoustics(clean_f0, centroid, iqr_f0, band_energies) if has_ac else (0.5, 150.0, low_high_ratio)
        p_emb = cls.predict_from_embedding(rep_emb) if has_emb else 0.5

        channel_conflict = False
        if has_ac and has_emb:
            channel_conflict = abs(p_emb - p_ac) > 0.45
            # Trong vùng giao thoa nhạy cảm thanh điệu 155 - 195 Hz, tăng trọng số của vector CAM++
            if 155.0 <= f0_base <= 195.0:
                w_emb = 0.60
            else:
                w_emb = 0.35
            p_female = w_emb * p_emb + (1.0 - w_emb) * p_ac
        elif has_ac:
            p_female = p_ac
        else:
            p_female = p_emb
            median_f0 = 205.0 if p_female >= 0.5 else 135.0
            pitch_hz = round(median_f0, 1)

        gender = "female" if p_female >= 0.5 else "male"
        raw_conf = p_female if gender == "female" else (1.0 - p_female)
        gender_confidence = round(min(0.98, max(0.50, raw_conf)), 2)

        # Phân loại nhóm tuổi và mức cao độ theo giới tính đã xác định
        if gender == "male":
            if (median_f0 < 105.0 and centroid < 1000.0) or (median_f0 < 95.0 and iqr_f0 > 25.0):
                age_group = "elderly"
                pitch_level = "very_low"
                style_tag = "ke_chuyen"
            elif median_f0 < 120.0 and (centroid < 1300.0 or iqr_f0 > 22.0):
                age_group = "middle_aged"
                pitch_level = "low"
                style_tag = "ke_chuyen"
            elif centroid > 1900.0 and iqr_f0 > 22.0 and median_f0 > 155.0:
                age_group = "teenager"
                pitch_level = "high"
                style_tag = "soi_noi"
            else:
                age_group = "young_adult"
                pitch_level = "low" if median_f0 < 120.0 else ("high" if median_f0 > 155.0 else "moderate")
                style_tag = "thuyet_minh"
        else:
            if (median_f0 < 165.0 and centroid < 1300.0) or (median_f0 < 155.0 and iqr_f0 > 25.0):
                age_group = "elderly"
                pitch_level = "low"
                style_tag = "ke_chuyen"
            elif median_f0 < 185.0 and (centroid < 1600.0 or iqr_f0 > 20.0):
                age_group = "middle_aged"
                pitch_level = "low"
                style_tag = "ke_chuyen"
            elif centroid > 2100.0 and iqr_f0 > 22.0 and median_f0 > 225.0:
                age_group = "teenager"
                pitch_level = "high"
                style_tag = "soi_noi"
            else:
                age_group = "young_adult"
                pitch_level = "high" if median_f0 > 215.0 else "moderate"
                style_tag = "tam_su"

        review_needed = (gender_confidence < 0.75) or channel_conflict

        return {
            "gender": gender,
            "gender_confidence": gender_confidence,
            "age_group": age_group,
            "pitch_level": pitch_level,
            "pitch_hz": pitch_hz,
            "style_tag": style_tag,
            "review_needed": review_needed,
        }

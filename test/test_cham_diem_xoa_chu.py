"""Giữ điểm tách nét chữ không tụt so với mức đã đạt được."""
import numpy as np
import pytest

from scripts import cham_diem_xoa_chu as bench

# Phần chữ còn sót và phần nền xóa nhầm tối đa, tính theo phần trăm.
LIMITS = {"Chữ trắng viền đen":(0.3,0.5),"Chữ trắng không viền":(0.6,3),"Chữ vàng viền nâu":(1,0.8),
          "Biển hiệu có viền":(0.5,7),"Đường kẻ chạy qua":(0.3,5),"Hai màu chữ":(0.1,1.2),
          "Chữ mờ dần":(5,1.5),"Chữ trên giấy":(0.5,1.5),"Chữ đè lên người":(0.4,2),
          # Hình nhỏ cạnh chữ hiện vẫn bị xóa một phần. Hạ mức này khi khắc phục được.
          "Có ngôi sao cạnh chữ":(3,23)}


@pytest.fixture(scope="module")
def result():
    try:
        bench._font(24)
    except RuntimeError as error:
        pytest.skip(str(error))
    return bench.score()


@pytest.mark.parametrize("name",list(bench.SCENES))
def test_score_does_not_drop(result, name):
    missed,extra = result[name]
    assert missed <= LIMITS[name][0], f"Còn sót {missed}% nét chữ"
    assert extra <= LIMITS[name][1], f"Xóa nhầm {extra}% nền"


def test_measures_tell_missed_letters_from_erased_backdrop():
    back = np.full((100,200,3),90,np.uint8)
    image = back.copy()
    image[40:60,50:90] = 255
    q = np.float32([[40,30],[160,30],[160,70],[40,70]])
    exact = np.zeros((100,200),np.uint8)
    exact[40:60,50:90] = 255
    assert bench.measure(back,image,q,exact) == (0,0)
    assert bench.measure(back,image,q,np.zeros_like(exact))[0] == 1
    assert bench.measure(back,image,q,np.full_like(exact,255))[1] > 0.5

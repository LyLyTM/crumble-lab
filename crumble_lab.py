"""Census các con số trong abstract Crumble (arXiv:2612.44439).

Abstract in đúng một con số: 1,45M tương tác người-vật được gán nhãn tự
động. Toàn bộ phía kết quả là tính từ so sánh: "outperforms all
optimization-based and initialization-free learning-based methods" trên
Open3DHOI, "successful transfer" trên BEHAVE, "sets a new state of the
art ... surpassing all specialized methods" cho dense 3D human contact
estimation trên DAMON và 3DIR. Không metric, không điểm tuyệt đối,
không n, không runtime, không tỉ lệ nhiễu nhãn.

Mọi hàm dùng Fraction để số hữu tỉ chính xác. Mô hình đồ chơi được ghi
rõ là đồ chơi: chúng cho thấy khoảng giá trị còn tương thích với
nguyên văn abstract, không phải ước lượng về hệ thật.
"""
from fractions import Fraction

LABELS = Fraction(145, 100) * 10**6          # 1,45M tương tác
BENCHMARKS_WITH_WIN_CLAIM = 3                # Open3DHOI, DAMON, 3DIR
BENCHMARKS_TOTAL = 4                         # + BEHAVE (transfer)


def label_rounding_band():
    """1,45M với 3 chữ số có nghĩa: số thật trong [1,445M; 1,455M)."""
    lo, hi = Fraction(1445, 1000) * 10**6, Fraction(1455, 1000) * 10**6
    return lo, hi, hi - lo, (hi - lo) / 2 / LABELS


def unique_images(interactions_per_image):
    """Abstract đếm tương tác, không đếm ảnh: ảnh duy nhất = 1,45M / k."""
    return LABELS / interactions_per_image


def clean_equivalent(noise_rate):
    """Nhãn sạch tương đương nếu tỉ lệ q nhãn sai hoàn toàn (đồ chơi)."""
    return LABELS * (1 - noise_rate)


def effective_labels(rho):
    """Mẫu hiệu dụng khi lỗi nhãn tương quan rho (cùng foundation model).

    N_eff = N / (1 + (N-1)*rho): tương quan rất nhỏ cũng chặn trần
    thông tin độc lập, vì lỗi hệ thống của model gán nhãn không tự
    triệt tiêu khi tăng N.
    """
    return LABELS / (1 + (LABELS - 1) * rho)


def rank_one_probability(n_baselines):
    """Dưới null hoán đổi được, P(đứng đầu trong m baseline + mình)."""
    return Fraction(1, n_baselines + 1)


def sign_pvalue(k_wins):
    """Thắng tuyệt đối k benchmark độc lập: p = 1/2^k (một phía)."""
    return Fraction(1, 2**k_wins)


def labeling_hours(seconds_per_label):
    """Chi phí gán nhãn 1,45M ở t giây/nhãn, quy ra giờ (đồ chơi)."""
    return LABELS * seconds_per_label / 3600


def breakeven_images(labeling_seconds_total, saving_seconds_per_image):
    """Số ảnh inference để khấu hao chi phí gán nhãn (đồ chơi)."""
    return Fraction(labeling_seconds_total) / saving_seconds_per_image


def margin_compatible(epsilon):
    """'Outperforms all' tương thích với mọi biên dương, kể cả epsilon.

    Trả về True nếu biên epsilon > 0 vẫn khớp nguyên văn abstract —
    abstract không in biên tối thiểu nào nên luôn True với epsilon > 0.
    """
    return epsilon > 0


def excluded_category():
    """Hai nhóm được nêu tên trên Open3DHOI; nhóm thứ ba không được nhắc.

    'optimization-based' + 'initialization-free learning-based' để lại
    nhóm learning-based CÓ initialization (feedforward khởi tạo từ
    foundation model, không tối ưu test-time) ngoài phạm vi tuyên bố.
    """
    claimed = ("optimization-based", "initialization-free learning-based")
    unclaimed = "initialization-based learning-based (no test-time optimization)"
    return claimed, unclaimed

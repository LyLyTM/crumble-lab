"""6 bảng census cho abstract Crumble (arXiv:2612.44439)."""
from fractions import Fraction

import crumble_lab as c


def pct(x, digits=2):
    return f"{float(x) * 100:.{digits}f}%"


print("Bảng 1 — 1,45M là tương tác, không phải ảnh; dải làm tròn")
lo, hi, width, rel = c.label_rounding_band()
print(f"  dải số thật [{int(lo):,}; {int(hi):,}) rộng {int(width):,} nhãn, ±{pct(rel, 3)}")
for k in (1, 2, 3, 5):
    print(f"  {k} tương tác/ảnh -> {float(c.unique_images(k)):,.0f} ảnh duy nhất")

print("Bảng 2 — nhiễu nhãn không in: nhãn sạch tương đương (đồ chơi)")
for q in (Fraction(1, 10), Fraction(3, 10), Fraction(1, 2)):
    print(f"  q={pct(q, 0)} sai -> {float(c.clean_equivalent(q)):,.0f} nhãn sạch tương đương")

for rho in (Fraction(1, 10_000), Fraction(1, 1_000), Fraction(1, 100)):
    print(f"  lỗi tương quan rho={float(rho):g} -> mẫu hiệu dụng {float(c.effective_labels(rho)):,.0f}")
print("Bảng 3 — 'outperforms all': xác suất đứng đầu dưới null theo số baseline m")
for m in (2, 4, 9, 19, 49):
    print(f"  m={m:2d} baseline -> P(đứng đầu|null hoán đổi) = {pct(c.rank_one_probability(m), 1)}")
print("  số baseline mỗi nhóm không in nên ngay cả cận này không kiểm tra được")

print("Bảng 4 — thắng tuyệt đối k benchmark: sign p một phía")
for k in (2, 3, 4, 5):
    print(f"  k={k} -> p = 1/{2**k} = {float(c.sign_pvalue(k)):.4f}")
print("  abstract có 3 tuyên bố thắng (Open3DHOI/DAMON/3DIR): p=0,125 nếu độc lập,")
print("  nhưng chung một mô hình/feature nên độc lập là cận lạc quan")

print("Bảng 5 — đánh đổi test-time optimization lấy gán nhãn: khấu hao (đồ chơi)")
for t in (1, 5, 30):
    print(f"  gán nhãn {t}s/nhãn -> {float(c.labeling_hours(t)):,.1f} giờ tổng")
total_5s = c.LABELS * 5
for d in (Fraction(1, 10), 1, 10, 60):
    n = c.breakeven_images(total_5s, d)
    print(f"  tiết kiệm {float(d):g}s/ảnh lúc inference -> hòa vốn sau {float(n):,.0f} ảnh")
print("  abstract không in runtime phía nào nên điểm hòa vốn thật không suy ra được")

print("Bảng 6 — phạm vi 'all' trên Open3DHOI")
claimed, unclaimed = c.excluded_category()
print(f"  được tuyên bố thắng: {', '.join(claimed)}")
print(f"  không được nhắc:     {unclaimed}")
print(f"  biên epsilon=1e-9 vẫn khớp nguyên văn: {c.margin_compatible(Fraction(1, 10**9))}")

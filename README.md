# crumble-lab — kiểm chứng số liệu abstract Crumble

Kiểm chứng độc lập các con số trong abstract của **Crumble:
Large-Scale Pretraining for Human-Object Interaction Reconstruction**
(Alexandros Benetatos, Ilya A. Petrov, Gerard Pons-Moll, Gül Varol,
[arXiv:2612.44439](https://arxiv.org/abs/2612.44439), nộp 28/12/2026).
Lab không chạy lại hệ gốc; nó quy đổi chính các con số abstract đã in
thành hệ quả kiểm tra được, bằng thư viện chuẩn Python thuần
(`Fraction` cho số hữu tỉ chính xác).

## Số liệu abstract đã in

- Ý tưởng: đánh đổi nhãn sạch và test-time optimization lấy giám sát
  nhiễu quy mô lớn. Tự động gán nhãn **1,45M** tương tác người–vật
  "in-the-wild" bằng foundation model dựng người và vật độc lập, căn
  chỉnh qua ước lượng độ sâu một mắt; Crumble dự đoán pose toàn thân
  người + vật và trường khoảng cách tương tác từ một ảnh.
- Kết quả, toàn bộ là tính từ so sánh: trên Open3DHOI, Crumble
  "outperforms all optimization-based and initialization-free
  learning-based methods" không initialization/test-time optimization;
  "successful transfer" trên BEHAVE; probing frozen features "sets a
  new state of the art" cho dense 3D human contact estimation trên
  DAMON và 3DIR, "surpassing all specialized methods".
- Abstract không in: **bất kỳ giá trị metric nào** ở cả bốn benchmark
  (tên metric, điểm hai phía, biên thắng), tên/số baseline trong mỗi
  nhóm "all", n ảnh/mẫu từng benchmark, runtime hai phía của đánh đổi
  bỏ test-time optimization, tỉ lệ nhãn bị loại/độ nhiễu đo được, dữ
  liệu huấn luyện probe cho DAMON/3DIR, CI/lặp lại. Con số duy nhất là
  quy mô dữ liệu huấn luyện.

## Phát hiện chính

1. **Phía kết quả trống hoàn toàn; biên thắng epsilon vẫn khớp nguyên
   văn.** Ba tuyên bố thắng/SOTA trên ba benchmark không kèm một metric
   nào: khoảng cách tới baseline mạnh nhất tương thích với abstract là
   bất kỳ số dương nào. "Successful transfer" trên BEHAVE còn lỏng hơn:
   không cần thắng ai, không ngưỡng, nên cả kết quả sát mức ngẫu nhiên
   lẫn sát SOTA trong phòng lab đều khớp.
2. **"All" trên Open3DHOI chỉ là "all" của hai nhóm được nêu tên.**
   Nhóm learning-based *có* initialization nhưng không test-time
   optimization (feedforward khởi tạo từ foundation model) không được
   nhắc tới — một phương pháp thuộc nhóm đó thắng Crumble vẫn hoàn
   toàn khớp nguyên văn. Số baseline mỗi nhóm cũng không in: dưới null
   hoán đổi được, đứng đầu trong m baseline có xác suất 20% (m=4),
   10% (m=9), 5% (m=19), nhưng m không rõ nên ngay cả cận lạc quan này
   không kiểm tra được.
3. **Ba tuyên bố thắng chưa đủ cho ý nghĩa thống kê.** Thắng tuyệt đối
   3 benchmark độc lập cho sign p = 1/8 = 0,125; cần 5 mới p < 0,05.
   Và ba tuyên bố dùng chung một mô hình/feature đóng băng nên độc lập
   là cận lạc quan — đơn vị bằng chứng thật gần một hệ duy nhất được
   đo ba lần hơn là ba hệ độc lập.
4. **1,45M là tương tác, không phải ảnh, và nhiễu không được định
   lượng.** Dải làm tròn [1,445M; 1,455M) rộng 10.000 nhãn (±0,345%).
   Nếu trung bình 2/3/5 tương tác mỗi ảnh, ảnh duy nhất chỉ còn
   725.000/483.333/290.000. Tỉ lệ nhãn sai q = 10/30/50% (đồ chơi) cho
   nhãn sạch tương đương 1,305M/1,015M/0,725M. Quan trọng hơn: nhãn do
   cùng các foundation model sinh nên lỗi có tương quan — mẫu hiệu
   dụng N/(1+(N−1)ρ) tụt xuống ~9.932 tại ρ=0,0001, ~999 tại ρ=0,001
   và ~100 tại ρ=0,01. Quy mô không tự triệt tiêu lỗi hệ thống của
   model gán nhãn; abstract thừa nhận nhãn "can be noisy" nhưng không
   cho một số đo nhiễu nào.
5. **Đánh đổi hiệu quả không có phía chi phí.** Bỏ test-time
   optimization tiết kiệm bao nhiêu giây/ảnh, và gán nhãn 1,45M tốn
   bao nhiêu, đều không in. Đồ chơi: gán nhãn 1/5/30 giây mỗi nhãn là
   402,8/2.013,9/12.083,3 giờ tổng; với mốc 5 giây/nhãn, tiết kiệm
   inference 0,1/1/10/60 giây mỗi ảnh hòa vốn sau
   72,5M/7,25M/725.000/120.833 ảnh. Điểm hòa vốn thật không suy ra
   được từ abstract — claim "trade ... for large-scale noisy
   supervision" mới kiểm chứng được phía quy mô.
6. **"Frozen features" không có nghĩa không giám sát phía probe.**
   SOTA trên DAMON/3DIR đến từ probing feature đóng băng, nhưng abstract
   không in probe được huấn luyện trên bao nhiêu dữ liệu contact, dung
   lượng probe, hay baseline chuyên biệt dùng cùng dữ liệu huấn luyện
   hay không — phần đóng góp của pretraining 1,45M so với giám sát
   probe không tách được.

## Chạy

```bash
python3 -m unittest -v   # 12 test
python3 benchmark.py     # 6 bảng census
```

## English summary

Independent census of the single number in the abstract of
arXiv:2612.44439 (Crumble pretrains on 1.45M automatically labeled
in-the-wild human-object interactions and claims to outperform all
optimization-based and initialization-free learning-based methods on
Open3DHOI, transfer successfully to BEHAVE, and set a new state of the
art on DAMON and 3DIR, with no metric value, baseline count, n, runtime,
or label-noise rate printed). Findings: any positive margin, however
small, matches the wording; "all" covers only the two named method
classes; three win claims give sign p = 1/8 even if independent; 1.45M
counts interactions, not images, and tiny label-error correlation caps
the effective sample near 1/rho; the efficiency trade has no printed
cost on either side, so its break-even point cannot be recovered.

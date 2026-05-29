# ViTiki-ABSA Benchmark

Benchmark Aspect-Based Sentiment Analysis (ABSA) cho review tiếng Việt trên Tiki.

Mục tiêu của project là dự đoán đồng thời nhiều cặp `Aspect#Sentiment` trong cùng một review. Một câu như:

```text
giao hàng nhanh, hàng đẹp nhưng giá hơi cao
```

có thể chứa nhiều nhãn:

```text
Dịch vụ#Tích cực
Chất lượng sản phẩm#Tích cực
Giá cả#Tiêu cực
```

Vì vậy bài toán chính được thiết kế là **multi-label classification** với 12 nhãn `Aspect#Sentiment`, thay vì ép mỗi review về một nhãn duy nhất.

---

## Kết Quả Nổi Bật

Kết quả mới nhất trong `experiments/results/` cho thấy:

- **PhoBERT multi-label** là mô hình tốt nhất hiện tại trên hầu hết metric chính: `pair_micro_f1 = 0.8110`, `exact_match = 0.5396`, `sentiment_macro_f1 = 0.7887`.
- Trong nhóm ML truyền thống, **LinearSVC + word TF-IDF** mạnh nhất theo `pair_micro_f1 = 0.7948`, cao hơn Logistic Regression và SGD.
- **BiLSTM + Attention** chưa vượt được LinearSVC/PhoBERT, nhưng vẫn là baseline neural hợp lý với `pair_micro_f1 = 0.7644`.
- Các nhãn phổ biến như `Chất lượng sản phẩm#Tích cực`, `Dịch vụ#Tích cực`, `Giá cả#Tích cực` có F1 rất cao.
- Các nhãn hiếm, đặc biệt `Giá cả#Bình thường`, `Khác#Tiêu cực`, `Khác#Bình thường`, vẫn là điểm nghẽn lớn. Đây là nguyên nhân khiến `pair_macro_f1` thấp hơn nhiều so với `pair_micro_f1`.

---

## Dataset

Dữ liệu đã chia sẵn trong:

```text
datasets/clean_data/train.json
datasets/clean_data/dev.json
datasets/clean_data/test.json
```

Thống kê từ `experiments/results/ml/dataset_statistics.json`:

| Split | Reviews | Label instances | Avg labels/review |
|---|---:|---:|---:|
| Train | 3,231 | 6,682 | 2.0681 |
| Dev | 403 | 825 | 2.0471 |
| Test | 404 | 836 | 2.0693 |

Trung bình mỗi review có hơn 2 nhãn, xác nhận rằng multi-label là cách mô hình hóa phù hợp hơn single-label.

### Label Schema

Aspects:

```text
Dịch vụ
Chất lượng sản phẩm
Giá cả
Khác
```

Sentiments:

```text
Tích cực
Tiêu cực
Bình thường
```

12 nhãn `Aspect#Sentiment`:

| ID | Label |
|---:|---|
| 0 | Dịch vụ#Tích cực |
| 1 | Dịch vụ#Tiêu cực |
| 2 | Dịch vụ#Bình thường |
| 3 | Chất lượng sản phẩm#Tích cực |
| 4 | Chất lượng sản phẩm#Tiêu cực |
| 5 | Chất lượng sản phẩm#Bình thường |
| 6 | Giá cả#Tích cực |
| 7 | Giá cả#Tiêu cực |
| 8 | Giá cả#Bình thường |
| 9 | Khác#Tích cực |
| 10 | Khác#Tiêu cực |
| 11 | Khác#Bình thường |

### Phân Bố Nhãn

| Pair label | Count |
|---|---:|
| Chất lượng sản phẩm#Tích cực | 3,303 |
| Dịch vụ#Tích cực | 1,939 |
| Chất lượng sản phẩm#Tiêu cực | 812 |
| Giá cả#Tích cực | 716 |
| Khác#Tích cực | 504 |
| Chất lượng sản phẩm#Bình thường | 396 |
| Dịch vụ#Tiêu cực | 334 |
| Khác#Tiêu cực | 82 |
| Giá cả#Tiêu cực | 74 |
| Dịch vụ#Bình thường | 70 |
| Khác#Bình thường | 59 |
| Giá cả#Bình thường | 54 |

Aspect distribution:

| Aspect | Count |
|---|---:|
| Chất lượng sản phẩm | 4,511 |
| Dịch vụ | 2,343 |
| Giá cả | 844 |
| Khác | 645 |

Sentiment distribution:

| Sentiment | Count |
|---|---:|
| Tích cực | 6,462 |
| Tiêu cực | 1,302 |
| Bình thường | 579 |

Insight từ datasets: dữ liệu nghiêng rất mạnh về sentiment **Tích cực** và aspect **Chất lượng sản phẩm**. Vì vậy cần đọc đồng thời `micro_f1`, `macro_f1`, `weighted_f1`, không chỉ nhìn một metric.

---

## Experiment Results

Các bảng dưới đây được lấy từ folder `experiments/results/`.

### Test Set Ranking

| Rank | Group | Model | Formulation | Pair Micro F1 | Pair Macro F1 | Aspect Macro F1 | Sentiment Macro F1 | Exact Match | Hamming Loss |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Transformer | PhoBERT-base-v2 | 12-label multi-label | **0.8110** | **0.5048** | **0.8102** | **0.7887** | **0.5396** | **0.0695** |
| 2 | ML | LinearSVC word TF-IDF | 12-label multi-label | 0.7948 | 0.4976 | 0.7861 | 0.7197 | 0.4579 | 0.0720 |
| 3 | ML | SGD word+char TF-IDF | 12-label multi-label | 0.7856 | 0.4512 | 0.7915 | 0.7055 | 0.4530 | 0.0761 |
| 4 | ML | Logistic Regression word TF-IDF | 12-label multi-label | 0.7803 | 0.4750 | 0.7669 | 0.7094 | 0.4530 | 0.0763 |
| 5 | ML | LinearSVC word+char TF-IDF | 12-label multi-label | 0.7661 | 0.5029 | 0.7745 | 0.7091 | 0.4059 | 0.0837 |
| 6 | DL | BiLSTM + Attention | 12-label multi-label | 0.7644 | 0.4742 | 0.7757 | 0.6722 | 0.4282 | 0.0842 |
| 7 | ML | LinearSVC char TF-IDF | 12-label multi-label | 0.7069 | 0.4621 | 0.7524 | 0.6743 | 0.3218 | 0.1081 |
| 8 | ML | ComplementNB word TF-IDF | 12-label multi-label | 0.5831 | 0.3519 | 0.6008 | 0.5650 | 0.0916 | 0.1941 |

`PhoBERT aspect-conditioned` dùng formulation khác: mỗi review được tách thành 4 sample theo aspect, rồi phân loại `Không đề cập / Tích cực / Tiêu cực / Bình thường`. Vì output không phải vector 12 nhãn trực tiếp, metric của mô hình này được báo cáo riêng ở phần dưới.

### Classical ML Baselines

Nguồn: `experiments/results/ml/ml_results_summary.csv`.

| Model | Split | Pair P | Pair R | Pair Micro F1 | Pair Macro F1 | Pair Weighted F1 | Exact Match | Hamming Loss | Aspect Micro F1 | Aspect Macro F1 | Sentiment Micro F1 | Sentiment Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lr_word | dev | 0.8171 | 0.8448 | 0.8308 | 0.5311 | 0.8424 | 0.5558 | 0.0587 | 0.9064 | 0.8220 | 0.8805 | 0.7238 |
| lr_word | test | 0.7748 | 0.7859 | 0.7803 | 0.4750 | 0.7899 | 0.4530 | 0.0763 | 0.8732 | 0.7669 | 0.8595 | 0.7094 |
| svm_word | dev | 0.8076 | 0.8545 | 0.8304 | 0.5169 | 0.8392 | 0.5484 | 0.0596 | 0.9013 | 0.8136 | 0.8849 | 0.7104 |
| svm_word | test | 0.7815 | 0.8086 | 0.7948 | 0.4976 | 0.8022 | 0.4579 | 0.0720 | 0.8845 | 0.7861 | 0.8691 | 0.7197 |
| svm_char | dev | 0.6760 | 0.8194 | 0.7408 | 0.4681 | 0.8105 | 0.3275 | 0.0978 | 0.8434 | 0.7556 | 0.8048 | 0.6681 |
| svm_char | test | 0.6639 | 0.7560 | 0.7069 | 0.4621 | 0.7652 | 0.3218 | 0.1081 | 0.8331 | 0.7524 | 0.8010 | 0.6743 |
| svm_word_char | dev | 0.7568 | 0.8412 | 0.7968 | 0.4980 | 0.8259 | 0.4442 | 0.0732 | 0.8704 | 0.7897 | 0.8509 | 0.6774 |
| svm_word_char | test | 0.7389 | 0.7955 | 0.7661 | 0.5029 | 0.7943 | 0.4059 | 0.0837 | 0.8551 | 0.7745 | 0.8509 | 0.7091 |
| sgd_word_char | dev | 0.7864 | 0.8521 | 0.8179 | 0.4867 | 0.8205 | 0.4864 | 0.0647 | 0.8924 | 0.8050 | 0.8840 | 0.7035 |
| sgd_word_char | test | 0.7638 | 0.8086 | 0.7856 | 0.4512 | 0.7898 | 0.4530 | 0.0761 | 0.8831 | 0.7915 | 0.8630 | 0.7055 |
| cnb_word | dev | 0.4985 | 0.8327 | 0.6237 | 0.3912 | 0.7701 | 0.1340 | 0.1714 | 0.7182 | 0.6235 | 0.7601 | 0.5783 |
| cnb_word | test | 0.4631 | 0.7871 | 0.5831 | 0.3519 | 0.7421 | 0.0916 | 0.1941 | 0.6872 | 0.6008 | 0.7280 | 0.5650 |

ML insight:

- `svm_word` là baseline cổ điển mạnh nhất theo `pair_micro_f1`, `weighted_f1`, `exact_match`, và `hamming_loss`.
- `svm_word_char` có `pair_macro_f1` cao nhất trong nhóm ML, nghĩa là char feature giúp một phần ở các lớp nhỏ, nhưng làm giảm `micro_f1`.
- `cnb_word` có recall cao nhưng precision thấp, dẫn đến nhiều false positive và exact match rất thấp.
- Word-level TF-IDF đủ mạnh cho review Tiki; char-level đơn lẻ không tốt bằng word-level trong thí nghiệm hiện tại.

### Deep Learning Baseline

Nguồn: `experiments/results/dl/bilstm_attention/dl_results_summary.csv`.

| Model | Split | Pair P | Pair R | Pair Micro F1 | Pair Macro F1 | Pair Weighted F1 | Exact Match | Hamming Loss | Aspect Micro F1 | Aspect Macro F1 | Sentiment Micro F1 | Sentiment Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bilstm_attention | dev | 0.7770 | 0.8533 | 0.8134 | 0.5530 | 0.8307 | 0.5211 | 0.0668 | 0.8896 | 0.8049 | 0.8805 | 0.7430 |
| bilstm_attention | test | 0.7388 | 0.7919 | 0.7644 | 0.4742 | 0.7784 | 0.4282 | 0.0842 | 0.8652 | 0.7757 | 0.8381 | 0.6722 |

DL insight:

- Dev score khá tốt nhưng test giảm rõ, đặc biệt `sentiment_macro_f1` giảm từ 0.7430 xuống 0.6722.
- BiLSTM + Attention học tốt các nhãn phổ biến nhưng chưa đủ mạnh cho nhãn hiếm.
- Với dataset cỡ 3.2k train review, pretrained Transformer đang có lợi thế rõ rệt so với neural model huấn luyện từ đầu.

### Transformer Multi-label PhoBERT

Nguồn: `experiments/results/transformer_multilabel/vinai__phobert-base-v2/test_metrics.json`.

| Model | Pair P | Pair R | Pair Micro F1 | Pair Macro F1 | Pair Weighted F1 | Exact Match | Hamming Loss | Aspect Micro F1 | Aspect Macro F1 | Sentiment Micro F1 | Sentiment Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PhoBERT-base-v2 multi-label | 0.7635 | 0.8648 | 0.8110 | 0.5048 | 0.8317 | 0.5396 | 0.0695 | 0.8989 | 0.8102 | 0.9070 | 0.7887 |

Per-label F1 trên test set:

| Label | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Dịch vụ#Tích cực | 185 | 0.8960 | 0.9784 | 0.9354 |
| Dịch vụ#Tiêu cực | 29 | 0.8800 | 0.7586 | 0.8148 |
| Dịch vụ#Bình thường | 11 | 0.1429 | 0.1818 | 0.1600 |
| Chất lượng sản phẩm#Tích cực | 334 | 0.9331 | 0.9611 | 0.9469 |
| Chất lượng sản phẩm#Tiêu cực | 83 | 0.7200 | 0.8675 | 0.7869 |
| Chất lượng sản phẩm#Bình thường | 38 | 0.4186 | 0.4737 | 0.4444 |
| Giá cả#Tích cực | 79 | 0.9036 | 0.9494 | 0.9259 |
| Giá cả#Tiêu cực | 12 | 0.4167 | 0.4167 | 0.4167 |
| Giá cả#Bình thường | 1 | 0.0000 | 0.0000 | 0.0000 |
| Khác#Tích cực | 50 | 0.3226 | 0.4000 | 0.3571 |
| Khác#Tiêu cực | 9 | 0.1628 | 0.7778 | 0.2692 |
| Khác#Bình thường | 5 | 0.0000 | 0.0000 | 0.0000 |

Transformer insight:

- PhoBERT tăng mạnh recall tổng thể (`pair_micro_recall = 0.8648`), giúp F1 cao nhất.
- Mô hình đặc biệt tốt ở các nhãn frequent-positive: `Chất lượng sản phẩm#Tích cực`, `Dịch vụ#Tích cực`, `Giá cả#Tích cực`.
- Nhãn `Tiêu cực` cho `Dịch vụ` và `Chất lượng sản phẩm` cũng được cải thiện rõ so với các baseline yếu hơn.
- Các nhãn `Bình thường` và `Khác` vẫn khó. Với support test chỉ 1, 5, 9, 11 mẫu, metric dao động mạnh và không ổn định.
- Threshold tuning có vai trò quan trọng. Các threshold tối ưu rất khác nhau giữa nhãn, ví dụ nhãn hiếm thường có threshold thấp hơn.

### Transformer Aspect-conditioned PhoBERT

Nguồn: `experiments/results/transformer_aspect_conditioned/vinai__phobert-base-v2/test_metrics.json`.

Formulation:

```text
[ASPECT] Dịch vụ [TEXT] giao hàng nhanh nhưng sản phẩm bị lỗi
```

Mô hình dự đoán một trong bốn lớp:

```text
Không đề cập
Tích cực
Tiêu cực
Bình thường
```

Kết quả test:

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| PhoBERT-base-v2 aspect-conditioned | 0.8936 | 0.7492 | 0.8924 |

Per-class report:

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Không đề cập | 880 | 0.9397 | 0.9386 | 0.9392 |
| Tích cực | 560 | 0.8765 | 0.8875 | 0.8820 |
| Tiêu cực | 133 | 0.7852 | 0.7970 | 0.7910 |
| Bình thường | 43 | 0.4286 | 0.3488 | 0.3846 |

Aspect-conditioned insight:

- Formulation này rất tốt cho câu hỏi "aspect này có được nhắc tới không, và sentiment là gì?".
- Lớp `Không đề cập`, `Tích cực`, `Tiêu cực` đều ổn.
- `Bình thường` vẫn yếu vì ít dữ liệu và ranh giới ngữ nghĩa mơ hồ hơn `Tích cực`/`Tiêu cực`.
- Vì metric khác với multi-label 12 nhãn, không nên so trực tiếp accuracy 0.8936 với exact match 0.5396 của multi-label model.

---

## So Sánh Theo Câu Hỏi Nghiên Cứu

### RQ1: ML truyền thống có còn mạnh không?

Có. LinearSVC + word TF-IDF đạt `pair_micro_f1 = 0.7948`, chỉ thấp hơn PhoBERT khoảng 0.0162 điểm tuyệt đối. Đây là baseline rất đáng giữ vì nhanh, dễ chạy, dễ giải thích.

### RQ2: Character TF-IDF có giúp không?

Có nhưng không đồng đều. `svm_word_char` có `pair_macro_f1 = 0.5029`, cao hơn `svm_word = 0.4976`, cho thấy char feature có thể hỗ trợ nhãn hiếm. Tuy nhiên `pair_micro_f1` giảm từ 0.7948 xuống 0.7661, nên word+char chưa phải lựa chọn tốt nhất nếu ưu tiên performance tổng thể.

### RQ3: Neural model train từ đầu có cạnh tranh được không?

Chưa. BiLSTM + Attention đạt `pair_micro_f1 = 0.7644`, thấp hơn LinearSVC và PhoBERT. Dataset hiện tại tương đối nhỏ, nên lợi thế của pretrained language model là rõ.

### RQ4: Multi-label hay aspect-conditioned tốt hơn?

Hai formulation phục vụ hai mục tiêu khác nhau:

- Multi-label phù hợp khi cần dự đoán toàn bộ tập `Aspect#Sentiment` của review trong một lần.
- Aspect-conditioned phù hợp khi cần hỏi riêng từng aspect, hoặc cần pipeline dễ diễn giải hơn.

Trong project hiện tại, PhoBERT multi-label là lựa chọn chính cho benchmark tổng thể; PhoBERT aspect-conditioned là hướng rất tốt cho phân tích theo aspect.

### RQ5: Class imbalance ảnh hưởng thế nào?

Ảnh hưởng rất mạnh. `pair_micro_f1` của PhoBERT là 0.8110, nhưng `pair_macro_f1` chỉ 0.5048. Khoảng cách này cho thấy mô hình làm tốt trên nhãn phổ biến nhưng còn yếu ở nhãn hiếm. Đây là vấn đề chính cần giải quyết nếu muốn nâng chất lượng ABSA thực tế.

---

## Evaluation Metrics

### Pair-level

Đánh giá trực tiếp 12 nhãn `Aspect#Sentiment`.

| Metric | Ý nghĩa |
|---|---|
| `pair_micro_f1` | F1 tổng thể trên tất cả quyết định nhãn |
| `pair_macro_f1` | Trung bình F1 theo nhãn, nhạy với nhãn hiếm |
| `pair_weighted_f1` | Macro F1 có trọng số theo support |
| `pair_subset_accuracy` | Exact match toàn bộ vector multi-label |
| `pair_hamming_loss` | Tỷ lệ quyết định nhãn bị sai |

### Aspect-level

Project gom các pair về aspect presence:

```text
Dịch vụ#Tích cực OR Dịch vụ#Tiêu cực OR Dịch vụ#Bình thường
=> Dịch vụ được nhắc tới
```

Metric:

```text
aspect_micro_f1
aspect_macro_f1
```

### Sentiment-level

Project gom các pair về sentiment presence:

```text
Any Aspect#Tiêu cực
=> Review có sentiment Tiêu cực
```

Metric:

```text
sentiment_micro_f1
sentiment_macro_f1
```

---

## Project Structure

```text
src/absa_benchmark/
├── constants.py
├── data.py
├── metrics.py
├── ml/
│   └── baselines.py
├── dl/
│   ├── dataset.py
│   ├── models.py
│   └── vocab.py
├── train_ml.py
├── train_dl.py
├── train_transformer_multilabel.py
└── train_transformer_aspect_conditioned.py
```

Kết quả thực nghiệm:

```text
experiments/results/
├── ml/
│   ├── dataset_statistics.json
│   ├── label_schema.json
│   └── ml_results_summary.csv
├── dl/
│   └── bilstm_attention/
│       ├── dev_metrics.json
│       ├── test_metrics.json
│       └── dl_results_summary.csv
├── transformer_multilabel/
│   └── vinai__phobert-base-v2/
│       ├── test_metrics.json
│       └── thresholds.json
└── transformer_aspect_conditioned/
    └── vinai__phobert-base-v2/
        ├── test_metrics.json
        └── test_predictions.csv
```

---

## Installation

```bash
pip install -r requirements.txt
```

Nếu chạy Transformer, cần PyTorch và HuggingFace Transformers:

```bash
pip install torch transformers accelerate
```

---

## Running Experiments

### ML Baselines

```bash
bash scripts/run_ml_benchmark.sh
```

Hoặc chạy thủ công:

```bash
python -m src.absa_benchmark.train_ml \
  --data-dir datasets/clean_data \
  --output-dir experiments/results/ml \
  --models lr_word svm_word svm_char svm_word_char sgd_word_char cnb_word
```

### BiLSTM + Attention

```bash
bash scripts/run_dl_benchmark.sh
```

Hoặc:

```bash
python -m src.absa_benchmark.train_dl \
  --data-dir datasets/clean_data \
  --output-dir experiments/results/dl \
  --model bilstm_attention \
  --epochs 10 \
  --batch-size 32
```

### PhoBERT Multi-label

```bash
bash scripts/run_transformer_multilabel.sh vinai/phobert-base-v2
```

Hoặc:

```bash
python -m src.absa_benchmark.train_transformer_multilabel \
  --data-dir datasets/clean_data \
  --output-dir experiments/results/transformer_multilabel \
  --model-name vinai/phobert-base-v2 \
  --epochs 5 \
  --batch-size 8 \
  --max-length 256
```

### PhoBERT Aspect-conditioned

```bash
bash scripts/run_transformer_aspect_conditioned.sh vinai/phobert-base-v2
```

Hoặc:

```bash
python -m src.absa_benchmark.train_transformer_aspect_conditioned \
  --data-dir datasets/clean_data \
  --output-dir experiments/results/transformer_aspect_conditioned \
  --model-name vinai/phobert-base-v2 \
  --epochs 5 \
  --batch-size 8 \
  --max-length 256
```

---

## Main Takeaways

1. PhoBERT multi-label là mô hình benchmark tốt nhất hiện tại cho project.
2. LinearSVC + word TF-IDF là baseline cực mạnh, nên luôn được dùng làm mốc so sánh.
3. Class imbalance là vấn đề lớn nhất, thể hiện qua khoảng cách giữa micro F1 và macro F1.
4. Các nhãn positive/frequent đã khá tốt; cải thiện tiếp nên tập trung vào `Bình thường`, `Khác`, và các nhãn negative ít mẫu.
5. Aspect-conditioned formulation có tiềm năng cao cho ứng dụng cần truy vấn từng aspect riêng biệt.

---

## Future Work

- Thử focal loss hoặc asymmetric loss cho PhoBERT multi-label.
- Oversampling hoặc augmentation cho các nhãn hiếm như `Giá cả#Bình thường`, `Khác#Bình thường`.
- Thêm confusion analysis theo aspect và sentiment.
- Đánh giá threshold tuning trên nhiều seed để kiểm tra độ ổn định.
- Thử thêm Vietnamese encoder khác như ViSoBERT hoặc XLM-R để so với PhoBERT.
- Audit thủ công các sample `Bình thường` vì ranh giới sentiment này dễ nhiễu nhãn.

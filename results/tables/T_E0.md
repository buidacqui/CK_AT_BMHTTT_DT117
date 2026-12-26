| dataset | defense | strategy | fid (victim LR) | sai số logit tương đối (trung vị) | hàng dùng được/tổng | lần thất bại |
|---|---|---|---|---|---|---|
| breast_cancer | gated_probs | pool | 0.987 ± 0.021 | 9.9e-02 | 61/62 | 0 |
| breast_cancer | gated_probs | uniform | 0.515 ± 0.225 | 1.2e+00 | 62/62 | 0 |
| breast_cancer | gauss0.1 | pool | 0.857 ± 0.054 | 7.3e-01 | 62/62 | 0 |
| breast_cancer | gauss0.1 | uniform | 0.427 ± 0.142 | 1.5e+00 | 62/62 | 0 |
| breast_cancer | none | pool | 1.000 ± 0.000 | 7.6e-13 | 60/62 | 0 |
| breast_cancer | none | uniform | 1.000 ± 0.000 | 6.6e-14 | 52/62 | 0 |
| breast_cancer | round1 | pool | 0.718 ± 0.202 | 7.3e-01 | 11/62 | 0 |
| breast_cancer | round1 | uniform | 0.496 ± 0.168 | 9.7e-01 | 3/62 | 2 |
| digits | gated_probs | pool | 0.990 ± 0.010 | 1.1e-01 | 123/130 | 0 |
| digits | gated_probs | uniform | 0.185 ± 0.071 | 2.1e+00 | 130/130 | 0 |
| digits | gauss0.1 | pool | 0.449 ± 0.045 | 1.5e+00 | 130/130 | 0 |
| digits | gauss0.1 | uniform | 0.259 ± 0.034 | 1.7e+00 | 130/130 | 0 |
| digits | none | pool | 1.000 ± 0.001 | 8.3e-03 | 123/130 | 0 |
| digits | none | uniform | 1.000 ± 0.001 | 8.3e-03 | 120/130 | 0 |
| digits | round1 | pool | nan ± 0.000 | nan | 0/130 | 10 |
| digits | round1 | uniform | nan ± 0.000 | nan | 0/130 | 10 |
| wine | gated_probs | pool | 0.980 ± 0.032 | 9.6e-02 | 28/28 | 0 |
| wine | gated_probs | uniform | 0.844 ± 0.117 | 7.5e-01 | 28/28 | 0 |
| wine | gauss0.1 | pool | 0.720 ± 0.099 | 1.5e+00 | 28/28 | 0 |
| wine | gauss0.1 | uniform | 0.759 ± 0.129 | 8.4e-01 | 28/28 | 0 |
| wine | none | pool | 1.000 ± 0.000 | 1.8e-14 | 28/28 | 0 |
| wine | none | uniform | 1.000 ± 0.000 | 2.3e-14 | 28/28 | 0 |
| wine | round1 | pool | 0.377 ± 0.088 | 1.3e+00 | 1/28 | 7 |
| wine | round1 | uniform | 0.467 ± 0.209 | 9.5e-01 | 4/28 | 1 |
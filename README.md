# Network Threat Detection

A learning project that flags suspicious network connections with scikit-learn. It reads connection logs from a CSV file, scores each connection with a Random Forest, and lists the most suspicious ones first.

> **The sample data is synthetic.** `data/sample_logs.csv` has 1,000 generated connections, 50 of them threats with exaggerated traffic. That makes them easy to spot, so the scores below do not show how the model would perform on a real network.

## Results on the sample data

On 300 held-out connections, the Random Forest found all 15 threats with no false alarms. A perfect score mainly shows that the generated threats are too easy.

Five-fold cross-validation on the training part:

| Model | Precision | Recall |
|---|---|---|
| Random Forest | 1.000 | 1.000 |
| Logistic Regression | 0.956 | 0.943 |

Accuracy is not reported because 95% of the connections are normal: a model that never raised an alert would already score 95%.

## Run it

```bash
pip install -r requirements.txt
python detector.py train
python detector.py evaluate
python detector.py detect data/sample_logs.csv
python test_detector.py
```

`detect` accepts any CSV with these columns: `duration`, `protocol`, `service`, `flag`, `src_bytes`, `dst_bytes`, `count`, `srv_count`. Training and detection share one feature list, so the model always sees its inputs in the same order.

## Next step

Train and test on a public intrusion detection dataset, then report results on attack types the model has not seen.

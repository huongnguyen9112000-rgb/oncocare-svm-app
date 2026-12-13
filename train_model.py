"""Huấn luyện lại mô hình SVM chẩn đoán ung thư vú (WDBC) và ghi ra:
  - breast_cancer_svm.joblib : Pipeline(StandardScaler + SVC RBF)
  - metadata.json            : tên đặc trưng, ánh xạ nhãn, phiên bản
Chạy:  python train_model.py            (ghi vào thư mục hiện tại)
       python train_model.py --out out  (ghi vào thư mục khác, không đè file đang dùng)
"""
import argparse, json
from pathlib import Path

import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def main(out: Path) -> None:
    data = load_breast_cancer()
    X, y = data.data, data.target  # 0 = malignant (ác tính), 1 = benign (lành tính)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    # Đóng gói chuẩn hóa + SVC trong một Pipeline để tránh rò rỉ dữ liệu
    # và để API chỉ cần nhận đặc trưng thô.
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=10, gamma=0.01, probability=True, random_state=42)),
    ])
    model.fit(X_tr, y_tr)

    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, list(model.named_steps["svc"].classes_).index(1)]
    print(f"Accuracy            : {accuracy_score(y_te, pred):.4f}")
    print(f"Sensitivity (ác tính): {recall_score(y_te, pred, pos_label=0):.4f}")
    print(f"Specificity (lành)   : {recall_score(y_te, pred, pos_label=1):.4f}")
    print(f"ROC AUC             : {roc_auc_score(y_te, proba):.4f}")

    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "breast_cancer_svm.joblib")
    meta = {
        "model_version": "1.0.0",
        "feature_names": [str(n) for n in data.feature_names],
        "class_mapping": {"0": "malignant", "1": "benign"},
        "warning": "Decision support only. Not a substitute for clinical diagnosis.",
    }
    (out / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Đã ghi mô hình và metadata vào: {out.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".", help="thư mục đầu ra")
    main(Path(ap.parse_args().out))

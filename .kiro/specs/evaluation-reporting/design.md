# Design — Evaluation and Reporting

## Evaluation Service

```python
def run_evaluation(db, experiment_type, dataset_ids, model_name, split_method, split_ratio, params):
    exp = Experiment(experiment_type=experiment_type, model_name=model_name,
                     dataset_ids=dataset_ids, config=params,
                     status="running", split_method=split_method, split_ratio=split_ratio)
    db.add(exp); db.commit()
    
    try:
        y_true, y_pred, y_prob = _get_labeled_data(db, experiment_type, dataset_ids, split_method, split_ratio)
        
        if not y_true:
            metrics = {"message": "No labeled data available for this experiment type"}
        else:
            metrics = _compute_metrics(y_true, y_pred, y_prob)
        
        exp.status = "completed"; exp.metrics = metrics; exp.completed_at = datetime.utcnow()
    except Exception as e:
        exp.status = "failed"; exp.error_message = str(e)
    
    db.commit()
    return {"experiment_id": str(exp.id), "status": exp.status, "metrics": metrics}
```

## Metrics Computation

```python
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

def _compute_metrics(y_true, y_pred, y_prob=None):
    metrics = {
        "n_samples": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None and len(set(y_true)) > 1:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
            metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
        except Exception:
            pass
    return metrics
```

## Data Leakage Prevention

```python
def _split_by_machine(df, machine_col, test_ratio):
    machines = df[machine_col].unique()
    rng = np.random.RandomState(42)
    test_machines = set(rng.choice(machines, size=max(1, int(len(machines) * test_ratio)), replace=False))
    test_mask = df[machine_col].isin(test_machines)
    return df[~test_mask], df[test_mask]

def _split_by_time(df, ts_col, test_ratio):
    df_sorted = df.sort_values(ts_col)
    split = int(len(df_sorted) * (1 - test_ratio))
    return df_sorted.iloc[:split], df_sorted.iloc[split:]
```

## PDF Report Generation

```python
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

def _generate_pdf(data, filepath, report_type):
    doc = SimpleDocTemplate(filepath, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    
    story.append(Paragraph(f"Industrial AI Report: {report_type.upper()}", styles["Title"]))
    story.append(Paragraph(f"Generated: {data['generated_at']}", styles["Normal"]))
    story.append(Spacer(1, 12))
    
    if data.get("metrics") and isinstance(data["metrics"], dict) and "f1" in data["metrics"]:
        metrics_data = [["Metric", "Value"]] + [[k, f"{v:.4f}" if isinstance(v, float) else str(v)]
                        for k, v in data["metrics"].items() if k != "confusion_matrix"]
        table = Table(metrics_data)
        story.append(table)
    
    story.append(Paragraph("Limitations", styles["Heading2"]))
    story.append(Paragraph(data.get("limitations", "Results based on actual uploaded data."), styles["Normal"]))
    
    doc.build(story)
```

## Comparison Response Format

```json
GET /api/evaluation/compare?ids=uuid1,uuid2
{
  "experiments": [
    { "id": "uuid1", "type": "sensor_only", "model": "isolation_forest",
      "status": "completed", "metrics": { "f1": 0.82, "accuracy": 0.89 } },
    { "id": "uuid2", "type": "sensor_only", "model": "random_forest",
      "status": "completed", "metrics": { "f1": 0.91, "accuracy": 0.93 } }
  ],
  "best_by_metric": { "f1": "uuid2", "accuracy": "uuid2" }
}
```

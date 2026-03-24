from __future__ import annotations

import base64
import io
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, callback, ctx, dash_table, dcc, html
from dash.exceptions import PreventUpdate

from fraud_detection import FraudDetectionService, TRANSACTION_TYPES


SERVICE = FraudDetectionService()

FALLBACK_SAFE_EXAMPLE = {
    "step": 1,
    "type": "PAYMENT",
    "amount": 9839.64,
    "oldbalanceOrg": 170136.0,
    "newbalanceOrig": 160296.36,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
    "isFlaggedFraud": 0,
}

FALLBACK_FRAUD_EXAMPLE = {
    "step": 1,
    "type": "TRANSFER",
    "amount": 181.0,
    "oldbalanceOrg": 181.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
    "isFlaggedFraud": 0,
}


def blank_figure(message: str) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(
        template="plotly_white",
        margin=dict(l=24, r=24, t=60, b=24),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        annotations=[
            dict(
                text=message,
                showarrow=False,
                font=dict(size=16, color="#6b7280"),
                x=0.5,
                y=0.5,
                xref="paper",
                yref="paper",
            )
        ],
    )
    return figure


def metric_card(title: str, value: str, note: str) -> html.Div:
    return html.Div(
        [
            html.Div(title, className="metric-title"),
            html.Div(value, className="metric-value"),
            html.Div(note, className="metric-note"),
        ],
        className="metric-card",
    )


def risk_banner_class(risk_band: str) -> str:
    mapping = {
        "High Risk": "result-banner high",
        "Review": "result-banner medium",
        "Watch": "result-banner medium",
        "Low Risk": "result-banner low",
    }
    return mapping.get(risk_band, "result-banner")


def build_dataset_cards(bundle: dict[str, Any]) -> list[html.Div]:
    summary = bundle["dataset_summary"]
    metrics = bundle["metrics"]
    return [
        metric_card("Transactions", f"{summary['total_rows']:,}", "Rows in the PaySim dataset used by the notebook"),
        metric_card("Fraud Cases", f"{summary['fraud_count']:,}", f"{summary['fraud_rate'] * 100:.2f}% of all transactions"),
        metric_card("Training Sample", f"{summary['training_rows']:,}", "Balanced sample cached for a fast defense demo"),
        metric_card("ROC-AUC", f"{metrics['roc_auc']:.3f}", f"{metrics['classifier_name']} + anomaly score ensemble"),
        metric_card("Best F2", f"{metrics['best_f2']:.3f}", f"Decision threshold tuned to {metrics['threshold']:.3f}"),
        metric_card("Features", f"{metrics['feature_count']}", "Notebook fields plus derived fraud indicators"),
    ]


def build_type_chart(bundle: dict[str, Any]) -> go.Figure:
    summary = bundle["dataset_summary"]
    types = list(summary["type_counts"].keys())
    counts = list(summary["type_counts"].values())

    figure = go.Figure(
        go.Bar(
            x=types,
            y=counts,
            marker_color="#2563eb",
            text=[f"{count:,}" for count in counts],
            textposition="outside",
        )
    )
    figure.update_layout(
        template="plotly_white",
        title="Transaction Type Distribution",
        yaxis_title="Count",
        margin=dict(l=24, r=24, t=64, b=24),
    )
    return figure


def build_performance_chart(bundle: dict[str, Any]) -> go.Figure:
    metrics = bundle["metrics"]
    values = [metrics["roc_auc"], metrics["average_precision"], metrics["best_f2"], metrics["threshold"]]
    labels = ["ROC-AUC", "Avg Precision", "Best F2", "Threshold"]
    colors = ["#2563eb", "#0891b2", "#16a34a", "#f59e0b"]

    figure = go.Figure(go.Bar(x=labels, y=values, marker_color=colors, text=[f"{value:.3f}" for value in values], textposition="outside"))
    figure.update_layout(
        template="plotly_white",
        title="Validation Snapshot",
        yaxis_title="Score",
        yaxis=dict(range=[0, 1.05]),
        margin=dict(l=24, r=24, t=64, b=24),
    )
    return figure


def build_confusion_chart(bundle: dict[str, Any]) -> go.Figure:
    confusion = bundle["metrics"]["confusion_matrix"]
    figure = go.Figure(
        data=go.Heatmap(
            z=confusion,
            x=["Predicted Safe", "Predicted Fraud"],
            y=["Actual Safe", "Actual Fraud"],
            colorscale="Blues",
            showscale=False,
            hovertemplate="x: %{x}<br>y: %{y}<br>count: %{z}<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        title="Confusion Matrix on Held-Out Data",
        margin=dict(l=24, r=24, t=64, b=24),
    )
    annotations = []
    x_labels = ["Predicted Safe", "Predicted Fraud"]
    y_labels = ["Actual Safe", "Actual Fraud"]
    max_value = max(max(row) for row in confusion) if confusion else 0
    for row_index, y_label in enumerate(y_labels):
        for column_index, x_label in enumerate(x_labels):
            value = confusion[row_index][column_index]
            font_color = "white" if value >= max_value * 0.45 else "#0f172a"
            annotations.append(
                dict(
                    x=x_label,
                    y=y_label,
                    text=str(value),
                    showarrow=False,
                    font=dict(color=font_color, size=16),
                )
            )
    figure.update_layout(annotations=annotations)
    return figure


def build_gauge(score: float, threshold: float, risk_band: str) -> go.Figure:
    color = "#dc2626" if risk_band == "High Risk" else "#f59e0b" if risk_band in {"Review", "Watch"} else "#16a34a"
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score * 100,
            number={"suffix": "%", "font": {"size": 36}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, threshold * 70], "color": "#dcfce7"},
                    {"range": [threshold * 70, threshold * 100], "color": "#fef3c7"},
                    {"range": [threshold * 100, 100], "color": "#fee2e2"},
                ],
                "threshold": {"line": {"color": "#111827", "width": 4}, "thickness": 0.75, "value": threshold * 100},
            },
            title={"text": f"{risk_band} • Fraud Risk Score"},
        )
    )
    figure.update_layout(template="plotly_white", margin=dict(l=24, r=24, t=72, b=24))
    return figure


def build_score_breakdown(row: dict[str, Any], threshold: float) -> go.Figure:
    labels = ["Classifier", "Anomaly", "Combined", "Threshold"]
    values = [row["classifier_score"], row["anomaly_score"], row["fraud_risk_score"], threshold]
    figure = go.Figure(go.Bar(x=labels, y=values, marker_color=["#2563eb", "#0891b2", "#dc2626", "#f59e0b"], text=[f"{value:.3f}" for value in values], textposition="outside"))
    figure.update_layout(
        template="plotly_white",
        title="How the Final Score Was Built",
        yaxis=dict(range=[0, 1.05], title="Score"),
        margin=dict(l=24, r=24, t=64, b=24),
    )
    return figure


def parse_uploaded_csv(contents: str, filename: str) -> pd.DataFrame:
    if not filename.lower().endswith(".csv"):
        raise ValueError("Please upload a CSV file.")

    _, encoded = contents.split(",", 1)
    decoded = base64.b64decode(encoded)
    return pd.read_csv(io.StringIO(decoded.decode("utf-8")))


app = Dash(__name__, title="Fraud Detection Defense Demo")
server = app.server

app.layout = html.Div(
    className="page",
    children=[
        dcc.Store(id="model-ready-store", data={"ready": False}),
        dcc.Store(id="batch-results-store"),
        dcc.Interval(id="startup-loader", interval=150, n_intervals=0, max_intervals=1),
        html.Div(
            className="hero",
            children=[
                html.Div("Dashboard", className="eyebrow"),
                html.H1("Financial Fraud Detection"),
                
            ],
        ),
        html.Div(
            className="status-row",
            children=[
                html.Div(id="model-status", className="status-card"),
                html.Button("Retrain Model", id="refresh-model", n_clicks=0, className="secondary-btn"),
            ],
        ),
        html.Div(id="summary-cards", className="card-grid"),
        html.Div(
            className="chart-grid",
            children=[
                dcc.Graph(id="type-chart", figure=blank_figure("Loading dataset summary...")),
                dcc.Graph(id="performance-chart", figure=blank_figure("Loading validation metrics...")),
                dcc.Graph(id="confusion-chart", figure=blank_figure("Loading confusion matrix...")),
            ],
        ),
        html.Div(
            className="section-grid",
            children=[
                html.Div(
                    className="panel",
                    children=[
                        html.H2("Single Transaction Check"),
                        html.P("Use the notebook fields below to score one transaction at a time."),
                        html.Div(
                            className="form-grid",
                            children=[
                                html.Div([html.Label("Step"), dcc.Input(id="step-input", type="number", value=FALLBACK_SAFE_EXAMPLE["step"], min=1)]),
                                html.Div([html.Label("Type"), dcc.Dropdown(id="type-input", options=[{"label": tx, "value": tx} for tx in TRANSACTION_TYPES], value=FALLBACK_SAFE_EXAMPLE["type"], clearable=False)]),
                                html.Div([html.Label("Amount"), dcc.Input(id="amount-input", type="number", value=FALLBACK_SAFE_EXAMPLE["amount"], min=0)]),
                                html.Div([html.Label("Origin Old Balance"), dcc.Input(id="old-org-input", type="number", value=FALLBACK_SAFE_EXAMPLE["oldbalanceOrg"], min=0)]),
                                html.Div([html.Label("Origin New Balance"), dcc.Input(id="new-org-input", type="number", value=FALLBACK_SAFE_EXAMPLE["newbalanceOrig"], min=0)]),
                                html.Div([html.Label("Destination Old Balance"), dcc.Input(id="old-dest-input", type="number", value=FALLBACK_SAFE_EXAMPLE["oldbalanceDest"], min=0)]),
                                html.Div([html.Label("Destination New Balance"), dcc.Input(id="new-dest-input", type="number", value=FALLBACK_SAFE_EXAMPLE["newbalanceDest"], min=0)]),
                                html.Div([html.Label("Flagged Fraud"), dcc.Dropdown(id="flagged-input", options=[{"label": "0", "value": 0}, {"label": "1", "value": 1}], value=FALLBACK_SAFE_EXAMPLE["isFlaggedFraud"], clearable=False)]),
                            ],
                        ),
                        html.Div(
                            className="button-row",
                            children=[
                                html.Button("Load Safe Example", id="load-safe-example", n_clicks=0, className="ghost-btn"),
                                html.Button("Load Fraud Example", id="load-fraud-example", n_clicks=0, className="ghost-btn"),
                                html.Button("Analyze Transaction", id="analyze-btn", n_clicks=0, className="primary-btn"),
                            ],
                        ),
                    ],
                ),
                html.Div(
                    className="panel",
                    children=[
                        html.H2("Prediction Result"),
                        html.Div("Prepare the model to begin scoring transactions.", id="single-result-banner", className="result-banner"),
                        dcc.Graph(id="single-gauge", figure=blank_figure("Fraud score appears here after analysis.")),
                        dcc.Graph(id="score-breakdown", figure=blank_figure("Classifier and anomaly contributions appear here.")),
                        html.Ul(id="reasons-list", className="reasons-list"),
                    ],
                ),
            ],
        ),
        html.Div(
            className="panel",
            children=[
                html.H2("Batch CSV Scoring"),
                html.P(
                    "Upload a CSV with these columns: step, type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest, and optionally isFlaggedFraud."
                ),
                dcc.Upload(
                    id="upload-csv",
                    className="upload-box",
                    children=html.Div(["Drag and drop a CSV here, or ", html.Span("browse", className="upload-link")]),
                ),
                html.Div(className="button-row", children=[html.Button("Download Scored Results", id="download-results", n_clicks=0, className="secondary-btn")]),
                html.Div(id="batch-summary", className="batch-summary"),
                dash_table.DataTable(
                    id="batch-table",
                    page_size=10,
                    sort_action="native",
                    style_table={"overflowX": "auto"},
                    style_cell={"padding": "10px", "textAlign": "left", "fontFamily": "Inter, Arial, sans-serif", "fontSize": 14},
                    style_header={"backgroundColor": "#eff6ff", "fontWeight": "600"},
                ),
                dcc.Download(id="download-csv"),
            ],
        ),
    ],
)


@callback(
    Output("model-ready-store", "data"),
    Output("model-status", "children"),
    Output("summary-cards", "children"),
    Output("type-chart", "figure"),
    Output("performance-chart", "figure"),
    Output("confusion-chart", "figure"),
    Input("startup-loader", "n_intervals"),
    Input("refresh-model", "n_clicks"),
)
def bootstrap_model(_: int, refresh_clicks: int):
    force_retrain = ctx.triggered_id == "refresh-model" and refresh_clicks > 0
    try:
        bundle = SERVICE.load_or_train(force_retrain=force_retrain)
    except Exception as exc:
        message = html.Div(
            [
                html.Div("Model setup failed", className="status-title error-text"),
                html.Div(str(exc), className="status-note"),
            ]
        )
        return (
            {"ready": False},
            message,
            [],
            blank_figure("Model setup failed."),
            blank_figure("Model setup failed."),
            blank_figure("Model setup failed."),
        )

    status = html.Div(
        [
            html.Div("Model ready", className="status-title success-text"),
            html.Div(f"Dataset: {bundle['dataset_path']}", className="status-note"),
            html.Div("The model is cached locally after the first training run, so future launches are much faster.", className="status-note"),
        ]
    )
    return (
        {"ready": True},
        status,
        build_dataset_cards(bundle),
        build_type_chart(bundle),
        build_performance_chart(bundle),
        build_confusion_chart(bundle),
    )


@callback(
    Output("step-input", "value"),
    Output("type-input", "value"),
    Output("amount-input", "value"),
    Output("old-org-input", "value"),
    Output("new-org-input", "value"),
    Output("old-dest-input", "value"),
    Output("new-dest-input", "value"),
    Output("flagged-input", "value"),
    Input("load-safe-example", "n_clicks"),
    Input("load-fraud-example", "n_clicks"),
)
def load_example(safe_clicks: int, fraud_clicks: int):
    if safe_clicks == 0 and fraud_clicks == 0:
        raise PreventUpdate

    if SERVICE.bundle is not None:
        safe_example = SERVICE.bundle["examples"]["safe"]
        fraud_example = SERVICE.bundle["examples"]["fraud"]
    else:
        safe_example = FALLBACK_SAFE_EXAMPLE
        fraud_example = FALLBACK_FRAUD_EXAMPLE

    example = safe_example if ctx.triggered_id == "load-safe-example" else fraud_example
    return (
        example["step"],
        example["type"],
        example["amount"],
        example["oldbalanceOrg"],
        example["newbalanceOrig"],
        example["oldbalanceDest"],
        example["newbalanceDest"],
        example["isFlaggedFraud"],
    )


@callback(
    Output("single-result-banner", "children"),
    Output("single-result-banner", "className"),
    Output("single-gauge", "figure"),
    Output("score-breakdown", "figure"),
    Output("reasons-list", "children"),
    Input("analyze-btn", "n_clicks"),
    State("model-ready-store", "data"),
    State("step-input", "value"),
    State("type-input", "value"),
    State("amount-input", "value"),
    State("old-org-input", "value"),
    State("new-org-input", "value"),
    State("old-dest-input", "value"),
    State("new-dest-input", "value"),
    State("flagged-input", "value"),
)
def analyze_single_transaction(
    n_clicks: int,
    ready_data: dict[str, Any],
    step: Any,
    tx_type: str,
    amount: Any,
    old_org: Any,
    new_org: Any,
    old_dest: Any,
    new_dest: Any,
    flagged: Any,
):
    if n_clicks == 0:
        raise PreventUpdate

    if not ready_data or not ready_data.get("ready"):
        return (
            "Prepare the model before running predictions.",
            "result-banner",
            blank_figure("Model is not ready yet."),
            blank_figure("Model is not ready yet."),
            [html.Li("Use the status panel above to load or retrain the model.")],
        )

    transaction = pd.DataFrame(
        [
            {
                "step": step,
                "type": tx_type,
                "amount": amount,
                "oldbalanceOrg": old_org,
                "newbalanceOrig": new_org,
                "oldbalanceDest": old_dest,
                "newbalanceDest": new_dest,
                "isFlaggedFraud": flagged,
            }
        ]
    )

    try:
        scored = SERVICE.predict_records(transaction).iloc[0].to_dict()
        reasons = SERVICE.explain_prediction(transaction.iloc[0].to_dict())
    except Exception as exc:
        return (
            str(exc),
            "result-banner",
            blank_figure("Prediction failed."),
            blank_figure("Prediction failed."),
            [html.Li("Check the form values and try again.")],
        )

    threshold = SERVICE.bundle["threshold"]
    risk_band = scored["risk_band"]
    summary = f"{risk_band} • score {scored['fraud_risk_score']:.3f} • classifier {scored['classifier_score']:.3f} • anomaly {scored['anomaly_score']:.3f}"
    return (
        summary,
        risk_banner_class(risk_band),
        build_gauge(scored["fraud_risk_score"], threshold, risk_band),
        build_score_breakdown(scored, threshold),
        [html.Li(reason) for reason in reasons],
    )


@callback(
    Output("batch-summary", "children"),
    Output("batch-table", "data"),
    Output("batch-table", "columns"),
    Output("batch-results-store", "data"),
    Input("upload-csv", "contents"),
    State("upload-csv", "filename"),
    State("model-ready-store", "data"),
)
def score_batch_file(contents: str | None, filename: str | None, ready_data: dict[str, Any]):
    if contents is None:
        raise PreventUpdate

    if not ready_data or not ready_data.get("ready"):
        return "Prepare the model before uploading a CSV.", [], [], None

    try:
        uploaded = parse_uploaded_csv(contents, filename or "uploaded.csv")
        scored = SERVICE.predict_records(uploaded).sort_values("fraud_risk_score", ascending=False)
    except Exception as exc:
        return f"Upload failed: {exc}", [], [], None

    preview_columns = [
        "step",
        "type",
        "amount",
        "fraud_risk_score",
        "risk_band",
        "predicted_is_fraud",
        "classifier_score",
        "anomaly_score",
    ]
    display = scored[preview_columns].head(25).copy()
    display["amount"] = display["amount"].map(lambda value: f"{value:,.2f}")

    high_risk = int((scored["predicted_is_fraud"] == 1).sum())
    average_score = float(scored["fraud_risk_score"].mean())
    summary = html.Div(
        [
            html.Div(f"Processed {len(scored):,} transactions.", className="status-title"),
            html.Div(f"Predicted fraud/review cases: {high_risk:,}", className="status-note"),
            html.Div(f"Average fraud risk score: {average_score:.3f}", className="status-note"),
        ]
    )
    columns = [{"name": column.replace("_", " ").title(), "id": column} for column in display.columns]
    return summary, display.to_dict("records"), columns, scored.to_dict("records")


@callback(
    Output("download-csv", "data"),
    Input("download-results", "n_clicks"),
    State("batch-results-store", "data"),
    prevent_initial_call=True,
)
def download_batch_results(n_clicks: int, rows: list[dict[str, Any]] | None):
    if n_clicks == 0 or not rows:
        raise PreventUpdate

    frame = pd.DataFrame(rows)
    return dcc.send_data_frame(frame.to_csv, "fraud_scoring_results.csv", index=False)


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)

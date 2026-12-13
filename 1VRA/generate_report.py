import os
import re
import pandas as pd
import plotly.graph_objects as go

BASE_DIR = r"c:\source\KNN-from-CSV\1VRA\VRA_results"
OUTPUT_DIR = r"c:\source\KNN-from-CSV\1VRA"

# Model config: directory name -> display name
MODELS = {
    "LR": "Linear Regression",
    "LSTM": "LSTM",
    "RandomForest": "Random Forest",
    "SVM": "SVM",
    "XGboost": "XGBoost",
}

def parse_model_raw(base_dir, model_dir):
    data = []
    
    acc_pattern = re.compile(r"Accuracy:\s+([\d\.]+)")
    prec_pattern = re.compile(r"Precision \(macro\):\s+([\d\.]+)")
    rec_pattern = re.compile(r"Recall \(macro\):\s+([\d\.]+)")
    f1_pattern = re.compile(r"F1 \(macro\):\s+([\d\.]+)")
    thresh_pattern = re.compile(r"Thresholds:\s+({.*?})")
    
    kmeans_dir = os.path.join(base_dir, model_dir, "Kmeans")
    if not os.path.exists(kmeans_dir):
        print(f"Warning: {kmeans_dir} not found, skipping.")
        return pd.DataFrame()
        
    for month_folder in os.listdir(kmeans_dir):
        if not month_folder.startswith("Month_"): continue
        
        month_path = os.path.join(kmeans_dir, month_folder)
        if not os.path.isdir(month_path): continue
        
        try:
            window_size = int(month_folder.replace("Month_", ""))
        except ValueError:
            continue
        
        standard_metrics = {}
        hybrid_metrics = {}
        thresholds = "N/A"
        
        for file in os.listdir(month_path):
            if file.endswith("_classification_report.txt"):
                filepath = os.path.join(month_path, file)
                with open(filepath, 'r') as f:
                    content = f.read()
                    
                is_hybrid = file.startswith("hybrid_")
                
                acc_match = acc_pattern.search(content)
                prec_match = prec_pattern.search(content)
                rec_match = rec_pattern.search(content)
                f1_match = f1_pattern.search(content)
                
                metrics = {
                    "Accuracy": float(acc_match.group(1)) * 100.0 if acc_match else 0.0,
                    "Precision": float(prec_match.group(1)) * 100.0 if prec_match else 0.0,
                    "Recall": float(rec_match.group(1)) * 100.0 if rec_match else 0.0,
                    "F1": float(f1_match.group(1)) * 100.0 if f1_match else 0.0,
                }
                
                if is_hybrid:
                    hybrid_metrics = metrics
                else:
                    standard_metrics = metrics
                    t_match = thresh_pattern.search(content)
                    if t_match:
                        thresholds = t_match.group(1)
        
        if standard_metrics and hybrid_metrics:
            data.append({
                "Model": "Standard",
                "Window_Size": window_size,
                "Thresholds": thresholds,
                "Accuracy": standard_metrics["Accuracy"],
                "Precision": standard_metrics["Precision"],
                "Recall": standard_metrics["Recall"],
                "F1": standard_metrics["F1"],
            })
            data.append({
                "Model": "Hybrid",
                "Window_Size": window_size,
                "Thresholds": thresholds,
                "Accuracy": hybrid_metrics["Accuracy"],
                "Precision": hybrid_metrics["Precision"],
                "Recall": hybrid_metrics["Recall"],
                "F1": hybrid_metrics["F1"],
            })
                
    df = pd.DataFrame(data)
    df.sort_values(by=["Window_Size", "Model"], inplace=True)
    return df

def generate_single_metric_chart(df, model_display_name, metric_col, metric_title, output_filename):
    categories = [f"M {x}" for x in sorted(df['Window_Size'].unique())]
    df['Window_Label'] = df['Window_Size'].apply(lambda x: f"M {x}")
    
    std_df = df[df['Model'] == 'Standard'].copy()
    hybrid_df = df[df['Model'] == 'Hybrid'].copy()
    
    representative_threshold = std_df['Thresholds'].mode()[0] if not std_df['Thresholds'].empty else "N/A"
    
    fig = go.Figure()
    
    std_x = std_df['Window_Label'].tolist()
    std_y = std_df[metric_col].astype(float).tolist()
    std_text = [f"{val:.1f}%" for val in std_y]
    
    hyb_x = hybrid_df['Window_Label'].tolist()
    hyb_y = hybrid_df[metric_col].astype(float).tolist()
    hyb_text = [f"{val:.1f}%" for val in hyb_y]
    
    fig.add_trace(go.Bar(
        x=std_x,
        y=std_y,
        name=f"Standard {model_display_name}",
        orientation='v',
        marker_color="#facc15",
        text=std_text,
        textposition='outside',
        textfont=dict(color='black', size=16, family="Times New Roman, serif")
    ))
    
    fig.add_trace(go.Bar(
        x=hyb_x,
        y=hyb_y,
        name=f"Hybrid {model_display_name} (K-Means 20)",
        orientation='v',
        marker_color="#2563eb",
        text=hyb_text,
        textposition='outside',
        textfont=dict(color='black', size=16, family="Times New Roman, serif")
    ))

    fig.update_layout(
        title=dict(
            text=f"{model_display_name} Modeling: Standard vs. Hybrid ({metric_title})",
            font=dict(family="Times New Roman, serif", size=28, color="black"),
            x=0.5,
            y=0.96,
            xanchor="center"
        ),
        font=dict(family="Times New Roman, serif", size=18, color="black"),
        template="plotly_white",
        plot_bgcolor="white",
        paper_bgcolor="white",
        barmode='group',
        bargap=0.25,
        bargroupgap=0.08,
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.04,
            xanchor="center", x=0.5,
            bgcolor="white",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=18, color="black")
        ),
        margin=dict(t=120, b=240, l=100, r=60),
        width=1200, height=800,
        annotations=[
            dict(
                text="<b>Validation Method:</b> Walk-Forward Validation",
                xref="paper", yref="paper",
                x=0.5, y=-0.18,
                showarrow=False,
                font=dict(size=18, color="black"),
                xanchor="center"
            ),
            dict(
                text="<b>Y-Axis Note:</b> Values represent actual performance metrics.",
                xref="paper", yref="paper",
                x=0.5, y=-0.24,
                showarrow=False,
                font=dict(size=16, color="black"),
                xanchor="center"
            ),
            dict(
                text=f"<b>Static Thresholds Applied:</b> {representative_threshold}",
                xref="paper", yref="paper",
                x=0.5, y=-0.30,
                showarrow=False,
                font=dict(size=14, color="#333333"),
                xanchor="center"
            )
        ]
    )
    
    fig.update_xaxes(
        type='category',
        categoryorder='array',
        categoryarray=categories,
        title_text="Window Start (Months)",
        title_font=dict(size=20, color="black"),
        showline=True, linewidth=2, linecolor='black', mirror=True,
        tickfont=dict(color="black", size=18)
    )
    
    fig.update_yaxes(
        type='linear',
        title_text=f"{metric_title} (%)",
        title_font=dict(size=20, color="black"),
        showline=True, linewidth=2, linecolor='black', mirror=True,
        showgrid=True, gridwidth=1, gridcolor='#cbd5e1',
        zeroline=True, zerolinewidth=2, zerolinecolor='black',
        tickfont=dict(color="black", size=18),
        range=[0, 110]
    )

    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    html_content = f"""
    <html>
    <head>
        <title>{output_filename}</title>
        <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
        <style>
            body {{ background-color: #f8fafc; display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; padding: 20px; }}
            .graph-container {{ 
                background: white; 
                padding: 10px; 
                border-radius: 12px;
                box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
                border: 1px solid #e2e8f0;
            }}
        </style>
    </head>
    <body>
        <div class="graph-container">
            <div id="plot"></div>
            <script>
                var fig_data = {fig.to_json()};
                Plotly.newPlot('plot', fig_data.data, fig_data.layout, {{responsive: true}});
            </script>
        </div>
    </body>
    </html>
    """

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"  -> {output_path}")

if __name__ == "__main__":
    metrics = [
        ("Accuracy", "Accuracy"),
        ("Precision", "Precision"),
        ("Recall", "Recall"),
        ("F1", "F1 Score"),
    ]
    
    for model_dir, model_display in MODELS.items():
        print(f"\n=== {model_display} ===")
        df = parse_model_raw(BASE_DIR, model_dir)
        if df.empty:
            print(f"  No data found, skipping.")
            continue
        print(f"  Extracted {len(df)} records.")
        
        for metric_col, metric_title in metrics:
            filename = f"VRA_{model_dir}_{metric_col}.html"
            generate_single_metric_chart(df, model_display, metric_col, metric_title, filename)
    
    print("\nAll charts generated!")

import os
import json

BASE_DIR = r"c:\source\KNN-from-CSV\1VRA\VRA_results"
OUTPUT_FILE = r"c:\source\KNN-from-CSV\1VRA\VRA_LSTM_ConfusionMatrix.html"

WINDOW_SIZES = [1, 2, 3, 5, 8, 13, 21]

def load_confusion_matrix(base_dir, model_dir, month):
    """Load confusion matrix JSON for a given model directory and month."""
    kmeans_dir = os.path.join(base_dir, model_dir, "Kmeans", f"Month_{month}")
    if not os.path.exists(kmeans_dir):
        return None, None, None, None
    
    std_data = None
    hyb_data = None
    
    for file in os.listdir(kmeans_dir):
        if file.endswith("_confusion_matrix.json"):
            filepath = os.path.join(kmeans_dir, file)
            with open(filepath, 'r') as f:
                data = json.load(f)
            if file.startswith("hybrid_"):
                hyb_data = data
            else:
                std_data = data
    
    std_matrix = std_data["matrix"] if std_data else None
    std_labels = std_data["labels"] if std_data else None
    hyb_matrix = hyb_data["matrix"] if hyb_data else None
    hyb_labels = hyb_data["labels"] if hyb_data else None
    
    return std_matrix, std_labels, hyb_matrix, hyb_labels

def matrix_to_table_html(matrix, labels, title):
    """Generate an HTML table from a confusion matrix."""
    html = f'<h3 style="text-align:center; color:#1e293b; margin-bottom:8px;">{title}</h3>\n'
    html += '<table>\n'
    
    # Header row: empty corner + predicted labels
    html += '  <tr><th class="corner">Actual \\ Predicted</th>'
    for label in labels:
        html += f'<th class="col-header">{label}</th>'
    html += '</tr>\n'
    
    # Data rows
    for i, row_label in enumerate(labels):
        html += f'  <tr><th class="row-header">{row_label}</th>'
        row_sum = sum(matrix[i])
        for j, val in enumerate(matrix[i]):
            if i == j:
                # Diagonal = correct predictions (highlight)
                html += f'<td class="diagonal">{val:,}</td>'
            else:
                html += f'<td>{val:,}</td>'
        html += '</tr>\n'
    
    html += '</table>\n'
    return html

def matrix_to_heatmap_html(matrix, labels, title, div_id):
    """Generate a Plotly heatmap from a confusion matrix."""
    # Reverse the matrix and labels so that the heatmap reads top-to-bottom
    reversed_matrix = matrix[::-1]
    reversed_labels = labels[::-1]
    
    # Create text annotations with formatted numbers
    text_vals = [[f"{val:,}" for val in row] for row in reversed_matrix]
    
    return f"""
    <div style="text-align:center;">
        <h3 style="color:#1e293b; margin-bottom:8px;">{title}</h3>
        <div id="{div_id}" style="display:inline-block;"></div>
        <script>
            var data_{div_id} = [{{
                z: {json.dumps(reversed_matrix)},
                x: {json.dumps(labels)},
                y: {json.dumps(reversed_labels)},
                type: 'heatmap',
                colorscale: 'Blues',
                showscale: true,
                text: {json.dumps(text_vals)},
                texttemplate: '%{{text}}',
                textfont: {{size: 16, color: 'black', family: 'Times New Roman, serif'}},
                hovertemplate: 'Actual: %{{y}}<br>Predicted: %{{x}}<br>Count: %{{text}}<extra></extra>'
            }}];
            var layout_{div_id} = {{
                width: 420,
                height: 380,
                font: {{family: 'Times New Roman, serif', size: 14, color: 'black'}},
                xaxis: {{title: 'Predicted Label', side: 'bottom', tickfont: {{size: 13}}}},
                yaxis: {{title: 'Actual Label', tickfont: {{size: 13}}}},
                margin: {{t: 10, b: 80, l: 100, r: 40}},
                paper_bgcolor: 'white',
                plot_bgcolor: 'white'
            }};
            Plotly.newPlot('{div_id}', data_{div_id}, layout_{div_id}, {{responsive: true}});
        </script>
    </div>
    """

def generate_html(base_dir, output_file):
    html = f"""
    <html>
    <head>
        <title>LSTM Confusion Matrices</title>
        <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
        <style>
            body {{
                background-color: #f8fafc;
                font-family: 'Times New Roman', serif;
                margin: 0;
                padding: 30px;
                color: #1e293b;
            }}
            h1 {{
                text-align: center;
                font-size: 32px;
                color: #0f172a;
                margin-bottom: 10px;
            }}
            .subtitle {{
                text-align: center;
                font-size: 18px;
                color: #475569;
                margin-bottom: 40px;
            }}
            .month-section {{
                background: white;
                margin: 30px auto;
                padding: 30px;
                max-width: 1300px;
                border-radius: 12px;
                box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
                border: 1px solid #e2e8f0;
                page-break-inside: avoid;
            }}
            .month-title {{
                text-align: center;
                font-size: 24px;
                color: #1e40af;
                margin-bottom: 20px;
                border-bottom: 2px solid #e2e8f0;
                padding-bottom: 10px;
            }}
            .side-by-side {{
                display: flex;
                justify-content: space-around;
                align-items: flex-start;
                flex-wrap: wrap;
                gap: 30px;
            }}
            .matrix-block {{
                flex: 1;
                min-width: 400px;
                max-width: 500px;
            }}
            table {{
                border-collapse: collapse;
                margin: 0 auto 20px auto;
                font-size: 15px;
            }}
            th, td {{
                border: 1px solid #cbd5e1;
                padding: 10px 16px;
                text-align: center;
            }}
            th.corner {{
                background-color: #f1f5f9;
                color: #334155;
                font-weight: bold;
                text-align: left;
            }}
            th.col-header {{
                background-color: #1e40af;
                color: white;
                font-weight: bold;
            }}
            th.row-header {{
                background-color: #dbeafe;
                color: #1e3a8a;
                font-weight: bold;
                text-align: left;
            }}
            td {{
                background-color: #ffffff;
                color: #1e293b;
            }}
            td.diagonal {{
                background-color: #fef9c3;
                font-weight: bold;
                color: #92400e;
            }}
            .section-label {{
                text-align: center;
                font-size: 20px;
                font-weight: bold;
                color: #334155;
                margin: 30px 0 15px 0;
            }}
        </style>
    </head>
    <body>
        <h1>LSTM Confusion Matrix Analysis</h1>
        <p class="subtitle">
            Standard LSTM vs. Hybrid K-Means (20 Clusters) + LSTM &nbsp;|&nbsp; 
            Validation: Walk-Forward &nbsp;|&nbsp;
            Window Sizes: {', '.join([str(w) for w in WINDOW_SIZES])} Months
        </p>
    """
    
    for month in WINDOW_SIZES:
        std_matrix, std_labels, hyb_matrix, hyb_labels = load_confusion_matrix(base_dir, "LSTM", month)
        
        if std_matrix is None and hyb_matrix is None:
            continue
        
        html += f'<div class="month-section">\n'
        html += f'<div class="month-title">Window Size: {month} Month{"s" if month > 1 else ""}</div>\n'
        
        # ---- TABLE FORMAT ----
        html += '<div class="section-label">Table Format</div>\n'
        html += '<div class="side-by-side">\n'
        
        if std_matrix and std_labels:
            html += '<div class="matrix-block">\n'
            html += matrix_to_table_html(std_matrix, std_labels, "Standard LSTM")
            html += '</div>\n'
        
        if hyb_matrix and hyb_labels:
            html += '<div class="matrix-block">\n'
            html += matrix_to_table_html(hyb_matrix, hyb_labels, "Hybrid LSTM (K-Means 20)")
            html += '</div>\n'
        
        html += '</div>\n' # close side-by-side tables
        
        # ---- HEATMAP FORMAT ----
        html += '<div class="section-label">Heatmap Format</div>\n'
        html += '<div class="side-by-side">\n'
        
        if std_matrix and std_labels:
            html += '<div class="matrix-block">\n'
            div_id = f"std_heatmap_m{month}"
            html += matrix_to_heatmap_html(std_matrix, std_labels, "Standard LSTM", div_id)
            html += '</div>\n'
        
        if hyb_matrix and hyb_labels:
            html += '<div class="matrix-block">\n'
            div_id = f"hyb_heatmap_m{month}"
            html += matrix_to_heatmap_html(hyb_matrix, hyb_labels, "Hybrid LSTM (K-Means 20)", div_id)
            html += '</div>\n'
        
        html += '</div>\n' # close side-by-side heatmaps
        html += '</div>\n' # close month-section
    
    html += """
    </body>
    </html>
    """
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Confusion matrix report saved to {output_file}")

if __name__ == "__main__":
    print("Generating LSTM confusion matrix visualizations...")
    generate_html(BASE_DIR, OUTPUT_FILE)
    print("Done!")

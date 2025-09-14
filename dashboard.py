import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objs as go
import joblib

# -----------------------------------------------------------
# 1. Load the Trained Model Pipeline
# -----------------------------------------------------------

try:
    pipeline = joblib.load('sentiment_pipeline.joblib')
    print("Trained model loaded successfully!")
except FileNotFoundError:
    print("Error: The trained model 'sentiment_pipeline.joblib' was not found.")
    print("Please run model.py first to train and save the model.")
    exit()

# -----------------------------------------------------------
# 2. Dash App Initialization and Layout
# -----------------------------------------------------------

app = dash.Dash(__name__)

# Define the layout of the dashboard
app.layout = html.Div(style={'font-family': 'Arial, sans-serif', 'padding': '20px', 'max-width': '800px', 'margin': 'auto', 'background-color': '#f8f9fa'}, children=[
    html.H1("Social Media Sentiment Analyzer", style={'text-align': 'center', 'color': '#333'}),
    html.P("Enter a sentence to analyze its sentiment:", style={'font-size': '16px', 'color': '#555'}),
    
    # Text input area
    dcc.Textarea(
        id='text-input',
        placeholder='e.g., "This project is so amazing, I really enjoyed working on it!"',
        style={'width': '100%', 'height': 150, 'font-size': '16px', 'border': '1px solid #ddd', 'border-radius': '5px', 'padding': '10px'}
    ),
    
    # Button to trigger analysis
    html.Button('Analyze', id='analyze-button', n_clicks=0, style={'margin-top': '10px', 'padding': '10px 20px', 'font-size': '16px', 'cursor': 'pointer', 'background-color': '#007bff', 'color': 'white', 'border': 'none', 'border-radius': '5px'}),
    
    # Output area for sentiment
    html.Div(id='sentiment-output', style={'margin-top': '20px', 'padding': '10px', 'border-left': '4px solid #007bff', 'background-color': '#e9ecef', 'font-size': '20px', 'border-radius': '5px'}),
    
    # Placeholder for the sentiment score bar chart
    dcc.Graph(id='sentiment-bar-chart', style={'margin-top': '30px'})
])

# -----------------------------------------------------------
# 3. Callback for Interactivity
# -----------------------------------------------------------

@app.callback(
    [Output('sentiment-output', 'children'),
     Output('sentiment-bar-chart', 'figure')],
    [Input('analyze-button', 'n_clicks')],
    [dash.dependencies.State('text-input', 'value')]
)
def update_output(n_clicks, input_value):
    # Check if the button was clicked and there is text to analyze
    if n_clicks > 0 and input_value:
        # Get the predicted class (positive, negative, or neutral)
        prediction = pipeline.predict([input_value])[0]
        
        # Get the prediction probabilities for the bar chart
        probabilities = pipeline.predict_proba([input_value])[0]
        class_labels = pipeline.classes_
        
        # Create a bar chart showing the probabilities
        # Sort the probabilities and labels to ensure a consistent color mapping
        sorted_labels_probs = sorted(zip(class_labels, probabilities), key=lambda x: x[0])
        sorted_labels = [label for label, prob in sorted_labels_probs]
        sorted_probs = [prob for label, prob in sorted_labels_probs]
        
        fig = go.Figure(data=[
            go.Bar(
                x=sorted_labels,
                y=sorted_probs,
                marker_color=['blue' if label == 'neutral' else 'green' if label == 'positive' else 'red' for label in sorted_labels]
            )
        ])
        
        fig.update_layout(
            title_text='Sentiment Probabilities',
            xaxis_title='Sentiment',
            yaxis_title='Probability',
            yaxis_range=[0, 1]
        )
        
        return f'The predicted sentiment is: {prediction.upper()}', fig
    
    # Return default values if the button hasn't been clicked or input is empty
    return 'Enter text and click "Analyze" to see the sentiment.', {}

# -----------------------------------------------------------
# 4. Run the Dash App
# -----------------------------------------------------------

if __name__ == '__main__':
    app.run(debug=True)


from flask import Flask, render_template, request, jsonify, session
from flask_session import Session
import json
import uuid
import time
import os
import typing as t
import hashlib
from functools import lru_cache
from dotenv import load_dotenv
from openai import OpenAI
from openai._exceptions import APIStatusError
from openai._models import FinalRequestOptions
from openai._types import Omit
from openai._utils import is_given

# Load environment variables from .env file if it exists
load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', os.urandom(24).hex())  # Used for session encryption
app.config["SESSION_TYPE"] = "filesystem"
app.config["SESSION_PERMANENT"] = False
Session(app)

# Create a cache for storing previous questions and answers
# Structure: {cache_key: {"question": str, "response": str, "timestamp": float}}
QUESTION_CACHE = {}
MAX_CACHE_SIZE = 100  # Maximum number of items to store in cache
CACHE_EXPIRY = 24 * 60 * 60  # Cache expiry time in seconds (24 hours)

def get_cache_key(question, api_url):
    """Generate a unique cache key based on the question and API URL"""
    # Create a hash of the question and API URL to use as cache key
    key_string = f"{question.lower().strip()}:{api_url}"
    return hashlib.md5(key_string.encode()).hexdigest()

def get_from_cache(question, api_url):
    """Try to get a cached response for a question"""
    cache_key = get_cache_key(question, api_url)
    
    if cache_key in QUESTION_CACHE:
        cache_entry = QUESTION_CACHE[cache_key]
        current_time = time.time()
        
        # Check if the cache entry is still valid
        if current_time - cache_entry['timestamp'] < CACHE_EXPIRY:
            return cache_entry['response']
        else:
            # Remove expired cache entry
            del QUESTION_CACHE[cache_key]
    
    return None

def add_to_cache(question, api_url, response):
    """Add a question and its response to the cache"""
    cache_key = get_cache_key(question, api_url)
    
    # Ensure cache doesn't grow too large by removing oldest entries
    if len(QUESTION_CACHE) >= MAX_CACHE_SIZE:
        oldest_key = min(QUESTION_CACHE, key=lambda k: QUESTION_CACHE[k]['timestamp'])
        del QUESTION_CACHE[oldest_key]
    
    QUESTION_CACHE[cache_key] = {
        'question': question,
        'response': response,
        'timestamp': time.time()
    }

# Custom OpenAI client class for Fabric Data Agent
class FabricOpenAI(OpenAI):
    def __init__(
        self,
        api_key: str,
        base_url: str,
        api_version: str = "2024-05-01-preview",
        **kwargs: t.Any,
    ) -> None:
        self.api_version = api_version
        default_query = kwargs.pop("default_query", {})
        default_query["api-version"] = self.api_version
        
        super().__init__(
            api_key="",  # API key is not used in the traditional sense
            base_url=base_url,
            default_query=default_query,
            **kwargs,
        )
        self.user_api_key = api_key  # Store the user's API key

    def _prepare_options(self, options: FinalRequestOptions) -> None:
        headers: dict[str, str | Omit] = (
            {**options.headers} if is_given(options.headers) else {}
        )
        options.headers = headers
        
        # Set the authorization header with the user's API key
        headers["Authorization"] = f"Bearer {self.user_api_key}"
        
        if "Accept" not in headers:
            headers["Accept"] = "application/json"
            
        if "ActivityId" not in headers:
            correlation_id = str(uuid.uuid4())
            headers["ActivityId"] = correlation_id
            
        return super()._prepare_options(options)

@app.route('/')
def index():
    """Render the main page"""
    # Retrieve API URL from session if available
    api_url = session.get('api_url', 'https://api.fabric.microsoft.com/v1/workspaces/2a14e78e-2fa4-4d92-a56d-e46e105273fa/aiskills/b77425a0-4075-4d7b-8799-e963a66348ce/aiassistant/openai')
    return render_template('index.html', api_url=api_url)

@app.route('/api/ask', methods=['POST'])
def ask_agent():
    """Process a question for the Fabric Data Agent"""
    data = request.json
    question = data.get('question')
    api_url = data.get('apiUrl')
    api_key = data.get('apiKey')
    
    if not question or not api_url or not api_key:
        return jsonify({"error": "Missing required parameters"}), 400
    
    # Store API URL in session for convenience
    session['api_url'] = api_url
    
    # Check cache for existing answer
    cached_response = get_from_cache(question, api_url)
    if cached_response:
        return jsonify({"response": cached_response, "cached": True})
    
    try:
        # Create Fabric OpenAI client
        fabric_client = FabricOpenAI(
            api_key=api_key,
            base_url=api_url
        )
        
        # Create assistant
        assistant = fabric_client.beta.assistants.create(model="not used")
        
        # Create thread
        thread = fabric_client.beta.threads.create()
        
        # Create message on thread
        fabric_client.beta.threads.messages.create(
            thread_id=thread.id,
            role="user",
            content=question
        )
        
        # Create run
        run = fabric_client.beta.threads.runs.create(
            thread_id=thread.id,
            assistant_id=assistant.id
        )
        
        # Wait for run to complete
        max_attempts = 30  # Timeout after 30 attempts
        attempts = 0
        
        while run.status in ["queued", "in_progress"] and attempts < max_attempts:
            time.sleep(1)
            attempts += 1
            run = fabric_client.beta.threads.runs.retrieve(
                thread_id=thread.id,
                run_id=run.id
            )
        
        if run.status != "completed":
            error_msg = f"Run failed with status: {run.status}"
            return jsonify({"error": error_msg}), 500
        
        # Get messages
        response = fabric_client.beta.threads.messages.list(
            thread_id=thread.id,
            order="asc"
        )
        
        # Extract response text from assistant messages
        assistant_messages = [msg for msg in response.data if msg.role == "assistant"]
        
        if not assistant_messages:
            response_text = "No response from the data agent."
        else:
            latest_message = assistant_messages[-1]
            response_text = latest_message.content[0].text.value
            
            # Check if this is a visualization request
            if "visualization" in question.lower() or "chart" in question.lower() or "graph" in question.lower() or "plot" in question.lower():
                response_text = process_visualization_request(question, response_text)
                
            # Add response to cache
            add_to_cache(question, api_url, response_text)
        
        # Clean up by deleting thread
        fabric_client.beta.threads.delete(thread_id=thread.id)
        
        return jsonify({"response": response_text})
        
    except APIStatusError as e:
        # Handle OpenAI API errors with better details
        error_message = f"API Error ({e.status_code}): {e.message}"
        return jsonify({"error": error_message}), 500
        
    except Exception as e:
        # Handle any other exceptions
        return jsonify({"error": f"Error: {str(e)}"}), 500

def process_visualization_request(question, response_text):
    """Process a visualization request and format the response to include chart data"""
    try:
        # Check if the response already contains structured data that can be visualized
        if '```json' in response_text.lower() or '```' in response_text:
            # If it already has code blocks, we'll assume the Data Agent provided visualization data
            return response_text
        
        # For tabular data in the response, try to extract and format as a chart
        if '|' in response_text and '-|' in response_text:  # Simple check for markdown tables
            try:
                # Extract the table data from markdown
                lines = response_text.strip().split('\n')
                table_start = None
                table_end = None
                
                for i, line in enumerate(lines):
                    if line.startswith('|') and table_start is None:
                        table_start = i
                    elif table_start is not None and not line.startswith('|') and table_end is None:
                        table_end = i
                        break
                
                if table_end is None and table_start is not None:
                    table_end = len(lines)
                
                if table_start is not None:
                    # Extract header and data rows
                    header_line = lines[table_start].strip()
                    headers = [h.strip() for h in header_line.strip('|').split('|')]
                    
                    data_rows = []
                    for i in range(table_start + 2, table_end):  # +2 to skip header and separator
                        row_data = [cell.strip() for cell in lines[i].strip('|').split('|')]
                        data_rows.append(row_data)
                    
                    # Try to convert numeric values
                    numeric_data = []
                    for row in data_rows:
                        numeric_row = []
                        for cell in row:
                            try:
                                numeric_row.append(float(cell))
                            except ValueError:
                                numeric_row.append(cell)
                        numeric_data.append(numeric_row)
                    
                    # Generate chart configuration
                    chart_config = {
                        "type": "bar",  # Default chart type
                        "title": "Data Visualization",
                        "labels": [row[0] for row in numeric_data],  # Assume first column is labels
                        "datasets": []
                    }
                    
                    # Create datasets for each column after the first one
                    for i in range(1, len(headers)):
                        dataset = {
                            "label": headers[i],
                            "data": [row[i] if i < len(row) else 0 for row in numeric_data],
                            "backgroundColor": f"rgba({50 + i * 50}, {100 + i * 30}, 235, 0.7)"
                        }
                        chart_config["datasets"].append(dataset)
                    
                    # Add the chart configuration as a special code block
                    chart_json = json.dumps(chart_config, indent=2)
                    chart_block = f"\n\n```chart\n{chart_json}\n```\n\n"
                    
                    # Add the chart block to the response
                    return response_text + "\n\n" + "I've created a visualization based on the data:" + chart_block
            except Exception as e:
                # If there's an error parsing the table, just return the original response
                print(f"Error processing table visualization: {str(e)}")
                return response_text
        
        # If no table data found, check if there are numbers that can be visualized
        import re
        number_pattern = r'\b\d+(\.\d+)?\b'
        numbers = re.findall(number_pattern, response_text)
        
        if len(numbers) >= 3:  # Only create visualization if we have enough data points
            # Create a simple bar chart with the extracted numbers
            values = [float(n) for n in numbers[:10]]  # Limit to 10 data points
            labels = [f"Data {i+1}" for i in range(len(values))]
            
            chart_config = {
                "type": "bar",
                "title": "Numerical Data Visualization",
                "labels": labels,
                "datasets": [
                    {
                        "label": "Values",
                        "data": values,
                        "backgroundColor": "rgba(54, 162, 235, 0.7)"
                    }
                ]
            }
            
            chart_json = json.dumps(chart_config, indent=2)
            chart_block = f"\n\n```chart\n{chart_json}\n```\n\n"
            
            return response_text + "\n\n" + "I've created a visualization of the numerical data:" + chart_block
    
    except Exception as e:
        print(f"Error in visualization processing: {str(e)}")
        return response_text
    
    # If no visualizable data is found
    return response_text

@app.errorhandler(404)
def not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(500)
def server_error(e):
    return render_template('500.html'), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)

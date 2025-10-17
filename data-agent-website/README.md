# Fabric Data Agent Interface - Flask Application

This is a Flask web application that allows you to interact with your published Microsoft Fabric Data Agent.

## Features

- Connect to your published Fabric Data Agent
- Send questions and receive responses
- Simple and intuitive chat interface
- Server-side processing of API requests
- Session management for API URL persistence
- Client-side storage for API key convenience
- **Automatic visualizations** - Charts and graphs for data responses
- **Question caching** - Fast responses for previously asked questions

## Prerequisites

- Python 3.7 or higher
- A published Microsoft Fabric Data Agent with an API URL
- An authentication token (API Key) with appropriate permissions to access the Data Agent

## Installation

1. Ensure you have Python installed on your system

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

## How to Run the Flask Application

1. Open a terminal/command prompt in the project directory

2. Run the Flask application:
   ```
   python app.py
   ```

3. Open your web browser and navigate to:
   ```
   http://localhost:5000
   ```

## Environment Variables (Optional)

You can create a `.env` file in the project directory with the following variables:

```
SECRET_KEY=your_random_secret_key
```

If not provided, a random secret key will be generated on startup.

## API Key for Fabric Data Agent

To obtain an API key for the Microsoft Fabric Data Agent:

1. **Generate an Azure Active Directory (AAD) token**:
   - Register an app in the Azure portal (Azure Active Directory section)
   - Grant appropriate permissions to your app
   - Generate a client secret or use certificate-based authentication

2. **For testing purposes**, you can obtain a token via:
   - Azure portal: Go to Azure Active Directory → App registrations → Your app → Certificates & secrets
   - Azure CLI: `az account get-access-token --resource https://api.fabric.microsoft.com`
   - PowerShell: Use the `Get-AzAccessToken` cmdlet

## Usage Instructions

1. Enter your Fabric Data Agent's published API URL in the "Data Agent API URL" field
   - The default is set to the URL you provided: `https://api.fabric.microsoft.com/v1/workspaces/2a14e78e-2fa4-4d92-a56d-e46e105273fa/aiskills/b77425a0-4075-4d7b-8799-e963a66348ce/aiassistant/openai`

2. Enter your API Key/Bearer Token in the provided field
   - This should be an authentication token with permission to access the Data Agent
   - For convenience, the key is saved in your browser's local storage

3. Type your question in the chat box and press "Send" or hit Enter to submit

4. The Data Agent will process your question and display the response in the chat interface

### Visualization Feature

The application can automatically create visualizations from data in responses:

- **Request a visualization**: Include keywords like "visualization", "chart", "graph", or "plot" in your question to trigger automatic visualization processing

- **Table data**: The system can detect Markdown tables in responses and convert them to interactive charts

- **Numerical data**: When multiple numbers are detected in a response, the system can generate a simple bar chart

- **Visualization types**: Currently supports bar charts with automatic color generation

- **Example queries**:
  - "Show me a visualization of sales data by quarter"
  - "Create a chart of product performance"
  - "Plot the temperature trends for the last month"

### Caching System

The application includes a question caching system for improved performance:

- **Cached responses**: Previously asked questions are stored and retrieved instantly without sending new API requests

- **Cache duration**: Responses are cached for 24 hours by default

- **Cache size**: The system stores up to 100 most recent questions and answers

- **Cache key**: Questions are cached based on both the question text and the API URL

- **Visual indicator**: Cached responses are marked as such in the interface

## Security Notes

- Your API URL is stored in the Flask session (server-side)
- Your API Key is stored in your browser's localStorage (client-side)
- For production use, consider implementing a more secure authentication method
- The Flask app includes CSRF protection and secure session handling

## Troubleshooting

If you encounter errors:

1. Verify that your Data Agent API URL is correct
2. Ensure your API Key/Bearer Token is valid and has not expired
3. Check the browser console (F12) for any JavaScript errors
4. Check the Flask server logs for any backend errors
5. Make sure your Fabric Data Agent is published and accessible

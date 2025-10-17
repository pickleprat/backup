document.addEventListener('DOMContentLoaded', () => {
    const apiUrlInput = document.getElementById('apiUrl');
    const apiKeyInput = document.getElementById('apiKey');
    const userInput = document.getElementById('userInput');
    const sendButton = document.getElementById('sendButton');
    const chatMessages = document.getElementById('chatMessages');
    const loadingIndicator = document.getElementById('loading');

    // Check for saved API Key in localStorage (for convenience)
    if (localStorage.getItem('fabricApiKey')) {
        apiKeyInput.value = localStorage.getItem('fabricApiKey');
    }

    // Add event listeners
    sendButton.addEventListener('click', sendMessage);
    userInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    // Function to send message to Fabric Data Agent
    async function sendMessage() {
        const question = userInput.value.trim();
        const apiUrl = apiUrlInput.value.trim();
        const apiKey = apiKeyInput.value.trim();

        // Save API Key to localStorage for convenience
        localStorage.setItem('fabricApiKey', apiKey);

        if (!question) {
            showError('Please enter a question');
            return;
        }

        if (!apiUrl) {
            showError('Please provide the Data Agent API URL');
            return;
        }

        if (!apiKey) {
            showError('Please provide your API Key');
            return;
        }

        // Add user message to chat
        addMessageToChat('user', question);
        userInput.value = '';

        // Show loading indicator
        loadingIndicator.style.display = 'block';

        try {
            // Call the Flask API endpoint that handles the Fabric Data Agent interaction
            const response = await fetch('/api/ask', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    question: question,
                    apiUrl: apiUrl,
                    apiKey: apiKey
                })
            });

            const data = await response.json();
            
            // Hide loading indicator
            loadingIndicator.style.display = 'none';
            
            if (data.error) {
                // Add error message to chat
                addMessageToChat('agent', `Error: ${data.error}`);
            } else {
                // Add agent response to chat
                addMessageToChat('agent', data.response);
            }
        } catch (error) {
            // Hide loading indicator
            loadingIndicator.style.display = 'none';
            
            // Add error message to chat
            addMessageToChat('agent', `Error: ${error.message}`);
            console.error('API Error:', error);
        }
    }

    // Function to add a message to the chat
    function addMessageToChat(role, content) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `${role}-message message`;
        
        // Format the content based on the role
        if (role === 'agent') {
            // Check for chart specifications in the content
            const chartData = extractChartData(content);
            
            if (chartData) {
                // If chart data was found, handle it separately
                content = content.replace(chartData.fullMatch, '');
                
                // Use marked.js to parse the remaining Markdown content
                marked.setOptions({
                    breaks: true,
                    gfm: true,
                    headerIds: false,
                    sanitize: false,
                });
                
                // Parse Markdown to HTML for the text content
                const parsedContent = marked.parse(content);
                messageDiv.innerHTML = parsedContent;
                
                // Create a canvas for the chart
                const chartContainer = document.createElement('div');
                chartContainer.className = 'chart-container';
                const canvas = document.createElement('canvas');
                const chartId = 'chart-' + Date.now();
                canvas.id = chartId;
                chartContainer.appendChild(canvas);
                messageDiv.appendChild(chartContainer);
                
                // Render the chart after the message is added to the DOM
                setTimeout(() => renderChart(chartId, chartData.data), 100);
            } else {
                // No chart data found, just render the Markdown
                marked.setOptions({
                    breaks: true,
                    gfm: true,
                    headerIds: false,
                    sanitize: false,
                });
                
                // Parse Markdown to HTML
                const parsedContent = marked.parse(content);
                messageDiv.innerHTML = parsedContent;
            }
        } else {
            // For user messages, just escape HTML and preserve line breaks
            const escapedContent = content
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;')
                .replace(/"/g, '&quot;')
                .replace(/'/g, '&#039;')
                .replace(/\n/g, '<br>');
            
            messageDiv.innerHTML = escapedContent;
        }
        
        chatMessages.appendChild(messageDiv);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }
    
    // Function to extract chart data from content
    function extractChartData(content) {
        // Look for JSON chart specification between special delimiters
        const chartPattern = /```chart\s*([\s\S]*?)```/;
        const match = content.match(chartPattern);
        
        if (match) {
            try {
                const chartJson = match[1].trim();
                const chartData = JSON.parse(chartJson);
                return {
                    fullMatch: match[0],
                    data: chartData
                };
            } catch (e) {
                console.error('Error parsing chart data:', e);
                return null;
            }
        }
        return null;
    }
    
    // Function to render a chart
    function renderChart(chartId, chartData) {
        const ctx = document.getElementById(chartId).getContext('2d');
        
        // Default chart configuration
        const defaultConfig = {
            type: chartData.type || 'bar',
            data: {
                labels: chartData.labels || [],
                datasets: chartData.datasets || []
            },
            options: chartData.options || {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'top',
                    },
                    title: {
                        display: true,
                        text: chartData.title || 'Chart'
                    }
                }
            }
        };
        
        // Create the chart
        new Chart(ctx, defaultConfig);
    }

    // Function to show error messages
    function showError(message) {
        const errorDiv = document.createElement('div');
        errorDiv.className = 'error-message';
        errorDiv.textContent = message;
        
        // Check if there's already an error message
        const existingError = document.querySelector('.error-message');
        if (existingError) {
            existingError.remove();
        }
        
        // Add the error message after the last form group
        document.querySelector('.interaction-section').insertAdjacentElement('afterbegin', errorDiv);
        
        // Remove the error after 5 seconds
        setTimeout(() => {
            if (errorDiv.parentNode) {
                errorDiv.remove();
            }
        }, 5000);
    }
});

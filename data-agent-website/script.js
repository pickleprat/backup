document.addEventListener('DOMContentLoaded', () => {
    const apiUrlInput = document.getElementById('apiUrl');
    const apiKeyInput = document.getElementById('apiKey');
    const userInput = document.getElementById('userInput');
    const sendButton = document.getElementById('sendButton');
    const chatMessages = document.getElementById('chatMessages');

    // Check for saved API URL and Key in localStorage
    if (localStorage.getItem('fabricApiUrl')) {
        apiUrlInput.value = localStorage.getItem('fabricApiUrl');
    }
    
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

        // Save API URL and Key to localStorage
        localStorage.setItem('fabricApiUrl', apiUrl);
        localStorage.setItem('fabricApiKey', apiKey);

        if (!question || !apiUrl || !apiKey) {
            showError('Please provide a question, API URL, and API Key');
            return;
        }

        // Add user message to chat
        addMessageToChat('user', question);
        userInput.value = '';

        // Add loading indicator
        const loadingDiv = document.createElement('div');
        loadingDiv.className = 'agent-message message';
        loadingDiv.innerHTML = '<span class="loading"></span> Processing...';
        chatMessages.appendChild(loadingDiv);
        chatMessages.scrollTop = chatMessages.scrollHeight;

        try {
            // Create OpenAI-compatible API call
            const response = await callFabricDataAgent(apiUrl, apiKey, question);
            
            // Remove loading indicator
            chatMessages.removeChild(loadingDiv);
            
            // Add agent response to chat
            addMessageToChat('agent', response);
        } catch (error) {
            // Remove loading indicator
            chatMessages.removeChild(loadingDiv);
            
            // Add error message to chat
            addMessageToChat('agent', `Error: ${error.message}`);
            console.error('API Error:', error);
        }
    }

    // Function to call the Fabric Data Agent API
    async function callFabricDataAgent(apiUrl, apiKey, question) {
        try {
            // Create a thread
            const threadResponse = await fetch(`${apiUrl}/threads`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Authorization': `Bearer ${apiKey}`
                },
                body: JSON.stringify({})
            });
            
            if (!threadResponse.ok) {
                throw new Error(`Failed to create thread: ${threadResponse.status}`);
            }
            
            const threadData = await threadResponse.json();
            const threadId = threadData.id;
            
            // Create a message on the thread
            const messageResponse = await fetch(`${apiUrl}/threads/${threadId}/messages`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Authorization': `Bearer ${apiKey}`
                },
                body: JSON.stringify({
                    role: 'user',
                    content: question
                })
            });
            
            if (!messageResponse.ok) {
                throw new Error(`Failed to create message: ${messageResponse.status}`);
            }
            
            // Create an assistant (this is required for the API call format)
            const assistantResponse = await fetch(`${apiUrl}/assistants`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Authorization': `Bearer ${apiKey}`
                },
                body: JSON.stringify({
                    model: 'not used'
                })
            });
            
            if (!assistantResponse.ok) {
                throw new Error(`Failed to create assistant: ${assistantResponse.status}`);
            }
            
            const assistantData = await assistantResponse.json();
            const assistantId = assistantData.id;
            
            // Create a run
            const runResponse = await fetch(`${apiUrl}/threads/${threadId}/runs`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Authorization': `Bearer ${apiKey}`
                },
                body: JSON.stringify({
                    assistant_id: assistantId
                })
            });
            
            if (!runResponse.ok) {
                throw new Error(`Failed to create run: ${runResponse.status}`);
            }
            
            const runData = await runResponse.json();
            const runId = runData.id;
            
            // Poll for run completion
            let runStatus = 'queued';
            while (runStatus === 'queued' || runStatus === 'in_progress') {
                await new Promise(resolve => setTimeout(resolve, 1000)); // Wait for 1 second
                
                const runStatusResponse = await fetch(`${apiUrl}/threads/${threadId}/runs/${runId}`, {
                    method: 'GET',
                    headers: {
                        'Authorization': `Bearer ${apiKey}`
                    }
                });
                
                if (!runStatusResponse.ok) {
                    throw new Error(`Failed to get run status: ${runStatusResponse.status}`);
                }
                
                const runStatusData = await runStatusResponse.json();
                runStatus = runStatusData.status;
            }
            
            if (runStatus !== 'completed') {
                throw new Error(`Run failed with status: ${runStatus}`);
            }
            
            // Get the messages
            const messagesResponse = await fetch(`${apiUrl}/threads/${threadId}/messages?order=asc`, {
                method: 'GET',
                headers: {
                    'Authorization': `Bearer ${apiKey}`
                }
            });
            
            if (!messagesResponse.ok) {
                throw new Error(`Failed to get messages: ${messagesResponse.status}`);
            }
            
            const messagesData = await messagesResponse.json();
            
            // Extract the assistant's response
            const assistantMessages = messagesData.data.filter(msg => msg.role === 'assistant');
            if (assistantMessages.length === 0) {
                return 'No response from the data agent.';
            }
            
            // Get the most recent assistant message
            const latestMessage = assistantMessages[assistantMessages.length - 1];
            const responseText = latestMessage.content[0].text.value;
            
            // Clean up by deleting the thread
            await fetch(`${apiUrl}/threads/${threadId}`, {
                method: 'DELETE',
                headers: {
                    'Authorization': `Bearer ${apiKey}`
                }
            });
            
            return responseText;
        } catch (error) {
            console.error('Error calling Fabric Data Agent:', error);
            throw new Error(`Failed to get response: ${error.message}`);
        }
    }

    // Function to add a message to the chat
    function addMessageToChat(role, content) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `${role}-message message`;
        
        // Format the content with markdown-like syntax
        const formattedContent = content
            .replace(/```([\s\S]*?)```/g, '<pre>$1</pre>')  // Code blocks
            .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')  // Bold
            .replace(/\*(.*?)\*/g, '<em>$1</em>');  // Italic
        
        messageDiv.innerHTML = formattedContent;
        chatMessages.appendChild(messageDiv);
        chatMessages.scrollTop = chatMessages.scrollHeight;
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

document.getElementById('analyzeBtn').addEventListener('click', async () => {
    const inputText = document.getElementById('input').value.trim();

    // Clear previous results
    document.getElementById('sentiment').innerText = '';
    document.getElementById('sarcasm').innerText = '';

    // Validate input
    if (inputText === '') {
        alert('Please enter a review to analyze.');
        return; // Exit the function if the input is invalid
    }

    try {
        const response = await fetch('/api/analyze', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ review: inputText })
        });

        const result = await response.json();

        // Display results
        document.getElementById('sentiment').innerText = `Sentiment: ${result.sentiment}`;
        document.getElementById('sarcasm').innerText = `Sarcasm Detected: ${result.sarcasm ? 'Yes' : 'No'}`;
    } catch (error) {
        console.error('Error analyzing review:', error);
        alert('An error occurred while analyzing the review. Please try again later.');
    }
});

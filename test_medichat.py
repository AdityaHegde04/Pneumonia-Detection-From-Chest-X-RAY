import requests

def test_medichat(message):
    response = requests.post(
        'http://localhost:5000/medichat',
        json={'message': message}
    )
    print(f"Question: {message}")
    print(f"Response: {response.json()['reply'][:100]}...")
    print("-" * 50)

# Run tests
test_medichat("What are pneumonia symptoms?")
test_medichat("How to prevent pneumonia?")
test_medichat("Explain my dashboard")
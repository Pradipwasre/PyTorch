# Alpha 2026 Sentiment Analysis using ANN in PyTorch

This README explains the PyTorch part of the sentiment analysis notebook in simple language.

The project goal is:

1. Take a movie review comment.
2. Convert the text into numbers using `TfidfVectorizer`.
3. Send those numbers into an ANN model.
4. Predict whether the comment is `negative`, `neutral`, or `positive`.

## Full Project Flow

```mermaid
flowchart TD
    A["Movie review comment"] --> B["TfidfVectorizer"]
    B --> C["Numeric TF-IDF vector"]
    C --> D["PyTorch ANN model"]
    D --> E["Output scores"]
    E --> F["Softmax probabilities"]
    F --> G["Final sentiment prediction"]
```

## What is an ANN?

ANN means Artificial Neural Network.

In this project, the ANN is a simple classification model. It receives a numeric text vector and learns patterns that connect words with sentiments.

Example:

- Words like `amazing`, `powerful`, `exciting` may help the model learn positive sentiment.
- Words like `boring`, `weak`, `predictable` may help the model learn negative sentiment.
- Mixed words may help the model learn neutral sentiment.

## ANN Architecture

The ANN in the notebook has:

- Input layer
- Hidden layer 1
- ReLU activation
- Hidden layer 2
- ReLU activation
- Output layer

```mermaid
flowchart LR
    A["Input TF-IDF vector"] --> B["Linear Layer 1"]
    B --> C["ReLU Activation"]
    C --> D["Linear Layer 2"]
    D --> E["ReLU Activation"]
    E --> F["Output Layer"]
    F --> G["3 class scores"]
```

## PyTorch Model Code

```python
class SimpleSentimentANN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleSentimentANN, self).__init__()
        
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.layer2 = nn.Linear(hidden_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.output_layer(x)
        return x
```

## Explanation of Each Layer

### 1. Input Layer

```python
input_size = X_train.shape[1]
```

The input layer size depends on the number of TF-IDF features created by `TfidfVectorizer`.

If the vectorizer creates 250 features, then every comment becomes a vector of length 250.

So the ANN receives:

```text
[0.0, 0.15, 0.0, 0.43, 0.0, ...]
```

These numbers represent the importance of words in the comment.

### 2. First Linear Layer

```python
self.layer1 = nn.Linear(input_size, hidden_size)
```

This layer takes the input vector and transforms it into hidden features.

It learns weights for different words.

For example, during training the model may learn:

- `amazing` is useful for positive sentiment
- `boring` is useful for negative sentiment
- `average` is useful for neutral sentiment

### 3. ReLU Activation

```python
self.relu = nn.ReLU()
```

ReLU means Rectified Linear Unit.

It is an activation function.

Simple rule:

```text
If value is negative, make it 0.
If value is positive, keep it as it is.
```

Example:

```text
Before ReLU: [-2.5, 0.4, -0.1, 3.2]
After ReLU : [ 0.0, 0.4,  0.0, 3.2]
```

Why use ReLU?

Without activation functions, the model would behave like a simple linear equation. ReLU helps the ANN learn more complex patterns.

### 4. Second Linear Layer

```python
self.layer2 = nn.Linear(hidden_size, hidden_size)
```

The second hidden layer learns deeper combinations from the first hidden layer.

For example:

- First layer may detect useful words.
- Second layer may combine those word signals into stronger sentiment patterns.

### 5. Output Layer

```python
self.output_layer = nn.Linear(hidden_size, output_size)
```

The output layer gives one score for each sentiment class.

In this project:

```python
output_size = len(label_encoder.classes_)
```

There are 3 classes:

```text
negative
neutral
positive
```

So the output layer gives 3 scores.

Example:

```text
[-1.2, 0.5, 2.8]
```

These are raw scores, not final probabilities.

## Forward Propagation

Forward propagation means passing input data through the model to get predictions.

```python
def forward(self, x):
    x = self.relu(self.layer1(x))
    x = self.relu(self.layer2(x))
    x = self.output_layer(x)
    return x
```

Step by step:

1. The TF-IDF vector enters the model.
2. First linear layer applies weights and bias.
3. ReLU removes negative values.
4. Second linear layer learns deeper patterns.
5. ReLU is applied again.
6. Output layer gives 3 sentiment scores.

```mermaid
sequenceDiagram
    participant X as "Input Vector"
    participant L1 as "Layer 1"
    participant R1 as "ReLU"
    participant L2 as "Layer 2"
    participant R2 as "ReLU"
    participant O as "Output Layer"

    X->>L1: Send TF-IDF numbers
    L1->>R1: Weighted sum
    R1->>L2: Activated values
    L2->>R2: New weighted sum
    R2->>O: Activated values
    O-->>X: 3 sentiment scores
```

## Loss Function

```python
criterion = nn.CrossEntropyLoss()
```

The loss function measures how wrong the model prediction is.

In this project we use `CrossEntropyLoss` because this is a multi-class classification problem.

The model must choose one class from:

```text
negative, neutral, positive
```

Example:

```text
Correct label: positive
Model prediction: negative
Loss: high
```

Another example:

```text
Correct label: positive
Model prediction: positive
Loss: low
```

Training tries to reduce this loss.

## Optimizer

```python
optimizer = optim.Adam(model.parameters(), lr=0.01)
```

The optimizer updates the model's weights.

Weights are the values the model learns during training.

`Adam` is a popular optimizer because it usually learns faster and more smoothly than basic gradient descent.

`lr` means learning rate.

```python
lr=0.01
```

Learning rate controls how big each weight update is.

- Too high: model may learn badly.
- Too low: model may learn very slowly.

## Training Loop

```python
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
```

## Training Loop Diagram

```mermaid
flowchart TD
    A["Start epoch"] --> B["model.train()"]
    B --> C["optimizer.zero_grad()"]
    C --> D["Forward propagation: outputs = model(X_train)"]
    D --> E["Calculate loss"]
    E --> F["Backward propagation: loss.backward()"]
    F --> G["Optimizer update: optimizer.step()"]
    G --> H{"More epochs?"}
    H -- "Yes" --> A
    H -- "No" --> I["Training finished"]
```

## Why Do We Use `optimizer.zero_grad()`?

```python
optimizer.zero_grad()
```

PyTorch stores gradients after backpropagation.

If we do not clear old gradients, new gradients will be added on top of old ones.

So before each training step, we reset gradients to zero.

Simple meaning:

```text
Forget previous correction values before calculating new correction values.
```

## Forward Propagation in Training

```python
outputs = model(X_train)
```

This line sends all training comments through the ANN.

The model returns raw scores for each class.

Example:

```text
Comment: "The action was amazing"
Output scores: [-1.4, 0.2, 2.6]
```

The highest score is for the third class, so the model is leaning toward `positive`.

## Loss Calculation

```python
loss = criterion(outputs, y_train)
```

This compares:

- `outputs`: model predictions
- `y_train`: correct answers

Then it calculates one error value.

Example:

```text
Loss: 1.2453
```

Lower loss means better learning.

## Backward Propagation

```python
loss.backward()
```

Backward propagation calculates gradients.

A gradient tells the model:

```text
How should each weight change to reduce the loss?
```

It works backward from the loss to the output layer, hidden layers, and input layer weights.

```mermaid
flowchart RL
    A["Loss"] --> B["Output Layer gradients"]
    B --> C["Hidden Layer 2 gradients"]
    C --> D["Hidden Layer 1 gradients"]
    D --> E["Weight correction values"]
```

Forward propagation answers:

```text
What is the prediction?
```

Backward propagation answers:

```text
How should the model improve?
```

## Optimizer Step

```python
optimizer.step()
```

This line updates the model weights using the gradients calculated by `loss.backward()`.

Simple idea:

```text
Old weight -> optimizer uses gradient -> new better weight
```

After many epochs, the model slowly learns better weights.

## One Full Epoch Example

One epoch means one full training pass.

```mermaid
flowchart TD
    A["Training comments"] --> B["ANN forward pass"]
    B --> C["Predicted scores"]
    C --> D["Compare with correct labels"]
    D --> E["Calculate loss"]
    E --> F["Backpropagation calculates gradients"]
    F --> G["Adam optimizer updates weights"]
    G --> H["Model becomes slightly better"]
```

## Testing the Model

```python
model.eval()

with torch.no_grad():
    test_outputs = model(X_test)
    predicted_labels = torch.argmax(test_outputs, dim=1)
```

`model.eval()` tells PyTorch that we are testing, not training.

`torch.no_grad()` tells PyTorch not to calculate gradients.

Why?

Because during testing we only want predictions. We do not want to update weights.

## Getting the Final Prediction

```python
probabilities = torch.softmax(output, dim=1)
predicted_number = torch.argmax(probabilities, dim=1).item()
predicted_label = label_encoder.inverse_transform([predicted_number])[0]
```

The output layer gives raw scores.

`softmax` converts those scores into probabilities.

Example:

```text
Raw scores:    [-1.2, 0.5, 2.8]
Probabilities: [0.015, 0.083, 0.902]
```

Then `argmax` selects the class with the highest probability.

```text
Highest probability: 0.902
Predicted class: positive
```

## Important PyTorch Terms

| Term | Meaning |
|---|---|
| `nn.Module` | Base class for creating a PyTorch model |
| `nn.Linear` | Fully connected ANN layer |
| `nn.ReLU` | Activation function |
| `forward()` | Defines how input moves through the model |
| `CrossEntropyLoss` | Loss function for multi-class classification |
| `Adam` | Optimizer that updates weights |
| `zero_grad()` | Clears old gradients |
| `backward()` | Calculates gradients |
| `step()` | Updates weights |
| `eval()` | Sets model to testing mode |
| `no_grad()` | Turns off gradient calculation during testing |

## Simple Explanation for Students

The ANN learns like this:

1. It reads numeric text features.
2. It makes a prediction.
3. It checks how wrong the prediction is.
4. It calculates how to fix the mistake.
5. It updates its internal weights.
6. It repeats this process many times.

That repeated process is called training.

## Final Summary

```mermaid
flowchart LR
    A["TF-IDF numbers"] --> B["ANN layers"]
    B --> C["Prediction"]
    C --> D["Loss"]
    D --> E["Backward propagation"]
    E --> F["Optimizer updates weights"]
    F --> B
```

In one sentence:

The ANN takes TF-IDF numbers as input, passes them through layers during forward propagation, calculates prediction error using loss, improves itself using backward propagation, and updates weights using the Adam optimizer.

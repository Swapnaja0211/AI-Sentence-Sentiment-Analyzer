from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# Dataset
sentences = [
    "I love this product",
    "This is amazing",
    "I am very happy",
    "This is wonderful",
    "I feel great",
    "This is the best day",
    "What a fantastic experience",
    "I hate this",
    "This is terrible",
    "I am very sad",
    "This is bad",
    "Worst experience ever",
    "I feel horrible",
    "This is the worst day"
]

labels = [
    "Positive","Positive","Positive","Positive","Positive",
    "Positive","Positive",
    "Negative","Negative","Negative","Negative","Negative","Negative","Negative"
]

# TF-IDF conversion
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(sentences)

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)


@app.route("/", methods=["GET","POST"])
def home():

    prediction = ""
    confidence = 0
    pos_prob = 0
    neg_prob = 0
    word_count = 0

    if request.method == "POST":

        user_input = request.form["sentence"]

        # Word count
        word_count = len(user_input.split())

        # Transform sentence
        transformed = vectorizer.transform([user_input])

        # Prediction
        prediction = model.predict(transformed)[0]

        # Probability
        probs = model.predict_proba(transformed)[0]

        neg_prob = round(probs[0]*100,2)
        pos_prob = round(probs[1]*100,2)

        confidence = max(pos_prob, neg_prob)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        pos_prob=pos_prob,
        neg_prob=neg_prob,
        word_count=word_count,
        accuracy=round(accuracy*100,2)
    )


if __name__ == "__main__":
    app.run(debug=True)
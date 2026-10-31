import pandas as pd
import string
import nltk
import seaborn as sns
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv ('spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'text']
print(df.info())

y = df['label'].map({'ham': 0, 'spam': 1})
print(y.value_counts())

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))
ps = PorterStemmer()

def preprocess(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    words = [w for w in text.split() if w not in stop_words]
    words = [ps.stem(word) for word in words]
    return " ".join(words)

df['clean'] = df['text'].apply(preprocess)
print(df[['text', 'clean']].head())

X_train_text, X_test_text, y_train, y_test= train_test_split(
   df['clean'], y, test_size=0.20, random_state=42)
print(f"for learning: {len(X_train_text)}, for testing: {len(X_test_text)}")

tfidf = TfidfVectorizer()
X_train = tfidf.fit_transform(X_train_text)
X_test = tfidf.transform(X_test_text)
print(X_train.shape)

model = MultinomialNB(alpha = 0.1)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")

print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))

examples = ["Hey! You won a free iPhone!", "Ok, see you soon!", "Congratulations! You're our lucky winner!"]
examples_vec = tfidf.transform([preprocess(t) for t in examples])
print(model.predict(examples_vec))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='RdPu', xticklabels=['ham', 'spam'], yticklabels=['ham', 'spam'])
plt.xlabel('model forecast')
plt.ylabel('actual')
plt.title('Confusion Matrix')
plt.show()
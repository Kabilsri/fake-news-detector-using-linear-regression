import pandas as pd 
import nltk
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix   


nltk.download('stopwords')
nltk.download ('punkt')

fake=pd.read_csv("/Users/kabil/Desktop/learning/Fake.csv")
real=pd.read_csv("/Users/kabil/Desktop/learning/True.csv")

fake['label']=0
real['label']=1

data=pd.concat([fake,real],axis=0)
data=data.sample(frac=1).reset_index(drop=True)

stop_words =set(stopwords.words('english'))

def preprocess(text):
    text=text.lower()
    text=re.sub(r"http\S+|www\S+|https\S+|[^a-zA-z\s]"," ",text)
    tokens=word_tokenize(text)
    filtered_tokens=[word for word in tokens if word not in stop_words]
    return " ".join(filtered_tokens)
data['text']=data['title'].apply(preprocess)
print("Before:\n", data['title'].iloc[0])
print("After:\n", data['text'].iloc[0])

vectorizer = TfidfVectorizer(max_features=1000)
X = vectorizer.fit_transform(data['text']).toarray()
Y= data['label'].values

X_train,X_test,y_train,y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

model=LogisticRegression()
model.fit(X_train,y_train)

prediction = model.predict(X_test)
acc = accuracy_score(y_test, prediction)
print("Accuracy:", acc)
print("\nConfusion Matrix:\n", confusion_matrix(y_test, prediction))
print("\nClassification Report:\n", classification_report(y_test, prediction))

import joblib

# Save model and vectorizer
joblib.dump(model, 'fake_news_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')



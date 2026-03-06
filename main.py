import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from utils.preprocess import clean_text


data = {
"text":[
"I love this movie",
"I love mango",
"I enjoy playing games",
"This phone is amazing",
"This product is fantastic",
"I really like this app",
"This is awesome",
"I am very happy",

"This is terrible",
"I hate this product",
"Worst experience ever",
"This is very bad",
"I dislike this app",
"I am very sad",
"This phone is horrible",
"I hate this movie"
],

"label":[
1,1,1,1,1,1,1,1,
0,0,0,0,0,0,0,0
]
}

df = pd.DataFrame(data)

df["clean_text"] = df["text"].apply(clean_text)

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["clean_text"])

y = df["label"]

model = LogisticRegression()

model.fit(X,y)

pickle.dump(model,open("model/model.pkl","wb"))
pickle.dump(vectorizer,open("model/vectorizer.pkl","wb"))

print("Model trained successfully")
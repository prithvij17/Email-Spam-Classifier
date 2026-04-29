import streamlit as st

import pickle
import nltk
from nltk.stem.porter import PorterStemmer 
import string
from nltk.corpus import stopwords
ps=PorterStemmer()

vectorizer=pickle.load(open('Vectorizer.pkl','rb'))
model=pickle.load(open('Model.pkl','rb'))


def actual_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    
    text = y[:]
    y.clear()
    
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)
            
    text = y[:]
    y.clear()
    
    for i in text:
        y.append(ps.stem(i))
    
            
    return " ".join(y)
st.set_page_config(page_title="Email Spam Classifier", layout="centered")
st.title("📧 Email Spam Classifier")
inp_mail=st.text_input("Enter the message")

if st.button("Predict", type="primary"):

    
    sms=actual_text(inp_mail)
    vec=vectorizer.transform([sms])
    result=model.predict(vec)[0]

    if result==1:
        st.header("SPAM")
    else:
        st.header("NOT SPAM")
#streamlit run sms_classif.py
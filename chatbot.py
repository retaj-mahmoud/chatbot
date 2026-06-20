import nltk
from nltk import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
nltk.download('stopwords')
nltk.download('wordnet')

faq_questions=[
    "hello",
    "What does the platform offers?",
    "What is this course about ?",
    "Is it online or offline ?",
    "How many hours is this course ?",
    "How much does it cost ?",
    "Is it for anyone ?",
    "Are there any requirements ?"
]
faq_answers=[
    "hello sir! How can I help you",
    "This is an education platform providing specialized training courses.",
    "This course covers the fundamentals and advanced topics of the subject to build practical skills.",
    "The course is available online, allowing you to learn at your own pace from anywhere.",
    "The total duration of the course is 20 hours.",
    "The course costs 50$, with lifetime access to all materials and updates.",
    "Yes, it is designed for everyone.",
    "No prior experience is required! You only need a labtop and a desire to learn."
]
def text_proccessing(text):
    
    tokenizer = word_tokenize(text)
    stop_word = stopwords.words('english')
    lemmatizer = WordNetLemmatizer()
    cleaned_text = []
    for word in tokenizer:
        
        if word.isalnum() and  word not in stop_word:
            cleaned_text.append(lemmatizer.lemmatize(word))

    return " ".join(cleaned_text)
        

cleaned_faq_questions = []
for q in faq_questions:
    cleaned_q = text_proccessing(q)
    cleaned_faq_questions.append(cleaned_q)

vectorizer = TfidfVectorizer()   
tfidf_model1 = vectorizer.fit_transform(cleaned_faq_questions)
while True:
    text = input("Enter you text").lower().strip()
    if text.lower() in ['exit','quit']:
        print('Bot: Bye! see you again!')
        break
    results = text_proccessing(text)
    tfidf_model2 = vectorizer.transform([results])
    similarity = cosine_similarity(tfidf_model1,tfidf_model2)
    max_similarity_index = similarity.argmax()
    max_similarity_value = similarity[max_similarity_index]

    if max_similarity_value > 0.2:
        print ('Bot :',faq_answers[max_similarity_index])
    else:
        print('sorry can you rephrase ?')






    




    
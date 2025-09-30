import spacy
from spacy import displacy
from collections import Counter
import en_core_web_sm
from transformers import pipeline
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')
nlp = en_core_web_sm.load()
text = """
Apple Inc. was founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in April 1976.
The company is known for revolutionary products like the iPhone, iPad, and MacBook.
Apple's headquarters are inside the Apple Park campus in Cupertino, California.
"""
doc = nlp(text)
print("Named Entities and their labels:")
for ent in doc.ents:
    print(ent.text, ent.label_)


stop_words = set(stopwords.words('english'))
keywords = [token.text for token in doc if (token.pos_ in ['NOUN', 'PROPN']) and
(token.text.lower() not in stop_words)]
print("\nKeywords:", keywords)

print("\nLoading summarization model...")
summarizer = pipeline("summarization", model="t5-small")
summary = summarizer(text, max_length=50, min_length=25, do_sample=False)
print("\nSummary:")
print(summary[0]['summary_text'])

template = "The company {company} was founded by {founders} and is based in {location}."

founders = ", ".join([ent.text for ent in doc.ents if ent.label_ == "PERSON"])
company = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
location_list = [ent.text for ent in doc.ents if ent.label_ == "GPE"]


location_string = ", ".join(location_list)

generated_text = template.format(company=company[0] if company else "N/A",
 founders=founders if founders else "N/A",
 location=location_string if location_string else "N/A") # Use the new string here

print("\nGenerated Text:")
print(generated_text)
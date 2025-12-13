import spacy
import coreferee

nlp = spacy.load("en_core_web_trf")
nlp.add_pipe("coreferee")

doc = nlp("Ravi went to the store. He bought milk.")

for chain in doc._.coref_chains:
    print(chain)

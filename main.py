import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import nltk
import re
import string
import warnings

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer

from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Embedding
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing import sequence

warnings.filterwarnings("ignore")

# tải nltk (chỉ tải nếu chưa có)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# ==========================================
# LOAD DATA
# ==========================================
data = pd.read_csv("training.csv", encoding="ISO-8859-1")
data.columns = ["label", "time", "date", "query", "username", "text"]

print('Data Shape:', data.shape)

data = data[['text', 'label']].copy()
data.loc[data['label'] == 4, 'label'] = 1

# giảm data cho nhẹ máy
data = data.sample(20000, random_state=42)

# ==========================================
# PREPROCESSING
# ==========================================
data['text'] = data['text'].astype(str).str.lower()

STOPWORDS = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub(r'@[^\s]+', ' ', text)
    text = re.sub(r'((www\.[^\s]+)|(https?://[^\s]+))',' ', text)
    text = re.sub(r'[0-9]+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'(.)\1+', r'\1', text)
    text = " ".join([w for w in text.split() if w not in STOPWORDS])
    return text

data['text'] = data['text'].apply(clean_text)

# tokenize
tokenizer = RegexpTokenizer(r'\w+')
data['text'] = data['text'].apply(tokenizer.tokenize)

# stemming + lemmatize
st = PorterStemmer()
lm = WordNetLemmatizer()

data['text'] = data['text'].apply(
    lambda x: [lm.lemmatize(st.stem(w)) for w in x]
)

# ⚠️ QUAN TRỌNG: convert list -> string lại
data['text'] = data['text'].apply(lambda x: " ".join(x))

# ==========================================
# MODEL INPUT
# ==========================================
X = data['text']
y = data['label']

max_len = 200
tok = Tokenizer(num_words=2000)
tok.fit_on_texts(X)

sequences = tok.texts_to_sequences(X)
sequences_matrix = sequence.pad_sequences(sequences, maxlen=max_len)

print("Shape sequences:", sequences_matrix.shape)  # debug ok

X_train, X_test, Y_train, Y_test = train_test_split(
    sequences_matrix, y, test_size=0.3, random_state=2
)

# ==========================================
# MODEL
# ==========================================
def build_model():
    inputs = Input(shape=(max_len,))
    x = Embedding(2000, 50)(inputs)
    x = LSTM(32)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(1, activation='sigmoid')(x)
    return Model(inputs, x)

model = build_model()
model.compile(
    loss='binary_crossentropy',
    optimizer=RMSprop(),
    metrics=['accuracy']
)

model.summary()

# train
history = model.fit(
    X_train, Y_train,
    batch_size=64,
    epochs=3,
    validation_split=0.1,
    verbose=1
)

# ==========================================
# EVALUATION
# ==========================================
loss, acc = model.evaluate(X_test, Y_test)
print("Accuracy:", acc)

y_pred = (model.predict(X_test) > 0.5).astype(int)

cm = confusion_matrix(Y_test, y_pred)
print("Confusion Matrix:\n", cm)

# plot
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
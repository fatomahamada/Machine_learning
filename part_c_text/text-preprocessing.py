import sys
import os
import pandas as pd
from packaging import version
import sklearn
from kaggle.api.kaggle_api_extended import KaggleApi
from sklearn.model_selection import train_test_split
import html,re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import LabelEncoder



#download dataset
os.environ['KAGGLE_API_TOKEN'] = 'KGAT_77221cccef52d61a46b4415757b5a523' 
assert sys.version_info >= (3, 7)
assert version.parse(sklearn.__version__) >= version.parse("1.0.1")
api = KaggleApi()
api.authenticate() 
api.dataset_download_files(
    'uciml/sms-spam-collection-dataset',
    path='E:/MLProj/',  
    unzip=True
)

#Solve unnamed columns(was 3, c,d and e 50,12,6 messages)
df = pd.read_csv('E:/MLProj/MLProj/spam.csv', encoding='latin-1')
extra_col = [c for c in df.columns if c.startswith('Unnamed')]
print(extra_col)
df['v2'] = df['v2'].fillna('')
for col in extra_col:
    df['v2'] = df['v2'] + ' ' + df[col].fillna('')
df = df[['v1', 'v2']]
df.columns = ['label', 'text']

#No missing values check on the kept columns
# print("\n\n result ",df.isnull().sum(),"\n\n")

#remove stop_words(english or vernacular) except spam signals
SPAM_KEEP = {'now', 'get', 'stop', 'call', 'free', 'win', 'won', 'winner',
             'claim', 'prize', 'urgent', 'today', 'reply', 'text', 'txt',
             'mobile', 'ringtone', 'cash', 'award', 'guaranteed', 'valid'}
SMS_STOP = {'u', 'ur', 'r', 'im', 'dont', 'cant', 'wont', 'ive', 'youre', 'thats', 'its', 'da', 'lor'}
stop_words = (set(ENGLISH_STOP_WORDS) | SMS_STOP) - SPAM_KEEP


def clean_text(text):
    text = html.unescape(text)
    text = re.sub(r'<\s*url\s*>',      ' urltoken ',    text, flags=re.I)
    text = re.sub(r'<\s*#\s*>',        ' numtoken ',    text)
    text = re.sub(r'<\s*decimal\s*>',  ' decimaltoken ',text, flags=re.I)
    text = re.sub(r'<\s*time\s*>',     ' timetoken ',   text, flags=re.I)
    text = re.sub(r'&[a-zA-Z]+;', ' ', text)
    text = re.sub(r'<[^>]+>','',text)
    text = text.lower()
    URL_RE = re.compile(
        r'(https?|ftp)://[^\s"]+'                
        r'|www\d{0,3}\.[^\s<>"]+'                    
        r'|(?<![\w@])'                               
          r'([a-z0-9-]+\.)+'                       
          r'(com|co|org|net|uk|io|ly|me|tv|info|biz|gl)'  
          r'(/[^\s<>"]*)?'                         
    )
    EMAIL_RE = re.compile(
        r'(?<![\w.])'                          
        r'[a-z0-9._%+\-]+'                     
        r'@'                                   
        r'([a-z0-9\-]+\.)+'                  
        r'(com|co|org|net|uk|io|ly|me|tv|info|biz|gl|edu|gov|mil|int|in|us|ru|cn|de|fr|xyz|top|club|site|online)'
        r'(?![\w.])'             
    )
    PHONE_RE = re.compile(
        r'(?<![\w])'
        r'\+\d{1,3}[\s.\-]?\d{6,12}'          # +449071512431
        r'|0\d{2,4}[\s.\-]?\d{3,4}[\s.\-]?\d{3,4}'  # UK: 0800 169 6031 / 08000930705
        r'|\b\d{5,8}\b'                        #  87121 / 87575 
        r'(?![\w])'
    )
    text = re.sub(URL_RE,' urltoken ',text)
    text = re.sub(EMAIL_RE,' emailtoken ',text)
    text = re.sub(PHONE_RE,' phonetoken ',text)
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)#freeeeeeeeee ==> free
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r"[^a-z\s']",'',text) 
    text = text.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [re.sub(r"'",'',word) for word in words] #to solve apostrophe that not in stopwords like o'clock
    return ' '.join(words)

#clean Dataset
df['clean'] = df['text'].apply(clean_text)
#Remove Empty messsages
# print(f"Bef empty removal: {len(df)}")
df = df[df['clean'].str.strip() != ''].reset_index(drop=True)
# print(f"After empty removal: {len(df)}") 5572-->5559

before = len(df)
df = df.drop_duplicates(subset=['label', 'clean']).reset_index(drop=True)
# print(f"Dropped {before - len(df)} post-cleaning duplicates")
# print(f"Final rows: {len(df)}\n")#5052

le = LabelEncoder()
x = df['clean']
y = le.fit_transform(df['label'])

x_train,x_temp,y_train,y_temp = train_test_split(x,y,test_size = 0.3,stratify = y,random_state = 42) 
x_val,x_test,y_val,y_test = train_test_split(x_temp,y_temp,test_size = 0.5,stratify = y_temp,random_state = 42) 
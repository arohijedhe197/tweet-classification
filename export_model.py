"""Export a static TF-IDF classifier. Run python export_model.py train.csv."""
import re,sys,json,string
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS,TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,classification_report
stop=ENGLISH_STOP_WORDS-{'not','never','no'}
def clean(t):
    t=re.sub(r'[^ -~]',' ',str(t).lower())
    t=re.sub(r'\[.*?\]|https?://\S+|www\.\S+|<.*?>+','',t)
    t=t.translate(str.maketrans('','',string.punctuation))
    return ' '.join(w for w in t.split() if w not in stop and w!='user' and re.fullmatch('[a-z]{2,}',w))
df=pd.read_csv(sys.argv[1])[['tweet','label']].dropna()
assert set(df.label)=={0,1}
df['text']=df.tweet.map(clean)
df=df[(df.text!='') & (df.groupby('text').label.transform('nunique')==1)].drop_duplicates('text')
a,b,y,z=train_test_split(df.text,df.label,stratify=df.label,test_size=.2,random_state=42)
vec=TfidfVectorizer(max_features=5000)
x=vec.fit_transform(a)
clf=LogisticRegression(class_weight='balanced',max_iter=1000).fit(x,y)
test=vec.transform(b)
pred=clf.predict(test)
cm=confusion_matrix(z,pred)
print(len(a),len(b),cm,classification_report(z,pred,digits=3))
data=dict(terms={w:[i,c] for w,i,c in zip(vec.get_feature_names_out(),vec.idf_,clf.coef_[0])},bias=clf.intercept_[0],matrix=cm.tolist(),train=len(a))
Path('weights.js').write_text('const model='+json.dumps(data,separators=(',',':'))+';')
if '--check' in sys.argv:
    Path('../private-check.json').write_text(json.dumps(list(zip(df.loc[b.index,'tweet'],clf.predict_proba(test)[:,1]))))


import pandas as pd
import numpy as np
import ast
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,f1_score
from sklearn.decomposition import PCA
from sklearn.feature_selection import SequentialFeatureSelector
from lime.lime_tabular import LimeTabularExplainer
import shap


df=pd.read_csv('Coherence_bert_cls_embeddings(in).csv')

embeddings=df['embedding'].apply(ast.literal_eval)
X=np.array(embeddings.tolist())
y=df['label']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

print('A1 Feature Correlation Analysis')

corr=pd.DataFrame(X).corr()

plt.figure(figsize=(10,8))
sns.heatmap(corr,cmap='coolwarm')
plt.title('Feature Correlation Heatmap')
plt.show()

print('A2 PCA with 99% Explained Variance')

pca1=PCA(n_components=0.99)
X_train_pca1=pca1.fit_transform(X_train)
X_test_pca1=pca1.transform(X_test)

print('Original Shape:',X.shape)
print('Reduced Shape:',X_train_pca1.shape)

models={
    'Logistic Regression':LogisticRegression(max_iter=1000),
    'Random Forest':RandomForestClassifier(),
    'SVM':SVC()
}

for name,model in models.items():
    model.fit(X_train_pca1,y_train)
    pred=model.predict(X_test_pca1)
    print(name)
    print('Accuracy:',accuracy_score(y_test,pred))
    print('F1 Score:',f1_score(y_test,pred))
    print()

print('A3 PCA with 95 % Explained Variance')

pca2=PCA(n_components=0.95)
X_train_pca2=pca2.fit_transform(X_train)
X_test_pca2=pca2.transform(X_test)

print('Reduced Shape:',X_train_pca2.shape)

for name,model in models.items():
    model.fit(X_train_pca2,y_train)
    pred=model.predict(X_test_pca2)
    print(name)
    print('Accuracy:',accuracy_score(y_test,pred))
    print('F1 Score:',f1_score(y_test,pred))
    print()

print('A4 Sequential Feature Selection')

base_model=RandomForestClassifier()

sfs=SequentialFeatureSelector(base_model,n_features_to_select=50,direction='forward')
sfs.fit(X_train,y_train)

X_train_sfs=sfs.transform(X_train)
X_test_sfs=sfs.transform(X_test)

print('Selected Feature Shape:',X_train_sfs.shape)

for name,model in models.items():
    model.fit(X_train_sfs,y_train)
    pred=model.predict(X_test_sfs)
    print(name)
    print('Accuracy:',accuracy_score(y_test,pred))
    print('F1 Score:',f1_score(y_test,pred))
    print()

print('A5 LIME and SHAP')

rf=RandomForestClassifier()
rf.fit(X_train,y_train)

feature_names=[f'f{i}' for i in range(X.shape[1])]

lime_explainer=LimeTabularExplainer(
    training_data=X_train,
    feature_names=feature_names,
    class_names=['0','1'],
    mode='classification'
)

lime_exp=lime_explainer.explain_instance(X_test[0],rf.predict_proba,num_features=10)
lime_exp.show_in_notebook(show_table=True)

shap_explainer=shap.TreeExplainer(rf)
shap_values=shap_explainer.shap_values(X_test)

shap.summary_plot(shap_values,X_test)

import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.neighbors import KNeighborsClassifier

# Chargement du dataset
cols = ["fLength","fWidth","fSize","fConc","fAsym","fM3long","fM3trans","fAlpha","fDist","class"]
df = pd.read_csv("magic04.data", names=cols)
df["class"] = (df["class"] == "g").astype(int)

# Visualisation des distributions
for label in df.columns[:-1]:
    plt.hist(df[df["class"]==1][label], color="blue", label="gamma", alpha=0.7, density=True)
    plt.hist(df[df["class"]==0][label], color="red", label="hadron", alpha=0.7, density=True)
    plt.xlabel(label)
    plt.ylabel("probability")
    plt.legend()
    plt.show()

# Séparation en train / validation / test
train, valid, test = np.split(df.sample(frac=1).reset_index(drop=True),
                              [int(0.6*len(df)), int(0.8*len(df))])

# Fonction de normalisation et oversampling
def scale_dataset(dataframe, oversampler=False):
    x = dataframe[dataframe.columns[:-1]].values
    y = dataframe[dataframe.columns[-1]].values

    scaler = StandardScaler()
    x = scaler.fit_transform(x)
    
    if oversampler:
        ros = RandomOverSampler()
        x, y = ros.fit_resample(x, y)

    data = np.hstack((x, np.reshape(y, (-1, 1))))
    return data, x, y

train, xtrain, ytrain = scale_dataset(train, oversampler=True)
valid, xvalid, yvalid = scale_dataset(valid)
test, xtest, ytest = scale_dataset(test)

# Modèle KNN
knn_model = KNeighborsClassifier(n_neighbors=1)
knn_model.fit(xtrain, ytrain)

# Prédictions et évaluation
ypred = knn_model.predict(xtest)
print("✅ Prédictions terminées\n")

print("🔹 Classification report :")
print(classification_report(ytest, ypred))

# Matrice de confusion
cm = confusion_matrix(ytest, ypred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["hadron", "gamma"])
disp.plot(cmap="Blues")
plt.show()

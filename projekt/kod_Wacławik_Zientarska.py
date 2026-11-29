import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import dalex as dx
import os
import warnings
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, recall_score, roc_auc_score, make_scorer, RocCurveDisplay

# Tworzenie folderu "wykresy"
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("wykresy", exist_ok=True)

data = pd.read_csv("dane_Telco_Wacławik_Zientarska.csv")

# Podstawowe informacje na temat danych
print(data.head())
print(data.shape)
print(data.describe())
data.info()

# Sprawdzenie duplikatów
print("Powtórzone identyfikatory klientów:", data["customerID"].duplicated().sum())
print("Powtórzone wiersze (bez customerID):", data.drop(columns="customerID").duplicated().sum())

# Pracujemy na kopii danych, aby móc w razie potrzeby wrócić do oryginału.
dane = data.copy()
dane = dane.drop(columns="customerID")

dane["TotalCharges"] = pd.to_numeric(dane["TotalCharges"], errors="coerce")

# Podstawowe statystyki opisowe
# Statystyki liczone są przed uzupełnieniem braków, więc TotalCharges ma 7032 obserwacje (11 braków jest pomijanych).
kolumny_liczbowe = ["tenure", "MonthlyCharges", "TotalCharges"]
print(dane[kolumny_liczbowe].describe().round(2))
print("Udział seniorów:", round(dane["SeniorCitizen"].mean(), 3))

fig, osie = plt.subplots(1, 3, figsize=(15, 4))
for os_, kolumna in zip(osie, kolumny_liczbowe):
    dane[kolumna].hist(ax=os_, bins=30)
    os_.set_title(kolumna)
    os_.set_ylabel("Liczba klientów")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "histogramy.png"), dpi=150)
plt.show()

kolumny_kategoryczne = [k for k in dane.columns if k not in kolumny_liczbowe + ["Churn"]]
for kolumna in kolumny_kategoryczne:
    print(dane[kolumna].value_counts(), "\n")

# Liczba nowych klientów (staż do 6 miesięcy) i klientów długoletnich (staż powyżej 4 lat)
print("Klienci ze stażem do 6 miesięcy:", (dane["tenure"] <= 6).sum())
print("Klienci ze stażem powyżej 4 lat:", (dane["tenure"] > 48).sum())

# Liczba klientów bez internetu i mediana ich opłaty miesięcznej
bez_internetu = dane[dane["InternetService"] == "No"]
print("Klienci bez internetu:", len(bez_internetu))
print("Mediana opłaty miesięcznej klientów bez internetu:", bez_internetu["MonthlyCharges"].median())

# Ocena zbalansowania zbioru danych
print(dane["Churn"].value_counts())
print(dane["Churn"].value_counts(normalize=True).round(3))

plt.figure(figsize=(6, 4))
dane["Churn"].value_counts().plot(kind="bar", rot=0)
plt.title("Liczba klientów według Churn")
plt.xlabel("Churn")
plt.ylabel("Liczba klientów")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "zbalansowanie.png"), dpi=150)
plt.show()

# Wpływ zmiennych liczbowych na Churn
# Wykresy pudełkowe w podziale na Churn znajdują się w części dotyczącej wartości odstających.
print(dane.groupby("Churn")[kolumny_liczbowe].median())

rezygnacja = (dane["Churn"] == "Yes").astype(int)

przedzialy_stazu = pd.cut(dane["tenure"], bins=[-1, 6, 12, 24, 48, 72],
                          labels=["0–6", "7–12", "13–24", "25–48", "49–72"])
odsetek_staz = rezygnacja.groupby(przedzialy_stazu, observed=True).mean() * 100
print(odsetek_staz.round(1))

plt.figure(figsize=(7, 4))
odsetek_staz.plot(kind="bar", rot=0)
plt.axhline(rezygnacja.mean() * 100, color="grey", linestyle="--")
plt.title("Odsetek rezygnacji według stażu klienta")
plt.xlabel("Staż (miesiące)")
plt.ylabel("Odsetek rezygnacji (%)")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "rezygnacje_staz.png"), dpi=150)
plt.show()

# Wpływ zmiennych kategorycznych na Churn
for kolumna in kolumny_kategoryczne:
    print((rezygnacja.groupby(dane[kolumna]).mean() * 100).round(1), "\n")

fig, osie = plt.subplots(4, 4, figsize=(18, 14))
for os_, kolumna in zip(osie.ravel(), kolumny_kategoryczne):
    (rezygnacja.groupby(dane[kolumna]).mean() * 100).plot(kind="bar", ax=os_)
    os_.axhline(rezygnacja.mean() * 100, color="grey", linestyle="--")
    os_.set_title(kolumna)
    os_.set_xlabel("")
    os_.set_ylabel("Odsetek rezygnacji (%)")
    os_.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "rezygnacje_kategorie.png"), dpi=150)
plt.show()

# Zależności między zmiennymi objaśniającymi
# Korelacje zmiennych liczbowych policzone są w części dotyczącej usunięcia TotalCharges.
print(dane.groupby("Contract")["tenure"].median())
print(dane.groupby("InternetService")["MonthlyCharges"].median())
print(pd.crosstab(dane["Contract"], dane["PaymentMethod"], normalize="index").round(3).to_string())

# Po zamianie TotalCharges na typ liczbowy pojawiło się 11 braków danych.
# W pliku były to puste wartości (spacje), więc isna() nie wykrywało ich na początku
braki = dane.isna().sum()
print(braki[braki > 0])

print(dane.loc[dane["TotalCharges"].isna(), ["tenure", "MonthlyCharges", "TotalCharges"]])
# Wszystkie 11 obserwacji ma tenure = 0, czyli są to nowi klienci, którzy nie zostali jeszcze obciążeni żadną opłatą.
# Jest to również istotna informacja, dlatego brak zamieniany jest na 0.
dane["TotalCharges"] = dane["TotalCharges"].fillna(0)

braki = dane.isna().sum()
print(braki[braki > 0])
# Po tej operacji w zbiorze nie ma braków danych.

dane.info()

# Weryfikacja wartości odstających
kolumny_liczbowe = ["tenure", "MonthlyCharges", "TotalCharges"]

fig, osie = plt.subplots(1, 3, figsize=(14, 4))
for os_, kolumna in zip(osie, kolumny_liczbowe):
    dane.boxplot(column=kolumna, by="Churn", ax=os_)
    os_.set_title(kolumna)
plt.suptitle("")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "boxploty_churn.png"), dpi=150)
plt.show()

for kolumna in ["tenure", "TotalCharges"]:
    for grupa, wartosci in dane.groupby("Churn")[kolumna]:
        q1, q3 = wartosci.quantile([0.25, 0.75])
        iqr = q3 - q1
        dolna, gorna = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        liczba = ((wartosci < dolna) | (wartosci > gorna)).sum()
        print(f"{kolumna}, Churn = {grupa}: Q1 = {q1:.1f}, Q3 = {q3:.1f}, "
              f"górna granica = {gorna:.1f}, wartości odstające: {liczba}")

odeszli = dane[dane["Churn"] == "Yes"]
q1, q3 = odeszli["tenure"].quantile([0.25, 0.75])
odstajacy = odeszli[odeszli["tenure"] > q3 + 1.5 * (q3 - q1)]

print("Liczba klientów:", len(odstajacy))
print(odstajacy[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(1))
print(odstajacy["Contract"].value_counts())

for kolumna in kolumny_liczbowe:
    q1, q3 = dane[kolumna].quantile([0.25, 0.75])
    iqr = q3 - q1
    liczba = ((dane[kolumna] < q1 - 1.5 * iqr) | (dane[kolumna] > q3 + 1.5 * iqr)).sum()
    print(f"{kolumna}: {liczba} wartości odstających")


print(dane[kolumny_liczbowe].corr().round(3))
print("Korelacja TotalCharges z tenure*MonthlyCharges:",
      np.corrcoef(dane["tenure"] * dane["MonthlyCharges"], dane["TotalCharges"])[0, 1].round(4))

# Zmienna nie wnosi więc nowej informacji
dane = dane.drop(columns="TotalCharges")

# Zmienne binarne - encoding
uslugi_internetowe = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                      "TechSupport", "StreamingTV", "StreamingMovies"]
dane[uslugi_internetowe] = dane[uslugi_internetowe].replace("No internet service", "No")
dane["MultipleLines"] = dane["MultipleLines"].replace("No phone service", "No")

binarne = ["Partner", "Dependents", "PhoneService", "MultipleLines", "PaperlessBilling", "Churn"] + uslugi_internetowe
for kolumna in binarne:
    dane[kolumna] = dane[kolumna].map({"Yes": 1, "No": 0})
dane["gender"] = dane["gender"].map({"Male": 1, "Female": 0})

dane = pd.get_dummies(dane, columns=["InternetService", "Contract", "PaymentMethod"], dtype=int)

print(dane.shape)
print("Braki:", dane.isna().sum().sum())
dane.info()

# Wszystkie zmienne są liczbowe i nie ma braków danych, więc zbiór jest gotowy do podziału na zbiór uczący i testowy.
X = dane.drop(columns="Churn")
y = dane["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train = X_train.copy()
X_test = X_test.copy()

print("\nZbiór uczący:", X_train.shape)
print("Zbiór testowy:", X_test.shape)
print("\nUdział klas w całym zbiorze:")
print(y.value_counts(normalize=True).sort_index())
print("\nUdział klas w zbiorze uczącym:")
print(y_train.value_counts(normalize=True).sort_index())
print("\nUdział klas w zbiorze testowym:")
print(y_test.value_counts(normalize=True).sort_index())

# Walidacja krzyżowa
wk = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Budowa modeli
# Standaryzacja jedynie w regresji logistycznej i SVM, dopasowana jedynie do zbioru uczącego
# zapis class_weight = "balanced" zapewnia większą wagę dla klasy mniejszościowej

# Regresja logistyczna
reg_log = Pipeline([
    ("scaler", StandardScaler()), ("model", LogisticRegression(class_weight="balanced", max_iter=10000)),
])
siatka_reg_log = GridSearchCV(reg_log, {"model__C": [0.001, 0.01, 0.1, 1, 10, 100]}, cv=wk, scoring="roc_auc",
                              n_jobs=-1)
siatka_reg_log.fit(X_train, y_train)
print("Regresja logistyczna: ", siatka_reg_log.best_params_, siatka_reg_log.best_score_)

# Drzewo decyzyjne
drzewo_dec = DecisionTreeClassifier(class_weight="balanced", random_state=42)
siatka_drzewo_dec = GridSearchCV(drzewo_dec,
                                 {"max_depth": [4, 6, 8, 10, 12, 15], "min_samples_leaf": [10, 25, 50, 100]},
                                 cv=wk, scoring="roc_auc", n_jobs=-1)
siatka_drzewo_dec.fit(X_train, y_train)
print("Drzewo decyzyjne: ", siatka_drzewo_dec.best_params_, siatka_drzewo_dec.best_score_)

# Las losowy
las_losowy = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)
siatka_las_losowy = GridSearchCV(las_losowy, {"max_depth": [6, 10, 15, None], "min_samples_leaf": [5, 25, 50]},
                                 cv=wk, scoring="roc_auc", n_jobs=-1)
siatka_las_losowy.fit(X_train, y_train)
print("Las losowy: ", siatka_las_losowy.best_params_, siatka_las_losowy.best_score_)

# SVM
svm = Pipeline([("scaler", StandardScaler()), ("model", SVC(class_weight="balanced")), ])
siatka_svm = GridSearchCV(svm, [{"model__kernel": ["linear"], "model__C": [0.01, 0.1, 1]},
                                {"model__kernel": ["rbf"], "model__C": [0.01, 0.1, 1],
                                 "model__gamma": [0.0001, 0.001, 0.1, "scale"]}],
                          cv=wk, scoring="roc_auc", n_jobs=-1)
siatka_svm.fit(X_train, y_train)
print("SVM: ", siatka_svm.best_params_, siatka_svm.best_score_)

# Analiza uzyskanych wyników - ocena jakości klasyfikacji

# Funkcje pomocnicze
MIARY = ["dokladnosc", "czulosc", "specyficznosc", "AUC"]
ETYKIETY = ["Dokładność", "Czułość", "Specyficzność", "AUC"]


def oblicz_miary(model, x_, y_):
    y_ocena = model.predict_proba(x_)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(x_)
    tn, fp, fn, tp = confusion_matrix(y_, model.predict(x_), labels=[0, 1]).ravel()
    return {
        "dokladnosc": (tp + tn) / (tn + fp + fn + tp),
        "czulosc": tp / (tp + fn),
        "specyficznosc": tn / (tn + fp),
        "AUC": roc_auc_score(y_, y_ocena)
    }

def macierze_pomylek(model, tytul, plik):
    fig, osie = plt.subplots(1, 2, figsize=(9, 3.5))
    for os_, (nazwa, X_, y_) in zip(osie,
                                    [("uczący", X_train, y_train), ("testowy", X_test, y_test)]):
        sns.heatmap(confusion_matrix(y_, model.predict(X_)), annot=True, fmt="d", cmap="Blues", ax=os_,
                    xticklabels=["został", "odszedł"], yticklabels=["został", "odszedł"])
        os_.set_title(f"Zbiór {nazwa}")
        os_.set_xlabel("Przewidywana klasa")
        os_.set_ylabel("Rzeczywista klasa")
    fig.suptitle(tytul)
    plt.tight_layout()
    plt.savefig(os.path.join("wykresy", f"macierze_{plik}.png"), dpi=150)
    plt.show()

# Modele z najlepszymi hiperparametrami
modele = {
    "Regresja logistyczna": siatka_reg_log.best_estimator_,
    "Drzewo decyzyjne": siatka_drzewo_dec.best_estimator_,
    "Las losowy": siatka_las_losowy.best_estimator_,
    "SVM": siatka_svm.best_estimator_
}

# Krótkie nazwy modeli do nazw plików z wykresami
skroty = {"Regresja logistyczna": "reg_log", "Drzewo decyzyjne": "drzewo", "Las losowy": "las", "SVM": "svm"}

miary_cv = {"dokladnosc": "accuracy", "czulosc": "recall", "specyficznosc": make_scorer(recall_score, pos_label=0),
            "AUC": "roc_auc"}

# Dla każdego modelu: miary na zbiorze uczącym i testowym, macierze pomyłek i 5-krotna walidacja krzyżowa
wiersze_test, wiersze_cv = {}, {}
for nazwa, model in modele.items():
    wyniki = pd.DataFrame({"uczący": oblicz_miary(model, X_train, y_train),
                           "testowy": oblicz_miary(model, X_test, y_test)}).T
    print(f"\n{nazwa}")
    print(wyniki.round(3))
    macierze_pomylek(model, nazwa, skroty[nazwa])

    wiersze_test[nazwa] = wyniki.loc["testowy"]
    cv = cross_validate(model, X_train, y_train, cv=wk, scoring=miary_cv, n_jobs=-1)
    wiersze_cv[nazwa] = {m: cv[f"test_{m}"].mean() for m in MIARY}

# Porównanie modeli
porownanie_test = pd.DataFrame(wiersze_test).T
porownanie_cv = pd.DataFrame(wiersze_cv).T
for df in (porownanie_test, porownanie_cv):
    df["balanced_accuracy"] = (df["czulosc"] + df["specyficznosc"]) / 2

print("Zbiór testowy:")
print(porownanie_test.round(3).to_string())
print("\nŚrednia z 5-krotnej walidacji krzyżowej (zbiór uczący):")
print(porownanie_cv.round(3).to_string())

fig, osie = plt.subplots(1, 2, figsize=(15, 4.5), sharey=True)
for os_, (tytul, df) in zip(osie,
                            [("Zbiór testowy", porownanie_test), ("Walidacja krzyżowa (5 części)", porownanie_cv)]):
    df[MIARY].set_axis(ETYKIETY, axis=1).plot(kind="bar", ax=os_, rot=0)
    os_.set_title(tytul)
    os_.set_ylim(0, 1.15)
    os_.legend(loc="upper center", ncol=4)
    os_.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "porownanie_modeli.png"), dpi=150)
plt.show()

# Krzywe ROC na zbiorze testowym
fig, ax = plt.subplots(figsize=(7, 6))
for nazwa, model in modele.items():
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=nazwa)
ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Klasyfikator losowy")
ax.set_xlabel("1 - specyficzność (odsetek fałszywych alarmów)")
ax.set_ylabel("Czułość")
ax.set_title("Krzywe ROC – zbiór testowy")
ax.legend()
plt.savefig(os.path.join("wykresy", "krzywe_roc.png"), dpi=150)
plt.show()

# Analiza interpretowalności

# Do analizy interpretowalności modelu została wykorzystana biblioteka dalex. 
# Do zbudowania próbki wybrana została losowa próba 1000 klientów ze zbioru uczącego, aby skrócić czas wykonywania
# obliczeń.

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="dalex")
pd.set_option("display.max_columns", 10)

os.makedirs("wykresy", exist_ok=True)

def zapisz_wykres(fig, nazwa):
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5))
    sciezka = os.path.join("wykresy", nazwa)
    fig.write_html(sciezka + ".html")
    try:
        fig.write_image(sciezka + ".png", scale=2)
    except Exception as blad:
        print(f"Nie udało się zapisać {nazwa}.png ({blad}). Zapisano tylko wersję HTML.")
    fig.show()

model_las = siatka_las_losowy.best_estimator_

probka = X_train.sample(1000, random_state=42)
explainer_las = dx.Explainer(model_las, probka, y_train.loc[probka.index], label="Las losowy")

# Ważność zmiennych dla całego modelu
# Grupowanie zmiennych binarnych, celem oceny ważności całej zmiennej
grupy_zmiennych = {
    "Contract": [k for k in X_test.columns if k.startswith("Contract_")],
    "InternetService": [k for k in X_test.columns if k.startswith("InternetService_")],
    "PaymentMethod": [k for k in X_test.columns if k.startswith("PaymentMethod_")],
}
for kolumna in X_test.columns:
    if not any(kolumna in kolumny for kolumny in grupy_zmiennych.values()):
        grupy_zmiennych[kolumna] = [kolumna]

rng = np.random.default_rng(42)
auc_bazowe = roc_auc_score(y_test, model_las.predict_proba(X_test)[:, 1])

spadki = {}
for grupa, kolumny in grupy_zmiennych.items():
    wyniki_grupy = []
    for powtorzenie in range(10):
        X_przestawione = X_test.copy()
        kolejnosc = rng.permutation(len(X_test))
        X_przestawione[kolumny] = X_test[kolumny].values[kolejnosc]
        auc = roc_auc_score(y_test, model_las.predict_proba(X_przestawione)[:, 1])
        wyniki_grupy.append(auc_bazowe - auc)
    spadki[grupa] = wyniki_grupy

waznosc = pd.DataFrame({"spadek_AUC": {g: np.mean(s) for g, s in spadki.items()},
                        "odchylenie": {g: np.std(s) for g, s in spadki.items()}}).sort_values("spadek_AUC")
print(f"AUC na zbiorze testowym: {auc_bazowe:.3f}")
print(waznosc.sort_values("spadek_AUC", ascending=False).round(4).head(12))

najwazniejsze = waznosc.tail(12)
plt.figure(figsize=(8, 5))
plt.barh(najwazniejsze.index, najwazniejsze["spadek_AUC"], xerr=najwazniejsze["odchylenie"], color="tab:blue")
plt.xlabel("Spadek AUC po losowym przestawieniu zmiennej")
plt.title("Las losowy – ważność zmiennych (zbiór testowy)")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "waznosc_zmiennych.png"), dpi=150)
plt.show()

# Wybór trzech klientów do analizy:
#   1) klient, który odszedł, a model ocenił to jako najbardziej prawdopodobne,
#   2) klient, który został, a model ocenił odejście jako najmniej prawdopodobne,
#   3) klient, który odszedł, choć model ocenił to jako mało prawdopodobne (pomyłka modelu).
prawdopodobienstwa = pd.DataFrame({"p_odejscia": model_las.predict_proba(X_test)[:, 1],
                                   "Churn": y_test}, index=X_test.index)
odeszli = prawdopodobienstwa[prawdopodobienstwa["Churn"] == 1]
zostali = prawdopodobienstwa[prawdopodobienstwa["Churn"] == 0]

id_odszedl = odeszli["p_odejscia"].idxmax()
id_zostal = zostali["p_odejscia"].idxmin()
id_pomylka = odeszli["p_odejscia"].idxmin()

klient_odszedl = X_test.loc[[id_odszedl]]
klient_zostal = X_test.loc[[id_zostal]]
klient_pomylka = X_test.loc[[id_pomylka]]

opis_klientow = pd.concat([klient_odszedl, klient_zostal, klient_pomylka]).T
opis_klientow.columns = ["odszedł (trafnie)", "został (trafnie)", "odszedł (pomyłka)"]
print(opis_klientow)
print(prawdopodobienstwa.loc[[id_odszedl, id_zostal, id_pomylka]].round(3))

klienci = [("odszedł (trafnie)", "odszedl", klient_odszedl),
           ("został (trafnie)", "zostal", klient_zostal),
           ("odszedł (pomyłka)", "pomylka", klient_pomylka)]

# Profile ceteris-paribus
zmienne_liczbowe = ["tenure", "MonthlyCharges"]
zmienne_binarne = ["TechSupport", "OnlineSecurity", "PaperlessBilling", "SeniorCitizen"]

# Zmienne binarne przyjmują tylko wartości 0 i 1, więc profile liczymy tylko dla tych dwóch wartości
podzialy_binarne = {zmienna: np.array([0, 1]) for zmienna in zmienne_binarne}

for nazwa, skrot, klient in klienci:
    # zmienne liczbowe
    pcp = explainer_las.predict_profile(new_observation=klient, variables=zmienne_liczbowe)
    zapisz_wykres(pcp.plot(variables=zmienne_liczbowe, show=False,
                           title=f"Profile ceteris-paribus – klient: {nazwa}"),
                  f"cp_liczbowe_{skrot}")

    # zmienne binarne
    pcp_binarne = explainer_las.predict_profile(new_observation=klient, variable_splits=podzialy_binarne)
    zapisz_wykres(pcp_binarne.plot(variables=zmienne_binarne, variable_type="categorical", show=False,
                                   title=f"Profile ceteris-paribus – klient: {nazwa}"),
                  f"cp_binarne_{skrot}")
# Nie liczymy profili dla pojedynczych zmiennych zero-jedynkowych z kodowania Contract, InternetService
# i PaymentMethod, ponieważ zmiana jednej z nich bez zmiany pozostałych tworzyłaby niemożliwego klienta.

# Wykresy częściowej zależności
pdp = explainer_las.model_profile(variables=zmienne_liczbowe, N=300, random_state=42)
zapisz_wykres(pdp.plot(show=False, title="Wykresy częściowej zależności"), "pdp")
zapisz_wykres(pdp.plot(geom="profiles", show=False, title="Profile CP i PDP"), "pdp_profile")

# Grupy: klienci z umową miesięczną i pozostali
pdp_umowa = explainer_las.model_profile(variables=zmienne_liczbowe, groups="Contract_Month-to-month", N=300,
                                        random_state=42)
zapisz_wykres(
    pdp_umowa.plot(geom="profiles", show=False, title="PDP w podziale na rodzaj umowy (1 = umowa miesięczna)"),
    "pdp_umowa")

# Rodzaj internetu: światłowód i pozostali
pdp_internet = explainer_las.model_profile(variables=zmienne_liczbowe, groups="InternetService_Fiber optic",
                                           N=300, random_state=42)
zapisz_wykres(pdp_internet.plot(geom="profiles", show=False,
                                title="PDP w podziale na rodzaj internetu (1 = światłowód)"),
              "pdp_internet")

# Zmienne binarne
pdp_binarne = explainer_las.model_profile(variables=zmienne_binarne, variable_type="categorical",
                                          variable_splits=podzialy_binarne, N=300, random_state=42)
zapisz_wykres(pdp_binarne.plot(show=False, title="Wykresy częściowej zależności – zmienne binarne"),
              "pdp_binarne")

# Wykresy BD
pozostale = [k for k in X_train.columns if k not in ["tenure", "Contract_Month-to-month", "MonthlyCharges"]]
kolejnosc_1 = ["tenure", "Contract_Month-to-month", "MonthlyCharges"] + pozostale
kolejnosc_2 = ["MonthlyCharges", "Contract_Month-to-month", "tenure"] + pozostale

bd1 = explainer_las.predict_parts(new_observation=klient_odszedl, type="break_down", order=kolejnosc_1)
zapisz_wykres(bd1.plot(max_vars=8, show=False, title="Break-down – kolejność: tenure, umowa, opłata"),
              "break_down_1")
bd2 = explainer_las.predict_parts(new_observation=klient_odszedl, type="break_down", order=kolejnosc_2)
zapisz_wykres(bd2.plot(max_vars=8, show=False, title="Break-down – kolejność: opłata, umowa, tenure"),
              "break_down_2")

# Wartości SHAP
for nazwa, skrot, klient in klienci:
    shap = explainer_las.predict_parts(new_observation=klient, type="shap", B=25, random_state=42)
    zapisz_wykres(shap.plot(max_vars=10, show=False, title=f"Wartości SHAP – klient: {nazwa}"),
                  f"shap_{skrot}")
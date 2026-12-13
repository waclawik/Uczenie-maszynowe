import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy import stats
from linearmodels.panel import PooledOLS, PanelOLS, RandomEffects, compare
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
from linearmodels.iv import IV2SLS

# Tworzenie folderu "wykresy"
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("wykresy", exist_ok=True)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

data = pd.read_excel("dane_Wacławik_Zientarska.xlsx", sheet_name="Dane")

# 1. Prezentacja i opis danych

# Podstawowe informacje na temat danych
print(data.head())
print(data.shape)
data.info()

# Pracujemy na kopii danych, aby móc w razie potrzeby wrócić do oryginału.
dane = data.copy()
dane["wojewodztwo"] = dane["wojewodztwo"].str.strip()
dane = dane.sort_values(["wojewodztwo", "rok"]).reset_index(drop=True)

zmienna_y = "bezrobocie"
zmienne_x = ["wynagrodzenie", "pkb_pc", "inwestycje_pc", "regon_10tys", "obciazenie_demogr"]
zmienne = [zmienna_y] + zmienne_x

# Struktura panelu
print("Liczba województw:", dane["wojewodztwo"].nunique())
print("Liczba lat:", dane["rok"].nunique(), f"({dane['rok'].min()}-{dane['rok'].max()})")
print("Liczba obserwacji:", len(dane))
print("Liczba obserwacji dla każdego województwa:", dane.groupby("wojewodztwo").size().unique())
print("Braki:", dane.isna().sum().sum())
# Panel jest zbalansowany - każde województwo ma 14 obserwacji, w zbiorze nie ma braków danych.

# Podstawowe statystyki opisowe
statystyki = dane[zmienne].describe().T
statystyki["wsp_zmiennosci_%"] = dane[zmienne].std() / dane[zmienne].mean() * 100
statystyki["skosnosc"] = dane[zmienne].skew()
statystyki["kurtoza"] = dane[zmienne].kurt()
print(statystyki.round(3).to_string())

fig, osie = plt.subplots(2, 3, figsize=(15, 8))
for os_, kolumna in zip(osie.ravel(), zmienne):
    dane[kolumna].hist(ax=os_, bins=20)
    os_.set_title(kolumna)
    os_.set_ylabel("Liczba obserwacji")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "histogramy.png"), dpi=150)
plt.show()

# Dekompozycja zmienności na zmienność między województwami i w czasie
# Estymator FE korzysta tylko ze zmienności within, dlatego warto sprawdzić jej udział.
dekompozycja = {}
for kolumna in zmienne:
    srednie_woj = dane.groupby("wojewodztwo")[kolumna].transform("mean")
    sd_between = dane.groupby("wojewodztwo")[kolumna].mean().std()
    sd_within = (dane[kolumna] - srednie_woj + dane[kolumna].mean()).std()
    dekompozycja[kolumna] = {"sd_overall": dane[kolumna].std(), "sd_between": sd_between,
                             "sd_within": sd_within,
                             "udzial_within_%": sd_within ** 2 / (sd_between ** 2 + sd_within ** 2) * 100}
print(pd.DataFrame(dekompozycja).T.round(3).to_string())

# Średnie w kolejnych latach i w województwach
print(dane.groupby("rok")[zmienne].mean().round(2).to_string())
print(dane.groupby("wojewodztwo")[zmienne].mean().sort_values(zmienna_y).round(2).to_string())

# Zmiana procentowa między pierwszym a ostatnim rokiem (średnio dla województw)
pierwszy_rok = dane[dane["rok"] == dane["rok"].min()].set_index("wojewodztwo")[zmienne]
ostatni_rok = dane[dane["rok"] == dane["rok"].max()].set_index("wojewodztwo")[zmienne]
print(((ostatni_rok / pierwszy_rok - 1) * 100).mean().round(2))

# Stopa bezrobocia w województwach na tle średniej
srednia_bezrobocie = dane.groupby("rok")[zmienna_y].mean()
fig, osie = plt.subplots(4, 4, figsize=(16, 12), sharex=True, sharey=True)
for os_, (woj, grupa) in zip(osie.ravel(), dane.groupby("wojewodztwo")):
    os_.plot(grupa["rok"], grupa[zmienna_y], label="województwo")
    os_.plot(srednia_bezrobocie.index, srednia_bezrobocie.values, color="grey", linestyle="--",
             label="średnia")
    os_.set_title(woj)
osie[0, 0].legend()
fig.supylabel("Stopa bezrobocia (%)")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "bezrobocie_wojewodztwa.png"), dpi=150)
plt.show()

# Rozkład bezrobocia w kolejnych latach
plt.figure(figsize=(10, 4.5))
dane.boxplot(column=zmienna_y, by="rok", ax=plt.gca())
plt.suptitle("")
plt.title("Stopa bezrobocia według roku")
plt.xlabel("Rok")
plt.ylabel("Stopa bezrobocia (%)")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "boxplot_lata.png"), dpi=150)
plt.show()

# Dynamika zmiennych (średnia z województw, 2010 = 100)
srednie_lata = dane.groupby("rok")[zmienne].mean()
indeks = srednie_lata / srednie_lata.iloc[0] * 100
indeks.plot(figsize=(9, 5))
plt.axhline(100, color="grey", linestyle="--")
plt.title("Dynamika zmiennych (2010 = 100)")
plt.xlabel("Rok")
plt.ylabel("Indeks")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "dynamika_zmiennych.png"), dpi=150)
plt.show()

# Analiza zależności pomiędzy zmiennymi
korelacje = dane[zmienne].corr()
print(korelacje.round(3).to_string())
print(dane[zmienne].corr(method="spearman").round(3).to_string())

# Istotność korelacji ze zmienną objaśnianą (H0: rho = 0)
for kolumna in zmienne_x:
    r, p = stats.pearsonr(dane[kolumna], dane[zmienna_y])
    print(f"{kolumna}: r = {r:.3f}, p-value = {p:.4f}")

plt.figure(figsize=(8, 6))
sns.heatmap(korelacje, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Macierz korelacji Pearsona")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "macierz_korelacji.png"), dpi=150)
plt.show()

# Korelacje w podziale na wymiary panelu
# between - na średnich województw, within - na odchyleniach od średnich województw
odchylenia = dane[zmienne] - dane.groupby("wojewodztwo")[zmienne].transform("mean")
print(pd.DataFrame({"overall": korelacje[zmienna_y],
                    "between": dane.groupby("wojewodztwo")[zmienne].mean().corr()[zmienna_y],
                    "within": odchylenia.corr()[zmienna_y]}).drop(zmienna_y).round(3))

# Zmienne pieniężne są logarytmowane - mają silny trend i prawostronną skośność.
# Parametr przy ln(X) podzielony przez 100 to zmiana bezrobocia w pkt proc. przy wzroście X o 1%.
for kolumna in ["wynagrodzenie", "pkb_pc", "inwestycje_pc"]:
    dane["ln_" + kolumna] = np.log(dane[kolumna])
regresory = ["ln_wynagrodzenie", "ln_pkb_pc", "ln_inwestycje_pc", "regon_10tys", "obciazenie_demogr"]

fig, osie = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
for os_, kolumna in zip(osie.ravel(), regresory):
    sns.regplot(x=dane[kolumna], y=dane[zmienna_y], ax=os_, scatter_kws={"s": 15, "alpha": 0.6},
                line_kws={"color": "tab:orange"})
    os_.set_title(f"{kolumna} (r = {dane[kolumna].corr(dane[zmienna_y]):.2f})")
    os_.set_xlabel("")
osie.ravel()[-1].axis("off")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "wykresy_rozrzutu.png"), dpi=150)
plt.show()

# Współliniowość - VIF > 10 oznacza silną współliniowość
for kolumny in [zmienne_x, regresory]:
    X_vif = add_constant(dane[kolumny])
    vif = pd.Series([variance_inflation_factor(X_vif.values, i) for i in range(1, X_vif.shape[1])],
                    index=kolumny)
    print(vif.round(2), "\n")

# 2. Wybór postaci modelu

# Dane z indeksem (województwo, rok) - format wymagany przez linearmodels
panel = dane.set_index(["wojewodztwo", "rok"])
y = panel[zmienna_y]
X = add_constant(panel[regresory])

# Model regresji łącznej
model_laczny = PooledOLS(y, X).fit()
print(model_laczny)

# Model z efektami ustalonymi (estymator within)
model_fe = PanelOLS(y, X, entity_effects=True).fit()
print(model_fe)

# Test F na łączną nieistotność efektów indywidualnych (podawany w wyniku modelu FE)
print(f"F = {model_fe.f_pooled.stat:.3f}, p-value = {model_fe.f_pooled.pval:.4g}")

# Oszacowane efekty indywidualne województw
efekty = model_fe.estimated_effects.groupby(level=0).first().iloc[:, 0].sort_values()
print(efekty.round(3))

# Model z efektami losowymi (UMNK)
model_re = RandomEffects(y, X).fit()
print(model_re)
print(model_re.variance_decomposition)
print("theta:", model_re.theta.iloc[0, 0].round(4))

# Modele FE i RE z części 2.2-2.3 są jednokierunkowe: zawierają tylko efekty województw.
# Model jednokierunkowy z efektami czasowymi: osobny wyraz wolny dla każdego roku, wspólny dla województw.
model_fe_czas = PanelOLS(y, X, time_effects=True).fit()
print(model_fe_czas)

# Model dwukierunkowy: efekty województw i efekty lat jednocześnie
model_fe_2k = PanelOLS(y, X, entity_effects=True, time_effects=True).fit()
print(model_fe_2k)

# Porównanie wszystkich modeli
modele = {"Model łączny": model_laczny,
          "FE jednokierunkowy": model_fe,
          "RE jednokierunkowy": model_re,
          "FE czasowy": model_fe_czas,
          "FE dwukierunkowy": model_fe_2k}
print(compare(modele, stars=True))

# Efekty czasowe (odchylenia od przeciętnego roku), w panelu zbilansowanym:
# średnia łącznych efektów w danym roku minus średnia ogólna
efekty_laczne = model_fe_2k.estimated_effects.iloc[:, 0]
efekty_czasowe = efekty_laczne.groupby(level="rok").mean() - efekty_laczne.mean()
print(efekty_czasowe.round(3))

efekty_czasowe.plot(kind="bar", figsize=(9, 4.5))
plt.axhline(0, color="grey", linestyle="--")
plt.title("Efekty czasowe w modelu dwukierunkowym")
plt.xlabel("Rok")
plt.ylabel("Efekt [pkt proc.]")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "efekty_czasowe.png"), dpi=150)
plt.show()

# Wybór modelu na podstawie testów

N = panel.index.get_level_values("wojewodztwo").nunique()  # 16 województw
T = panel.index.get_level_values("rok").nunique()          # 14 lat
K = len(regresory)                                          # 5 zmiennych objaśniających

# (1) Test F na istotność efektów indywidualnych: model łączny vs FE
# H0: wszystkie efekty indywidualne = 0 (właściwy model łączny)
F_ind, p_ind = model_fe.f_pooled.stat, model_fe.f_pooled.pval

# (2) Test Breuscha-Pagana (mnożnik Lagrange'a): model łączny vs RE
# H0: wariancja efektów indywidualnych = 0 (właściwy model łączny)
e_p = model_laczny.resids
suma_woj = e_p.groupby(level="wojewodztwo").sum()
LM = N * T / (2 * (T - 1)) * ((suma_woj ** 2).sum() / (e_p ** 2).sum() - 1) ** 2
p_LM = stats.chi2.sf(LM, 1)


# (3) Test Hausmana: FE vs RE
# H0: efekty indywidualne nieskorelowane z regresorami (RE zgodny i efektywny)
def test_hausmana(fe, re):
    wspolne = [k for k in fe.params.index if k != "const"]
    roznica = (fe.params[wspolne] - re.params[wspolne]).values
    V = (fe.cov.loc[wspolne, wspolne] - re.cov.loc[wspolne, wspolne]).values
    H = float(roznica @ np.linalg.inv(V) @ roznica)
    return H, stats.chi2.sf(H, len(wspolne)), np.linalg.eigvalsh(V)


H, p_H, wartosci_wlasne = test_hausmana(model_fe, model_re)
print("Wartości własne macierzy V_FE - V_RE:", wartosci_wlasne.round(4))

# (3a) Odporna wersja testu Hausmana - podejście Mundlaka
# Do modelu dodajemy średnie zmiennych w województwach. H0: parametry przy średnich = 0 (RE właściwy)
srednie = panel[regresory].groupby(level="wojewodztwo").transform("mean").add_prefix("sr_")
X_mundlak = pd.concat([X, srednie], axis=1)
model_mundlak = PooledOLS(y, X_mundlak).fit(cov_type="clustered", cluster_entity=True)
b_sr = model_mundlak.params[srednie.columns].values
V_sr = model_mundlak.cov.loc[srednie.columns, srednie.columns].values
W_m = float(b_sr @ np.linalg.inv(V_sr) @ b_sr)
p_m = stats.chi2.sf(W_m, len(srednie.columns))

# (4) Test F na istotność efektów czasowych: FE jednokierunkowy vs FE dwukierunkowy
# H0: wszystkie efekty czasowe = 0 (wystarczy model jednokierunkowy)
ssr_1k = (model_fe.idiosyncratic.iloc[:, 0] ** 2).sum()
ssr_2k = (model_fe_2k.idiosyncratic.iloc[:, 0] ** 2).sum()
df_2k = N * T - (N - 1) - (T - 1) - K - 1
F_czas = ((ssr_1k - ssr_2k) / (T - 1)) / (ssr_2k / df_2k)
p_czas = stats.f.sf(F_czas, T - 1, df_2k)

# (4a) Efekty czasowe bez efektów indywidualnych: model łączny vs FE czasowy
F_czas_l, p_czas_l = model_fe_czas.f_pooled.stat, model_fe_czas.f_pooled.pval

# Tabela zbiorcza testów
testy = pd.DataFrame({
    "porównanie": ["łączny vs FE", "łączny vs RE", "FE vs RE", "FE vs RE (odporny)",
                   "łączny vs FE czasowy", "FE jednokier. vs dwukier."],
    "statystyka": [F_ind, LM, H, W_m, F_czas_l, F_czas],
    "p-value": [p_ind, p_LM, p_H, p_m, p_czas_l, p_czas]},
    index=["F (efekty indywidualne)", "Breusch-Pagan LM", "Hausman", "Mundlak",
           "F (efekty czasowe, bez indyw.)", "F (efekty czasowe)"])
testy["decyzja"] = np.where(testy["p-value"] < 0.05, "odrzucamy H0", "brak podstaw do odrzucenia H0")
print(testy.to_string(formatters={"statystyka": "{:.3f}".format, "p-value": "{:.4g}".format}))
# Wniosek: efekty indywidualne istotne (F, LM), FE lepszy od RE (Hausman, Mundlak),
# efekty czasowe istotne (F) -> wybieramy model FE dwukierunkowy.

# 3. Ostateczny dobór zmiennych

# 3.1 Model bazowy: FE dwukierunkowy (efekty województw + efekty lat) ze wszystkimi zmiennymi.
# Błędy standardowe Driscolla-Kraaya (cov_type="kernel") - odporne na autokorelację,
# heteroskedastyczność i zależność przekrojową, więc p-value są wiarygodne przy doborze zmiennych.
model_2k = PanelOLS(y, X, entity_effects=True, time_effects=True).fit(cov_type="kernel")
print(model_2k)


# 3.2 Współliniowość w wymiarze, z którego korzysta model dwukierunkowy.
# Model FE dwukierunkowy usuwa średnią województwa i średnią roku, więc liczy się
# współliniowość zmiennych po takim przekształceniu, a nie na surowych danych (VIF z części 1).
def odchylenia_2kier(df):
    sr_woj = df.groupby(level="wojewodztwo").transform("mean")  # średnia danego województwa
    sr_rok = df.groupby(level="rok").transform("mean")          # średnia danego roku
    return df - sr_woj - sr_rok + df.mean()                     # x_it - x_i. - x_.t + x_..


odch_2k = odchylenia_2kier(panel[regresory])
kor_2k = odch_2k.corr()
print(kor_2k.round(3).to_string())

# VIF = elementy diagonalne odwrotności macierzy korelacji zmiennych objaśniających
vif_2k = pd.Series(np.diag(np.linalg.inv(kor_2k.values)), index=regresory)
print(vif_2k.round(2))

# Jaka część zmienności zmiennej zostaje po usunięciu efektów województw i lat (w %)
print((odch_2k.std() / panel[regresory].std() * 100).round(1))


# 3.3 Eliminacja a posteriori: usuwamy po kolei zmienną z najwyższym p-value > 0,05.
def eliminacja(y, X, alfa=0.05):
    zmienne = [k for k in X.columns if k != "const"]
    krok = 1
    while True:
        model = PanelOLS(y, X[["const"] + zmienne], entity_effects=True,
                         time_effects=True).fit(cov_type="kernel")
        p = model.pvalues.drop("const")
        print(f"\nKrok {krok}:")
        print(pd.DataFrame({"parametr": model.params.drop("const"), "p-value": p}).round(4).to_string())
        if p.max() <= alfa:
            print("Wszystkie zmienne istotne - koniec eliminacji.")
            return model, zmienne
        print(f"Usuwamy: {p.idxmax()} (p = {p.max():.4f})")
        zmienne.remove(p.idxmax())
        krok += 1


model_A, zmienne_A = eliminacja(y, X)


# 3.4 Weryfikacja merytoryczna: wariant bez PKB per capita (dodatni znak, sprzeczny z teorią).
zmienne_B = [z for z in zmienne_A if z != "ln_pkb_pc"]
model_B = PanelOLS(y, add_constant(panel[zmienne_B]), entity_effects=True,
                   time_effects=True).fit(cov_type="kernel")
print(compare({"Po eliminacji": model_A, "Bez PKB": model_B}, stars=True))

# 3.5 Model po doborze zmiennych
model_final = model_A
zmienne_final = zmienne_A
X_final = add_constant(panel[zmienne_final])
print(model_final)

# 4. Weryfikacja modelu

# Funkcje pomocnicze
# Dla FE i RE testujemy reszty idiosynkratyczne, czyli po usunięciu efektów (indywidualnych i czasowych).
def reszty(model):
    if hasattr(model, "idiosyncratic"):
        return model.idiosyncratic.iloc[:, 0]
    return model.resids


def opoznienie(seria, k=1):
    return seria.groupby(level=0).shift(k)


def test_wooldridge(y, X):
    # Regresja w pierwszych różnicach, następnie reszty regresowane na resztach opóźnionych.
    # Przy braku autokorelacji współczynnik wynosi -0,5.
    X_ = X.drop(columns="const")
    roznice = pd.concat([y.groupby(level=0).diff().rename("dy"), X_.groupby(level=0).diff()], axis=1).dropna()
    r = OLS(roznice["dy"], roznice[X_.columns]).fit().resid
    d = pd.concat([r.rename("r"), opoznienie(r).rename("r_lag")], axis=1).dropna()
    grupy = pd.factorize(d.index.get_level_values(0))[0]
    pomocnicza = OLS(d["r"], d[["r_lag"]]).fit(cov_type="cluster", cov_kwds={"groups": grupy})
    F = ((pomocnicza.params["r_lag"] + 0.5) / pomocnicza.bse["r_lag"]) ** 2
    n = len(np.unique(grupy))
    return F, stats.f.sf(F, 1, n - 1)


def test_breusch_godfrey(model, X):
    e = reszty(model).rename("e")
    d = pd.concat([e, X.drop(columns="const"), opoznienie(e).rename("e_lag")], axis=1).dropna()
    pomocnicza = OLS(d["e"], add_constant(d.drop(columns="e"))).fit()
    LM = pomocnicza.nobs * pomocnicza.rsquared
    return LM, stats.chi2.sf(LM, 1)


def statystyka_dw(model):
    e = reszty(model)
    return ((e - opoznienie(e)).dropna() ** 2).sum() / (e ** 2).sum()


def test_wald_grupowy(model):
    # Zmodyfikowany test Walda (xttest3 w Stata)
    e2 = reszty(model) ** 2
    grupy = e2.groupby(level=0)
    sigma_i, T_i = grupy.mean(), grupy.size()
    V_i = grupy.apply(lambda s: ((s - s.mean()) ** 2).sum()) / (T_i * (T_i - 1))
    W = ((sigma_i - e2.mean()) ** 2 / V_i).sum()
    return W, stats.chi2.sf(W, len(sigma_i))


def test_pesaran_cd(model):
    e = reszty(model).unstack(level=0)
    T, N = e.shape
    rho = e.corr().values[np.triu_indices(N, k=1)]
    CD = np.sqrt(2 * T / (N * (N - 1))) * rho.sum()
    return CD, 2 * stats.norm.sf(abs(CD))


def diagnostyka(model, y, X):
    e = reszty(model)
    X_ = X.loc[e.index]
    wyniki = {
        "Wooldridge (autokorelacja)": test_wooldridge(y, X),
        "Breusch-Godfrey (autokorelacja)": test_breusch_godfrey(model, X),
        "Durbin-Watson panelowy": (statystyka_dw(model), np.nan),
        "Breusch-Pagan (heteroskedastyczność)": het_breuschpagan(e.values, X_.values, robust=True)[:2],
        "White (heteroskedastyczność)": het_white(e.values, X_.values)[:2],
        "Wald (heterosk. grupowa)": test_wald_grupowy(model),
        "Jarque-Bera (normalność)": tuple(stats.jarque_bera(e)),
        "Shapiro-Wilk (normalność)": tuple(stats.shapiro(e)),
        "Pesaran CD (zależność przekrojowa)": test_pesaran_cd(model),
    }
    tabela = pd.DataFrame(wyniki, index=["statystyka", "p-value"]).T
    tabela["decyzja"] = np.where(tabela["p-value"] < 0.05, "odrzucamy H0", "brak podstaw do odrzucenia H0")
    tabela.loc[tabela["p-value"].isna(), "decyzja"] = ""
    return tabela


# 4.1-4.3 Testy autokorelacji, heteroskedastyczności i normalności
# Testy dla każdego modelu
# Autokorelacja: H0 - brak autokorelacji 1. rzędu
# Heteroskedastyczność: H0 - homoskedastyczność (w teście Walda: jednakowa wariancja w województwach)
# Normalność: H0 - reszty mają rozkład normalny
# Pesaran CD: H0 - brak korelacji reszt między województwami
for nazwa, model in modele.items():
    print(f"\n{nazwa}")
    print(diagnostyka(model, y, X).round(4).to_string())
    e = reszty(model)
    print("Autokorelacja reszt rzędu 1:", round(e.corr(opoznienie(e)), 3))
    print("Skośność reszt:", round(stats.skew(e), 3), " Kurtoza reszt:", round(stats.kurtosis(e, fisher=False), 3))

# Histogramy reszt, wykresy Q-Q i reszty względem wartości dopasowanych
fig, osie = plt.subplots(len(modele), 3, figsize=(15, 4 * len(modele)))
for wiersz, (nazwa, model) in zip(osie, modele.items()):
    e = reszty(model)
    dopasowane = y.loc[e.index] - e  # wartości dopasowane razem z efektami
    wiersz[0].hist(e, bins=25)
    wiersz[0].set_title(f"{nazwa} - histogram reszt")
    stats.probplot(e, dist="norm", plot=wiersz[1])
    wiersz[1].set_title(f"{nazwa} - wykres Q-Q")
    wiersz[1].set_xlabel("Kwantyle teoretyczne")
    wiersz[1].set_ylabel("Kwantyle reszt")
    wiersz[2].scatter(dopasowane, e, s=10)
    wiersz[2].axhline(0, color="grey", linestyle="--")
    wiersz[2].set_title(f"{nazwa} - reszty a wartości dopasowane")
    wiersz[2].set_xlabel("Wartości dopasowane")
    wiersz[2].set_ylabel("Reszty")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "reszty_diagnostyka.png"), dpi=150)
plt.show()

# Reszty w czasie - wizualizacja autokorelacji
reszty_fe = reszty(model_fe).unstack(level=0)
reszty_fe.plot(figsize=(10, 5), legend=False, alpha=0.4, color="tab:blue")
linia_srednia, = plt.plot(reszty_fe.index, reszty_fe.mean(axis=1), color="tab:orange",
                          linewidth=2.5, label="średnia")
plt.axhline(0, color="grey", linestyle="--")
plt.title("Reszty modelu FE w czasie (linie: województwa)")
plt.xlabel("Rok")
plt.ylabel("Reszta")
plt.legend(handles=[linia_srednia])
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "reszty_w_czasie_FE.png"), dpi=150)
plt.show()

# Odchylenie standardowe reszt w województwach - heteroskedastyczność grupowa
reszty(model_fe).groupby(level=0).std().sort_values().plot(kind="barh", figsize=(8, 6))
plt.axvline(reszty(model_fe).std(), color="grey", linestyle="--")
plt.title("Odchylenie standardowe reszt modelu FE w województwach")
plt.xlabel("Odchylenie standardowe reszt")
plt.ylabel("")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "wariancja_reszt_FE.png"), dpi=150)
plt.show()

# Weryfikacja modelu po doborze zmiennych
# Uwaga: model po doborze zmiennych ma inne zmienne, więc do testów podajemy X_final, a nie X.
print("\nModel po doborze zmiennych (FE dwukierunkowy)")
print(diagnostyka(model_final, y, X_final).round(4).to_string())
e_final = reszty(model_final)
print("Autokorelacja reszt rzędu 1:", round(e_final.corr(opoznienie(e_final)), 3))
print("Skośność reszt:", round(stats.skew(e_final), 3),
      " Kurtoza reszt:", round(stats.kurtosis(e_final, fisher=False), 3))

# Porównanie p-value testów: FE jednokierunkowy (część 2) a model po doborze zmiennych
porownanie = pd.concat({"FE jednokierunkowy": diagnostyka(model_fe, y, X)["p-value"],
                        "FE dwukierunkowy (po doborze zmiennych)": diagnostyka(model_final, y, X_final)["p-value"]},
                       axis=1)
print(porownanie.round(4).to_string())

# Zestawienie wyników testów dla wszystkich modeli (tabele w częściach 4.1-4.3)
# Model po doborze zmiennych ma inne zmienne, więc testujemy go z X_final.
modele_testy = {nazwa: (model, X) for nazwa, model in modele.items()}
modele_testy["Po doborze zmiennych"] = (model_final, X_final)

statystyki_testow, pvalue_testow, opis_reszt = {}, {}, {}
for nazwa, (model, X_) in modele_testy.items():
    tabela = diagnostyka(model, y, X_)
    statystyki_testow[nazwa] = tabela["statystyka"]
    pvalue_testow[nazwa] = tabela["p-value"]
    e = reszty(model)
    opis_reszt[nazwa] = {"rho": e.corr(opoznienie(e)), "skosnosc": stats.skew(e),
                         "kurtoza": stats.kurtosis(e, fisher=False)}
print(pd.DataFrame(statystyki_testow).T.round(4).to_string())
print(pd.DataFrame(pvalue_testow).T.round(4).to_string())
print(pd.DataFrame(opis_reszt).T.round(3).to_string())

# Wykresy reszt modelu po doborze zmiennych
dopasowane_final = y.loc[e_final.index] - e_final  # wartości dopasowane razem z efektami
fig, osie = plt.subplots(1, 3, figsize=(15, 4.5))
osie[0].hist(e_final, bins=25)
osie[0].set_title("Histogram reszt")
stats.probplot(e_final, dist="norm", plot=osie[1])
osie[1].set_title("Wykres Q-Q")
osie[1].set_xlabel("Kwantyle teoretyczne")
osie[1].set_ylabel("Kwantyle reszt")
osie[2].scatter(dopasowane_final, e_final, s=10)
osie[2].axhline(0, color="grey", linestyle="--")
osie[2].set_title("Reszty a wartości dopasowane")
osie[2].set_xlabel("Wartości dopasowane")
osie[2].set_ylabel("Reszty")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "reszty_po_doborze.png"), dpi=150)
plt.show()

# Reszty w czasie - czy wspólne szoki zniknęły po dodaniu efektów czasowych
reszty_final = e_final.unstack(level=0)
reszty_final.plot(figsize=(10, 5), legend=False, alpha=0.4, color="tab:blue")
linia_srednia, = plt.plot(reszty_final.index, reszty_final.mean(axis=1), color="tab:orange",
                          linewidth=2.5, label="średnia")
plt.axhline(0, color="grey", linestyle="--")
plt.title("Reszty modelu po doborze zmiennych w czasie (linie: województwa)")
plt.xlabel("Rok")
plt.ylabel("Reszta")
plt.legend(handles=[linia_srednia])
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "reszty_w_czasie_po_doborze.png"), dpi=150)
plt.show()

# Odchylenie standardowe reszt w województwach
e_final.groupby(level=0).std().sort_values().plot(kind="barh", figsize=(8, 6))
plt.axvline(e_final.std(), color="grey", linestyle="--")
plt.title("Odchylenie standardowe reszt modelu po doborze zmiennych\nw województwach")
plt.xlabel("Odchylenie standardowe reszt")
plt.ylabel("")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "wariancja_reszt_po_doborze.png"), dpi=150)
plt.show()

# Eliminacja autokorelacji i heteroskedastyczności

# Eliminacja autokorelacji 1. rzędu

# Krok 1: współczynnik autokorelacji rho osobno dla każdego województwa.
# Reszty regresujemy na resztach opóźnionych o rok, bez wyrazu wolnego (res ~ -1 + res_lag).
def wsp_autokorelacji(e):
    d = pd.concat([e.rename("res"), e.shift(1).rename("res_lag")], axis=1).dropna()
    return OLS(d["res"], d[["res_lag"]]).fit().params["res_lag"]


rho_woj = e_final.groupby(level="wojewodztwo").apply(wsp_autokorelacji)
print(rho_woj.round(3).sort_values().to_string())

# Dla porównania: rho z osobnych regresji MNK dla każdego województwa.
# Przy 14 obserwacjach i 5 parametrach osobna regresja dopasowuje się do trendu województwa i zaniża rho.
def rho_osobna_regresja(df):
    r = OLS(df[zmienna_y], add_constant(df[zmienne_final])).fit().resid
    d = pd.concat([r.rename("res"), r.shift(1).rename("res_lag")], axis=1).dropna()
    return OLS(d["res"], d[["res_lag"]]).fit().params["res_lag"]


rho_osobne = panel.groupby(level="wojewodztwo").apply(rho_osobna_regresja)
print("rho z osobnych regresji (średnio):", round(rho_osobne.mean(), 3),
      " | rho z reszt modelu panelowego (średnio):", round(rho_woj.mean(), 3))

# |rho| musi być mniejsze od 1 (proces AR(1) stacjonarny), więc ucinamy wartości do przedziału [-0,99; 0,99]
rho_woj = rho_woj.clip(-0.99, 0.99)

# Krok 2: przekształcenie zmiennych: z_it - rho_i * z_i,t-1 (dla y, każdej zmiennej X i zmiennych zero-jedynkowych lat).
# Efekt czasowy po przekształceniu to lambda_t - rho_i * lambda_{t-1} - zależy od rho_i, więc nie jest wspólny
# dla województw. Dlatego lata wchodzą jako zmienne zero-jedynkowe przekształcone tak samo jak X.
# Rok 2010 pomijamy (suma wszystkich przekształconych dummy = 1 - rho_i, czyli współliniowość z efektami województw).
# Pierwszy rok (2010) nie ma poprzednika, więc wypada z próby.
kolumny = [zmienna_y] + zmienne_final
lata_d = pd.get_dummies(panel.index.get_level_values("rok"), prefix="rok", dtype=float)
lata_d.index = panel.index
dummy_lat = list(lata_d.columns[1:])
baza = pd.concat([panel[kolumny], lata_d], axis=1)
rho_obs = panel.index.get_level_values("wojewodztwo").map(rho_woj).to_numpy()
opoznione = baza.groupby(level="wojewodztwo").shift(1)
dane_ar = (baza - opoznione.mul(rho_obs, axis=0)).dropna()

y_ar = dane_ar[zmienna_y]
X_ar = dane_ar[zmienne_final + dummy_lat]          # stałej nie dodajemy - pochłaniają ją efekty województw
X_ar_diag = add_constant(dane_ar[zmienne_final])   # tylko do funkcji diagnostyka(), która wymaga kolumny "const"

# Krok 3: ponowne oszacowanie modelu na przekształconych zmiennych
model_ar = PanelOLS(y_ar, X_ar, entity_effects=True).fit()
print(model_ar)
print("\nModel po eliminacji autokorelacji")
print(diagnostyka(model_ar, y_ar, X_ar_diag).round(4).to_string())
e_ar = reszty(model_ar)
print("Autokorelacja reszt rzędu 1:", round(e_ar.corr(opoznienie(e_ar)), 3))

# Eliminacja heteroskedastyczności - ważona MNK (WMNK)

# Krok 1: kwadraty reszt i wariancja reszt w każdym województwie
r2 = e_ar ** 2
wariancja_woj = r2.groupby(level="wojewodztwo").transform("mean")
print(r2.groupby(level="wojewodztwo").mean().round(3).sort_values().to_string())

# Krok 2: podzielenie zmiennych przez pierwiastek z wariancji i ponowne oszacowanie modelu.
# Argument weights = 1 / wariancja robi dokładnie to samo co podzielenie y, X (w tym dummy lat)
# przez pierwiastek z wariancji województwa.
wagi = 1 / wariancja_woj
model_wmnk = PanelOLS(y_ar, X_ar, entity_effects=True, weights=wagi).fit()
print(model_wmnk)


# Sprawdzenie na resztach standaryzowanych (reszta podzielona przez pierwiastek z wariancji województwa)
def test_wald_grupowy_reszty(e):
    e2 = e ** 2
    grupy = e2.groupby(level=0)
    sigma_i, T_i = grupy.mean(), grupy.size()
    V_i = grupy.apply(lambda s: ((s - s.mean()) ** 2).sum()) / (T_i * (T_i - 1))
    W = ((sigma_i - e2.mean()) ** 2 / V_i).sum()
    return W, stats.chi2.sf(W, len(sigma_i))


e_wmnk = reszty(model_wmnk)
e_std = e_wmnk * np.sqrt(wagi)
W_surowe, p_surowe = test_wald_grupowy_reszty(e_wmnk)
W_std, p_std = test_wald_grupowy_reszty(e_std)
print("\nModel po eliminacji autokorelacji i heteroskedastyczności")
print(f"Wald (reszty surowe):         W = {W_surowe:.2f}, p-value = {p_surowe:.4g}")
print(f"Wald (reszty standaryzowane): W = {W_std:.2f}, p-value = {p_std:.4g}")
print("Autokorelacja reszt rzędu 1:", round(e_std.corr(opoznienie(e_std)), 3))
print("Jarque-Bera:", tuple(round(v, 4) for v in stats.jarque_bera(e_std)),
      " Shapiro-Wilk:", tuple(round(v, 4) for v in stats.shapiro(e_std)))

# Porównanie modeli
# Resztkowa autokorelacja po przekształceniach nie jest zerowa, dlatego dla porównania model WMNK szacujemy też z błędami Driscolla-Kraaya.
model_wmnk_dk = PanelOLS(y_ar, X_ar, entity_effects=True,
                         weights=wagi).fit(cov_type="kernel")
print(compare({"Model po doborze zmiennych (D-K)": model_final,
               "Po eliminacji autokorelacji": model_ar,
               "WMNK": model_wmnk,
               "WMNK (D-K)": model_wmnk_dk}, stars=True))


# 5. Prezentacja ostatecznej postaci modelu i jego ocena

model_ostateczny = model_wmnk
b = model_ostateczny.params[zmienne_final]  # tylko zmienne objaśniające (bez dummy lat i stałej)

# Postać modelu
rownanie = "bezrobocie_it = " + " ".join(f"{v:+.4f}*{k}_it" for k, v in b.items()) + " + u_i + lambda_t + e_it"
print(rownanie)


# 5.1 Ocena istotności zmiennych
def gwiazdki(p):
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.1:
        return "*"
    return ""


przedzialy = model_ostateczny.conf_int()
tabela_param = pd.DataFrame({
    "parametr": model_ostateczny.params,
    "błąd std.": model_ostateczny.std_errors,
    "t": model_ostateczny.tstats,
    "p-value": model_ostateczny.pvalues,
    "dolna 95%": przedzialy["lower"],
    "górna 95%": przedzialy["upper"]}).loc[zmienne_final]
tabela_param["istotność"] = tabela_param["p-value"].apply(gwiazdki)
print(tabela_param.round(4).to_string())
print("*** p < 0,01; ** p < 0,05; * p < 0,1")

# Test Walda łącznej istotności zmiennych objaśniających (H0: wszystkie 4 parametry = 0).
# Model zawiera też zmienne zero-jedynkowe lat, dlatego test obejmuje tylko zmienne objaśniające.
F = model_ostateczny.wald_test(formula=", ".join(f"{z} = 0" for z in zmienne_final))
print(f"Test Walda: W = {F.stat:.3f}, chi2({len(zmienne_final)}), p-value = {F.pval:.4g}")

# 5.2 Ocena współczynnika determinacji
# R² z modelu dotyczy przekształconych (ważonych) zmiennych. Aby ocenić dopasowanie do
# rzeczywistej stopy bezrobocia, stosujemy oszacowane parametry do danych oryginalnych
# i wyznaczamy efekty województw i lat jako średnie reszt.
reszta_bez_efektow = y - panel[zmienne_final] @ b
e_oryg = odchylenia_2kier(reszta_bez_efektow)  # reszty po usunięciu efektów województw i lat
dopasowane_oryg = y - e_oryg

R2_ogolny = 1 - (e_oryg ** 2).sum() / ((y - y.mean()) ** 2).sum()
R2_within = 1 - (e_oryg ** 2).sum() / (odchylenia_2kier(y) ** 2).sum()
RMSE = np.sqrt((e_oryg ** 2).mean())
print(f"R² modelu (zmienne przekształcone): {model_ostateczny.rsquared:.4f}")
print(f"R² ogólny (dane oryginalne, z efektami): {R2_ogolny:.4f}")
print(f"R² within (po usunięciu efektów województw i lat): {R2_within:.4f}")
print(f"Średni błąd dopasowania (RMSE): {RMSE:.3f} pkt proc.")

# 5.3 Interpretacja parametrów
opis = {"ln_wynagrodzenie": ("wzrost wynagrodzenia o 1%", 0.01),
        "ln_pkb_pc": ("wzrost PKB per capita o 1%", 0.01),
        "ln_inwestycje_pc": ("wzrost nakładów inwestycyjnych o 1%", 0.01),
        "regon_10tys": ("wzrost o 100 podmiotów na 10 tys. ludności", 100),
        "obciazenie_demogr": ("wzrost o 1 osobę na 100 osób w wieku produkcyjnym", 1)}
interpretacja = pd.DataFrame({
    "zmiana zmiennej": [opis[z][0] for z in b.index],
    "zmiana bezrobocia [pkt proc.]": [b[z] * opis[z][1] for z in b.index],
    "istotność": tabela_param["istotność"]}, index=b.index)
print(interpretacja.round(4).to_string())

# 5.4 Efekty województw i lat (w pkt proc., odchylenia od średniej)
efekty_woj = reszta_bez_efektow.groupby(level="wojewodztwo").mean() - reszta_bez_efektow.mean()
efekty_lat = reszta_bez_efektow.groupby(level="rok").mean() - reszta_bez_efektow.mean()
print(efekty_woj.sort_values().round(3).to_string())
print(efekty_lat.round(3).to_string())

fig, osie = plt.subplots(1, 2, figsize=(15, 5.5))
efekty_woj.sort_values().plot(kind="barh", ax=osie[0])
osie[0].axvline(0, color="grey", linestyle="--")
osie[0].set_title("Efekty województw w modelu ostatecznym")
osie[0].set_xlabel("Efekt [pkt proc.]")
osie[0].set_ylabel("")
efekty_lat.plot(kind="bar", ax=osie[1])
osie[1].axhline(0, color="grey", linestyle="--")
osie[1].set_title("Efekty czasowe w modelu ostatecznym")
osie[1].set_xlabel("Rok")
osie[1].set_ylabel("Efekt [pkt proc.]")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "efekty_model_ostateczny.png"), dpi=150)
plt.show()

# 5.5 Wartości rzeczywiste a dopasowane w województwach
fig, osie = plt.subplots(4, 4, figsize=(16, 12), sharex=True, sharey=True)
for os_, (woj, rzeczywiste) in zip(osie.ravel(), y.groupby(level="wojewodztwo")):
    lata = rzeczywiste.index.get_level_values("rok")
    os_.plot(lata, rzeczywiste.values, label="rzeczywiste")
    os_.plot(lata, dopasowane_oryg.loc[woj].values, linestyle="--", label="dopasowane")
    os_.set_title(woj)
osie[0, 0].legend()
fig.supylabel("Stopa bezrobocia (%)")
plt.tight_layout()
plt.savefig(os.path.join("wykresy", "rzeczywiste_dopasowane.png"), dpi=150)
plt.show()


# 6. Model dynamiczny

# 6.1 Zmienna opóźniona: bezrobocie z poprzedniego roku w tym samym województwie
panel_dyn = panel.copy()
panel_dyn["bezrobocie_lag"] = panel_dyn.groupby(level="wojewodztwo")[zmienna_y].shift(1)
panel_dyn = panel_dyn.dropna(subset=["bezrobocie_lag"])

y_dyn = panel_dyn[zmienna_y]
x_dyn = add_constant(panel_dyn[["bezrobocie_lag"] + zmienne_final])

# 6.2 Model FE dwukierunkowy z opóźnionym bezrobociem (błędy klastrowane po województwach)
model_dyn = PanelOLS(y_dyn, x_dyn, entity_effects=True, time_effects=True).fit(cov_type="clustered", cluster_entity=True)
print(model_dyn)

# Diagnostyka reszt modelu dynamicznego
# Gdy wśród zmiennych jest opóźniona zmienna objaśniana, test Wooldridge'a nie jest poprawny,
# a statystyka Durbina-Watsona jest obciążona w stronę 2. Autokorelację badamy testem Breuscha-Godfreya.
e_dyn = reszty(model_dyn)
print("\nModel dynamiczny - diagnostyka reszt")
print("Autokorelacja reszt rzędu 1:", round(e_dyn.corr(opoznienie(e_dyn)), 3))
print("Breusch-Godfrey: LM = {:.3f}, p-value = {:.4f}".format(*test_breusch_godfrey(model_dyn, x_dyn)))
print("Wald (heterosk. grupowa): W = {:.2f}, p-value = {:.4g}".format(*test_wald_grupowy(model_dyn)))
print("Jarque-Bera: JB = {:.3f}, p-value = {:.4f}".format(*stats.jarque_bera(e_dyn)))
print("Shapiro-Wilk: W = {:.4f}, p-value = {:.4f}".format(*stats.shapiro(e_dyn)))
print("Pesaran CD: CD = {:.3f}, p-value = {:.4f}".format(*test_pesaran_cd(model_dyn)))

# 6.3 Estymator Andersona-Hsiao: pierwsze różnice + zmienna instrumentalna
# Różnice usuwają efekty województw. Zmianę bezrobocia z poprzedniego roku (zmienna endogeniczna)
# instrumentujemy poziomem bezrobocia sprzed dwóch lat.
roznice = panel[[zmienna_y] + zmienne_final].groupby(level="wojewodztwo").diff().add_prefix("d_")
roznice["d_bezrobocie_lag"] = roznice.groupby(level="wojewodztwo")["d_" + zmienna_y].shift(1)
roznice["bezrobocie_lag2"] = panel.groupby(level="wojewodztwo")[zmienna_y].shift(2)
dane_ah = roznice.dropna()  # wypadają lata 2010 i 2011


# Efekty czasowe jako zmienne zero-jedynkowe lat (pierwszy rok pominięty, bo jest stała)
lata = pd.get_dummies(dane_ah.index.get_level_values("rok"), prefix="rok",
                      drop_first=True, dtype=float)
lata.index = dane_ah.index

y_ah = dane_ah["d_" + zmienna_y]
egzogeniczne_ah = add_constant(pd.concat([dane_ah[["d_" + z for z in zmienne_final]], lata], axis=1))
endogeniczna_ah = dane_ah[["d_bezrobocie_lag"]]
instrument_ah = dane_ah[["bezrobocie_lag2"]]
klastry = pd.Series(pd.factorize(dane_ah.index.get_level_values("wojewodztwo"))[0], index=dane_ah.index)

model_ah = IV2SLS(y_ah, egzogeniczne_ah, endogeniczna_ah,
                  instrument_ah).fit(cov_type="clustered", clusters=klastry)
print(model_ah.summary)

# Siła instrumentu (pierwszy etap): F > 10 oznacza wystarczająco silny instrument
print(model_ah.first_stage.diagnostics)

# Egzogeniczność instrumentu: bezrobocie z t-2 jest dobrym instrumentem, gdy składnik losowy w poziomach
# nie jest autokorelowany. Wtedy reszty w pierwszych różnicach mają autokorelację 1. rzędu (ok. -0,5),
# ale nie mają autokorelacji 2. rzędu. H0: brak autokorelacji rzędu k reszt w różnicach.
e_ah = pd.Series(model_ah.resids.values, index=dane_ah.index, name="e")
for k in (1, 2):
    d = pd.concat([e_ah, opoznienie(e_ah, k).rename("e_lag")], axis=1).dropna()
    grupy_k = pd.factorize(d.index.get_level_values(0))[0]
    test_k = OLS(d["e"], d[["e_lag"]]).fit(cov_type="cluster", cov_kwds={"groups": grupy_k})
    print(f"AR({k}) reszt w różnicach: rho = {d['e'].corr(d['e_lag']):.3f}, "
          f"t = {test_k.tvalues.iloc[0]:.3f}, p-value = {test_k.pvalues.iloc[0]:.4f}")

# 6.4 Porównanie: model statyczny, FE dynamiczny, Anderson-Hsiao
nazwy = {"bezrobocie_lag": "bezrobocie_lag", "d_bezrobocie_lag": "bezrobocie_lag"}
nazwy.update({"d_" + z: z for z in zmienne_final})
wiersze = ["bezrobocie_lag"] + zmienne_final

def kolumna(model):
    p = model.params.rename(index=nazwy)
    pv = model.pvalues.rename(index=nazwy)
    return pd.Series({w: f"{p[w]:.4f}{gwiazdki(pv[w])}" if w in p.index else "" for w in wiersze})

porownanie_dyn = pd.DataFrame({"Statyczny FE 2k (D-K)": kolumna(model_final),
                               "Dynamiczny FE 2k": kolumna(model_dyn),
                               "Anderson-Hsiao": kolumna(model_ah)})
porownanie_dyn.loc["liczba obserwacji"] = [model_final.nobs, model_dyn.nobs, model_ah.nobs]
print(porownanie_dyn.to_string())
print("*** p < 0,01; ** p < 0,05; * p < 0,1")

# 6.5 Efekty krótko- i długookresowe (model FE dynamiczny)
gamma = model_dyn.params["bezrobocie_lag"]
efekty_dyn = pd.DataFrame({
    "krótkookresowy": model_dyn.params[zmienne_final],
    "długookresowy": model_dyn.params[zmienne_final] / (1 - gamma),
    "p-value": model_dyn.pvalues[zmienne_final]})
print(f"gamma = {gamma:.4f}, mnożnik długookresowy 1/(1-gamma) = {1 / (1 - gamma):.2f}")
print(efekty_dyn.round(4).to_string())
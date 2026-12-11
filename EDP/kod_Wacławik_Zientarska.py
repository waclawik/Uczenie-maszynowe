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

# Dekompozycja zmienności na zmienność między województwami (between) i w czasie (within)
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

    modele = {"Model łączny": model_laczny, "FE": model_fe, "RE": model_re}
    print(compare(modele, stars=True))


    # Model jednokierunkowy i dwukierunkowy - Kasia
    # Nowe modele dopisz do słownika "modele" - testy z części 4 policzą się wtedy też dla nich.

    # Wybór modelu na podstawie testów - Kasia

    # 3. Ostateczny dobór zmiennych - Kasia

    # 4. Weryfikacja modelu

    # Funkcje pomocnicze
    # Dla FE i RE testujemy reszty idiosynkratyczne, czyli po usunięciu efektu indywidualnego.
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
    fig, osie = plt.subplots(3, 3, figsize=(15, 12))
    for wiersz, (nazwa, model) in zip(osie, modele.items()):
        e = reszty(model)
        wiersz[0].hist(e, bins=25)
        wiersz[0].set_title(f"{nazwa} - histogram reszt")
        stats.probplot(e, dist="norm", plot=wiersz[1])
        wiersz[1].set_title(f"{nazwa} - wykres Q-Q")
        wiersz[2].scatter(model.fitted_values.iloc[:, 0].loc[e.index], e, s=10)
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
    plt.plot(reszty_fe.index, reszty_fe.mean(axis=1), color="tab:orange", linewidth=2.5, label="średnia")
    plt.axhline(0, color="grey", linestyle="--")
    plt.title("Reszty modelu FE w czasie (linie: województwa)")
    plt.xlabel("Rok")
    plt.ylabel("Reszta")
    plt.legend()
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

    # Eliminacja autokorelacji i heteroskedastyczności - Kasia

    # 5. Prezentacja ostatecznej postaci modelu i jego ocena - Kasia

    # Model dynamiczny
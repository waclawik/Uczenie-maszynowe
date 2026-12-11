
## 1. Prezentacja i opis danych

### 1.1 Opis danych i ich źródło

Badanie dotyczy determinant stopy bezrobocia rejestrowanego w 16 województwach Polski w latach 2010–2023. Dane tworzą zbilansowany panel: N = 16 jednostek, T = 14 okresów, czyli 224 obserwacje. Każde województwo ma 14 obserwacji i w zbiorze nie ma braków danych.

Źródło danych: GUS, do dopisania: źródło i data pobrania

| Zmienna | Opis | Jednostka | Oczekiwany wpływ na bezrobocie |
| --- | --- | --- | --- |
| bezrobocie (Y) | stopa bezrobocia rejestrowanego, stan na 31 XII | % | – |
| wynagrodzenie | przeciętne miesięczne wynagrodzenie brutto | zł | ujemny (większy popyt na pracę) lub dodatni (wyższe koszty pracy) |
| pkb\_pc | PKB na 1 mieszkańca | zł | ujemny (prawo Okuna) |
| inwestycje\_pc | nakłady inwestycyjne na 1 mieszkańca | zł | ujemny (nowe miejsca pracy) |
| regon\_10tys | podmioty w rejestrze REGON na 10 tys. ludności | szt. | ujemny (przedsiębiorczość) |
| obciazenie\_demogr | ludność w wieku nieprodukcyjnym na 100 osób w wieku produkcyjnym | osoby | niejednoznaczny (mniejsza podaż pracy obniża bezrobocie) |

W modelach wynagrodzenie, PKB per capita i nakłady inwestycyjne występują w logarytmach. Zmienne te mają silny trend i prawostronną skośność, a logarytm pozwala interpretować parametr jako efekt wzrostu zmiennej o 1%.

### 1.2 Analiza podstawowych statystyk

| Zmienna | Średnia | Mediana | Odch. std. | Min | Max | Wsp. zmienności \[%\] | Skośność | Kurtoza |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bezrobocie | 9,54 | 8,75 | 4,19 | 2,80 | 21,60 | 43,9 | 0,58 | −0,35 |
| wynagrodzenie | 4 496,64 | 4 143,43 | 1 228,92 | 2 877,43 | 8 928,60 | 27,3 | 0,99 | 0,39 |
| pkb\_pc | 50 811 | 45 929 | 18 527 | 26 486 | 142 761 | 36,5 | 1,52 | 3,38 |
| inwestycje\_pc | 7 051 | 6 501 | 2 439 | 3 505 | 20 631 | 34,6 | 1,78 | 5,33 |
| regon\_10tys | 1 087,7 | 1 052,5 | 217,5 | 710 | 1 835 | 20,0 | 0,62 | 0,12 |
| obciazenie\_demogr | 62,56 | 61,95 | 5,92 | 52,0 | 75,5 | 9,5 | 0,15 | −1,11 |

Kurtoza w tabeli to nadwyżka kurtozy (dla rozkładu normalnego wynosi 0).

Średnia stopa bezrobocia w próbie wynosi 9,54%, a jej zróżnicowanie jest silne. Współczynnik zmienności to 43,9%, a wartości wahają się od 2,8% do 21,6%. Mediana (8,75%) jest niższa od średniej, a skośność dodatnia, więc przeważają obserwacje z niższym bezrobociem.

Rozkłady PKB per capita i nakładów inwestycyjnych są wyraźnie prawostronnie skośne (skośność 1,52 i 1,78) i leptokurtyczne. Odpowiada za to głównie województwo mazowieckie, gdzie średni PKB per capita (87 949 zł) jest o ok. 73% wyższy od średniej z próby. Obciążenie demograficzne zmienia się najmniej (współczynnik zmienności 9,5%).

**Zmiany w czasie.** Średnie bezrobocie w województwach rosło do 2013 r. (14,62%), potem spadało do 5,89% w 2019 r. W 2020 r. wzrosło do 6,95% w związku z pandemią COVID-19, a w 2023 r. wyniosło 5,79%. W latach 2010–2023 bezrobocie spadło średnio o 57,9%. W tym samym czasie wzrosły wszystkie regresory:

| Zmienna | Zmiana 2010–2023 (średnio w województwach) |
| --- | --- |
| bezrobocie | −57,9% |
| wynagrodzenie | +124,7% |
| pkb\_pc | +135,1% |
| inwestycje\_pc | +112,0% |
| regon\_10tys | +32,8% |
| obciazenie\_demogr | +29,9% |

**Różnice między województwami.** Najniższe średnie bezrobocie miały województwa wielkopolskie (5,63%), śląskie (6,89%) i mazowieckie (7,09%). Najwyższe miały warmińsko-mazurskie (14,26%), kujawsko-pomorskie (12,08%) i podkarpackie (11,83%). Na wykresie bezrobocia w województwach linie biegną niemal równolegle do średniej, więc ranking regionów jest stabilny w czasie. Wskazuje to na stałe różnice między województwami, czyli efekty indywidualne.

**Dekompozycja zmienności.** Zmienność całkowitą rozłożono na zmienność między województwami (odchylenie średnich województw) i zmienność w czasie (odchylenia od średniej województwa). Ma to znaczenie dla modelu z efektami ustalonymi, który korzysta wyłącznie ze zmienności w czasie.

| Zmienna | Zmienność całkowita | Zmienność między województwami | Zmienność w czasie | Udział zmienności w czasie w wariancji |
| --- | --- | --- | --- | --- |
| bezrobocie | 4,19 | 2,33 | 3,53 | 69,7% |
| wynagrodzenie | 1 228,92 | 446,50 | 1 150,00 | 86,9% |
| pkb\_pc | 18 527 | 12 228 | 14 228 | 57,5% |
| inwestycje\_pc | 2 439 | 1 640 | 1 848 | 55,9% |
| regon\_10tys | 217,5 | 197,0 | 103,8 | 21,7% |
| obciazenie\_demogr | 5,92 | 1,65 | 5,69 | 92,2% |

Ok. 70% wariancji bezrobocia to zmienność w czasie. Wynagrodzenia (86,9%) i obciążenie demograficzne (92,2%) zmieniają się niemal wyłącznie w czasie, głównie przez wspólny trend. Liczba podmiotów REGON różnicuje natomiast przede wszystkim regiony: tylko 21,7% jej wariancji to zmienność w czasie, więc w modelu FE parametr przy tej zmiennej będzie szacowany na małej zmienności.

### 1.3 Analiza zależności pomiędzy zmiennymi

|  | bezrobocie | wynagrodzenie | pkb\_pc | inwestycje\_pc | regon\_10tys | obciazenie\_demogr |
| --- | --- | --- | --- | --- | --- | --- |
| bezrobocie | 1 | −0,742 | −0,730 | −0,606 | −0,585 | −0,781 |
| wynagrodzenie | −0,742 | 1 | 0,916 | 0,839 | 0,674 | 0,871 |
| pkb\_pc | −0,730 | 0,916 | 1 | 0,927 | 0,814 | 0,733 |
| inwestycje\_pc | −0,606 | 0,839 | 0,927 | 1 | 0,789 | 0,599 |
| regon\_10tys | −0,585 | 0,674 | 0,814 | 0,789 | 1 | 0,448 |
| obciazenie\_demogr | −0,781 | 0,871 | 0,733 | 0,599 | 0,448 | 1 |

Wszystkie zmienne objaśniające są ujemnie skorelowane ze stopą bezrobocia. Najsilniejsza jest korelacja z obciążeniem demograficznym (−0,781), wynagrodzeniem (−0,742) i PKB per capita (−0,730). Test istotności korelacji Pearsona (H0: ρ = 0, H1: ρ ≠ 0) daje p-value < 0,0001 dla każdej pary, więc wszystkie korelacje są istotne statystycznie. Korelacje rang Spearmana mają te same znaki i są nieco silniejsze (np. PKB per capita: −0,859), co wskazuje na zależności monotoniczne, ale nie w pełni liniowe.

Korelacje warto rozbić na wymiary panelu:

| Zmienna | całkowita | pomiędzy województwami | w czasie |
| --- | --- | --- | --- |
| wynagrodzenie | −0,742 | −0,635 | −0,788 |
| pkb\_pc | −0,730 | −0,688 | −0,762 |
| inwestycje\_pc | −0,606 | −0,577 | −0,631 |
| regon\_10tys | −0,585 | −0,586 | −0,765 |
| obciazenie\_demogr | −0,781 | −0,296 | −0,909 |

Dla obciążenia demograficznego korelacja pomiędzy województwami jest słaba (−0,296), a w czasie bardzo silna (−0,909). Zależność ta wynika więc głównie z przeciwnych trendów w czasie (bezrobocie spada, obciążenie rośnie), a nie z różnic między regionami. Korelacje oparte na wspólnych trendach mogą być częściowo pozorne, co przemawia za uwzględnieniem efektów czasowych w modelu.

**Współliniowość.** Zmienne objaśniające są silnie skorelowane ze sobą: PKB per capita z inwestycjami (0,927) i z wynagrodzeniem (0,916), wynagrodzenie z obciążeniem demograficznym (0,871). Potwierdza to współczynnik inflacji wariancji (VIF). Wartość VIF > 10 oznacza silną współliniowość.

| Zmienna | VIF (poziomy) | Zmienna w modelu | VIF (specyfikacja modelu) |
| --- | --- | --- | --- |
| wynagrodzenie | 14,27 | ln\_wynagrodzenie | 17,74 |
| pkb\_pc | 16,75 | ln\_pkb\_pc | 18,27 |
| inwestycje\_pc | 8,50 | ln\_inwestycje\_pc | 5,99 |
| regon\_10tys | 3,46 | regon\_10tys | 4,23 |
| obciazenie\_demogr | 5,70 | obciazenie\_demogr | 7,56 |

Wynagrodzenie i PKB per capita przekraczają próg 10 w obu wersjach. Współliniowość zawyża błędy standardowe parametrów i może zmieniać ich znaki, dlatego trzeba ją uwzględnić przy ostatecznym doborze zmiennych.

## 2. Wybór postaci modelu

Trzy modele oszacowano na tej samej specyfikacji:

$$
bezrobocie_{it} = \beta_0 + \beta_1 \ln(wynagrodzenie)_{it} + \beta_2 \ln(pkb\_pc)_{it} + \beta_3 \ln(inwestycje\_pc)_{it} + \beta_4\, regon\_10tys_{it} + \beta_5\, obciazenie\_demogr_{it} + u_i + \varepsilon_{it}
$$

gdzie i = 1, …, 16 oznacza województwo, t = 2010, …, 2023 rok, u\_i efekt indywidualny województwa, a ε\_it składnik losowy. Błędy standardowe są klasyczne, bez korekty.

### 2.1 Model regresji łącznej

Model regresji łącznej (pooled OLS) zakłada brak efektów indywidualnych (u\_i = 0). Wszystkie województwa mają wspólny wyraz wolny, a 224 obserwacje traktuje się jak jedną próbę i szacuje KMNK. Jeśli efekty indywidualne istnieją, model je pomija, a gdy są skorelowane z regresorami, estymator jest obciążony.

| Zmienna | Parametr | Błąd std. | t | p\_value |
| --- | --- | --- | --- | --- |
| const | 84,324 | 12,202 | 6,91 | 0,0000 |
| ln\_wynagrodzenie | 6,137 | 2,454 | 2,50 | 0,0131 |
| ln\_pkb\_pc | −11,543 | 1,945 | −5,93 | 0,0000 |
| ln\_inwestycje\_pc | 2,435 | 1,188 | 2,05 | 0,0416 |
| regon\_10tys | −0,0001 | 0,0014 | −0,07 | 0,9437 |
| obciazenie\_demogr | −0,369 | 0,069 | −5,33 | 0,0000 |

R² = 0,7245; F(5, 218) = 114,67, p < 0,0001.

Model wyjaśnia 72,5% zmienności stopy bezrobocia, a test F potwierdza łączną istotność regresorów. Na poziomie 5% istotne są wszystkie zmienne oprócz liczby podmiotów REGON (p = 0,944). Wzrost PKB per capita o 1% wiąże się ze spadkiem bezrobocia średnio o 0,115 pkt proc. (−11,543/100). Wzrost wskaźnika obciążenia demograficznego o 1 osobę wiąże się ze spadkiem bezrobocia o 0,369 pkt proc.

Dodatnie znaki przy wynagrodzeniu (+0,061 pkt proc. na 1%) i inwestycjach (+0,024 pkt proc. na 1%) są sprzeczne z oczekiwaniami. Najpewniej wynikają ze współliniowości z PKB per capita (VIF ok. 18): przy stałym PKB wyższe płace mogą oznaczać wyższe koszty pracy. Model pomija też stałe różnice między regionami opisane w części 1.

### 2.2 Model z efektami ustalonymi

W modelu z efektami ustalonymi (FE) każde województwo ma własny wyraz wolny β0 + u\_i, a u\_i są stałymi parametrami. Estymator wewnątrzgrupowy (w czasie) odejmuje od zmiennych ich średnie dla województwa, co usuwa u\_i. Estymator jest zgodny również wtedy, gdy efekty indywidualne są skorelowane z regresorami. Nie pozwala jednak szacować wpływu zmiennych stałych w czasie i korzysta tylko ze zmienności w czasie.

| Zmienna | Parametr | Błąd std. | t | p\_value |
| --- | --- | --- | --- | --- |
| const | 57,868 | 17,759 | 3,26 | 0,0013 |
| ln\_wynagrodzenie | 0,758 | 4,722 | 0,16 | 0,8727 |
| ln\_pkb\_pc | −3,443 | 4,568 | −0,75 | 0,4519 |
| ln\_inwestycje\_pc | 1,436 | 0,857 | 1,68 | 0,0953 |
| regon\_10tys | 0,0135 | 0,0036 | 3,73 | 0,0002 |
| obciazenie\_demogr | −0,718 | 0,064 | −11,27 | 0,0000 |

R² w czasie = 0,8512; R² pomiędzy województwami = −1,999; R² całkowite = 0,0243; F(5, 203) = 232,26, p < 0,0001.

Model wyjaśnia 85,1% zmienności bezrobocia w czasie wewnątrz województw. Na poziomie 5% istotne są tylko dwie zmienne. Wzrost obciążenia demograficznego o 1 osobę obniża bezrobocie o 0,718 pkt proc. Wzrost liczby podmiotów REGON o 100 na 10 tys. ludności podnosi bezrobocie o 1,35 pkt proc., co jest znakiem sprzecznym z oczekiwaniami. Nakłady inwestycyjne są istotne na poziomie 10%.

Wynagrodzenie i PKB per capita tracą istotność. Po usunięciu różnic między regionami obie zmienne rosną niemal identycznym trendem i silnie korelują z obciążeniem demograficznym, więc ich osobnego wpływu nie da się precyzyjnie oszacować. Błędy standardowe tych parametrów są prawie dwukrotnie większe niż w modelu łącznym.

Niskie R² całkowite (0,024) i ujemne R² pomiędzy województwami nie oznaczają złego dopasowania. Miary te liczy się z samych wartości x'β, bez oszacowanych efektów indywidualnych, a w modelu FE to właśnie efekty pochłaniają różnice między województwami.

**Test F na istotność efektów indywidualnych.** H0: wszystkie efekty indywidualne są równe zeru (u\_1 = … = u\_16 = 0, właściwy jest model łączny); H1: co najmniej jeden efekt jest różny od zera. Statystyka F(15, 203) = 21,762, p = 1,9·10⁻³⁴, więc odrzucamy H0: efekty indywidualne województw są istotne.

| Województwo | Efekt indywidualny \[pkt proc.\] |
| --- | --- |
| wielkopolskie | −5,562 |
| mazowieckie | −5,457 |
| dolnośląskie | −4,200 |
| pomorskie | −3,645 |
| małopolskie | −3,234 |
| zachodniopomorskie | −2,118 |
| opolskie | −1,796 |
| lubuskie | −1,718 |
| śląskie | −1,581 |
| podlaskie | 2,849 |
| łódzkie | 3,048 |
| kujawsko-pomorskie | 4,017 |
| podkarpackie | 4,285 |
| lubelskie | 4,809 |
| warmińsko-mazurskie | 5,090 |
| świętokrzyskie | 5,212 |

Przy tych samych wartościach zmiennych objaśniających bezrobocie jest najniższe w województwie wielkopolskim (5,56 pkt proc. poniżej przeciętnego poziomu), a najwyższe w świętokrzyskim (5,21 pkt proc. powyżej). Rozpiętość efektów wynosi 10,8 pkt proc. Stałe cechy regionów, takie jak struktura gospodarki, położenie i kapitał ludzki, silnie wpływają więc na poziom bezrobocia.

### 2.3 Model z efektami losowymi

W modelu z efektami losowymi (RE) efekt indywidualny u\_i jest zmienną losową o średniej 0 i wariancji σ²\_u, nieskorelowaną z regresorami. Model szacuje się uogólnioną MNK (UMNK). Estymator odejmuje od zmiennych część θ ich średniej grupowej: θ = 0 daje model łączny, θ = 1 model FE. Jeśli założenie o braku korelacji u\_i z regresorami jest spełnione, estymator RE jest efektywniejszy od FE.

| Zmienna | Parametr | Błąd std. | t | p-value |
| --- | --- | --- | --- | --- |
| const | 54,480 | 16,004 | 3,40 | 0,0008 |
| ln\_wynagrodzenie | 11,696 | 3,478 | 3,36 | 0,0009 |
| ln\_pkb\_pc | −11,098 | 3,539 | −3,14 | 0,0019 |
| ln\_inwestycje\_pc | 1,673 | 0,888 | 1,88 | 0,0608 |
| regon\_10tys | 0,0041 | 0,0027 | 1,49 | 0,1384 |
| obciazenie\_demogr | −0,679 | 0,064 | −10,54 | 0,0000 |

R² = 0,8285; R² w czasie = 0,8416; R² pomiędzy województwami = 0,1216; R² całkowite = 0,6328; F(5, 218) = 210,69, p < 0,0001.

Wariancja efektów indywidualnych wynosi σ²\_u = 3,063, a wariancja składnika idiosynkratycznego σ²\_ε = 2,037. Efekty indywidualne odpowiadają więc za 60,1% wariancji składnika losowego. Parametr θ = 0,787, czyli estymator RE jest bliższy modelowi FE niż modelowi łącznemu.

Na poziomie 5% istotne są wynagrodzenie, PKB per capita i obciążenie demograficzne. Wzrost PKB per capita o 1% obniża bezrobocie o 0,111 pkt proc., a wzrost obciążenia demograficznego o 1 osobę o 0,679 pkt proc. Parametr przy wynagrodzeniu jest dodatni i duży (+0,117 pkt proc. na 1%). Duże parametry o przeciwnych znakach przy dwóch silnie skorelowanych zmiennych (wynagrodzenie i PKB) to typowy objaw współliniowości.

### 2.4 Porównanie modeli

| Zmienna | Model łączny | FE | RE |
| --- | --- | --- | --- |
| const | 84,324\*\*\* | 57,868\*\*\* | 54,480\*\*\* |
| ln\_wynagrodzenie | 6,137\*\* | 0,758 | 11,696\*\*\* |
| ln\_pkb\_pc | −11,543\*\*\* | −3,443 | −11,098\*\*\* |
| ln\_inwestycje\_pc | 2,435\*\* | 1,436\* | 1,673\* |
| regon\_10tys | −0,0001 | 0,0135\*\*\* | 0,0041 |
| obciazenie\_demogr | −0,369\*\*\* | −0,718\*\*\* | −0,679\*\*\* |
| R² w czasie | 0,808 | 0,851 | 0,842 |
| R² całkowite| 0,725 | 0,024 | 0,633 |

\*\*\* p < 0,01; \*\* p < 0,05; \* p < 0,1.

We wszystkich trzech modelach obciążenie demograficzne jest istotne i ma ujemny wpływ na bezrobocie, a jego parametr w FE i RE jest zbliżony (−0,72 i −0,68). Parametry przy wynagrodzeniu, PKB per capita i REGON silnie zależą od wyboru modelu, co wynika ze współliniowości tych zmiennych. Test F wskazuje, że efekty indywidualne są istotne. Formalny wybór między modelami na podstawie testów zawiera dalsza część pracy.
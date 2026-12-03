**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy

**Zajęcia nr / temat:** 8 — Projekt generacyjny, część 3: generowanie i ocena tekstu

**Autor / grupa:** Damian Skorupa / GL03

**Data:** 03.12.2026

## 1. Cel ćwiczenia

Sprawdzenie, jak tekst startowy, temperatura oraz filtry top-k i top-p wpływają na kontynuację generowaną przez Char-RNN z lab. 7, i porównanie próbek z polskim modelem papuGaPT2.

## 2. Metoda i implementacja

- **Narzędzia:** Python, PyTorch, `transformers`; kod i wszystkie próbki w notatniku `lab08_generowanie.ipynb` (próbki także w `probki_lab08.json` i `probki_papugpt2_lab08.json`).
- **Model:** checkpoint `char_rnn_best.pt` z lab. 7 (krok 35 000, test PPL 4,87): GRU, 2 warstwy, emb 32, hidden 128, V = 102. Architekturę odtworzono z `config`, wczytano `state_dict` (`torch.load(..., weights_only=True)`), użyto zapisanych `stoi`/`itos`. **SEKW = 40** (wartość z lab. 7).
- **Teksty startowe** (wszystkie znaki są w słowniku; modelowi podawano cały tekst):

| Nazwa | Tekst | Dł. |
|---|---|---|
| krótki-korpus | `Wokulski wszedł do sklepu ` | 26 |
| krótki-inny | `Procesor wykonał program. ` | 26 |
| długi-korpus | `Już zmierzch. Wokulski wszedł do sklepu ` | 40 = SEKW |

- **Dekodowanie:** 150 nowych znaków, ziarna losowania **0, 1, 2** (te same w każdej próbie z losowaniem), greedy raz na początek. Konfiguracje: greedy; próbkowanie bez filtra dla T = 0,3; 0,8; 1,0; 1,5 i własnej **T = 2,0**; top-k (k = 5, T = 1,0); top-p (p = 0,9, T = 1,0). Razem 66 próbek.
- **Wskaźniki pomocnicze** (wspierają ocenę czytelnika): odsetek słów kontynuacji występujących w korpusie treningowym (pisownia) oraz odsetek unikalnych słów (niski = powtórzenia).

## LINK DO GITHUBA https://github.com/damianero47/Projekt-generacyjny-cz-3-generowanie-i-ocena-tekstu/tree/main
## 3. Wyniki

### 3.1. Wpływ ustawień dekodowania (średnia z trzech początków i ziaren)

| Konfiguracja | % słów z korpusu | % unikalnych słów |
|---|---|---|
| greedy | 100,0 | 21,1 |
| T = 0,3 | 98,0 | 76,4 |
| T = 0,8 | 81,8 | 90,8 |
| T = 1,0 | 76,1 | 97,5 |
| T = 1,5 | 43,5 | 100,0 |
| T = 2,0 | 33,3 | 98,0 |
| top-k = 5, T = 1,0 | 78,9 | 90,4 |
| top-p = 0,9, T = 1,0 | 83,4 | 93,4 |

Wybrane fragmenty (początek `Wokulski wszedł do sklepu `, wygenerowane przez Char-RNN):

- **greedy:** `i podobny się z nim siedział się z nim siedział się z nim siedział…` (fraza „się z nim siedział” powtórzona 7 razy w 150 znakach).
- **T = 0,3, ziarno 1:** `i człowiek za sklepu i podobnych od razu po chwili … pan Ignacy podniósł się pan Ignacy za siedział się…`
- **T = 0,8, ziarno 0:** `i duży sięgłema, ale widocznością o ruch, panie Wokulski — mówił — szepnął adwokat…`
- **T = 1,0, ziarno 1:** `wrażenie.⏎⏎Spostrzegł, że mi się od naszego obchodzi, dla jakiś zgucny kazałem, którzy nigrobił do zezwelnych…`
- **T = 1,5, ziarno 0:** `i duży żongownę, ari?⏎⏎— Żem Wągrał aksa, pjet…⏎⏎Nic nijwychymi wybecih ajent…`
- **T = 2,0, ziarno 0:** `i duży żongieję, aDiewu… Żeborą? Żadasi złoje?…⏎⏎Nic nijbyli widzy, wóh frealszych mantóm?, ejrzbową? Tu”s:…`

### 3.2. Filtry względem T = 1,0 bez filtra (ziarno 1, krótki-korpus)

- **bez filtra:** `wrażenie.⏎⏎Spostrzegł, że mi się od naszego obchodzi, dla jakiś zgucny kazałem, którzy nigrobił do zezwelnych i zapomniancej…`
- **top-p = 0,9:** `wrażenie.⏎⏎Spostrzegł, że mi się od naszego obchodzi, dla jakiś za czym portet, którzy naprzód, więcej widziała zapomnę…`
- **top-k = 5:** `widząc się zamiast z targimi szczychniu.⏎⏎Panna Izabela niezwakiego strzelami się…⏎⏎Panna Izabela zachwytacie…`

### 3.3. Krótki a długi początek (ten sam koniec, te same ustawienia i ziarna)

Spośród 22 par (krótki-korpus vs długi-korpus) **19 jest identycznych co do znaku** na całych 150 znakach. Różnią się tylko trzy: T = 0,8 ziarno 1 (od pierwszego znaku: `przyjemnowy, ale zapewni…` vs `wrażenie.⏎⏎Siadając kuzynie…`), T = 1,5 ziarno 0 (od 20. znaku) i top-k ziarno 0 (od 14. znaku).

### 3.4. Porównanie z papuGaPT2

Model: `flax-community/papuGaPT2` (GPT-2, 124 439 808 parametrów; Char-RNN: 177 702, czyli ok. 700 razy mniej). Ustawienia: T = 1,0, top-p = 0,9, **`top_k = 0`** (biblioteka domyślnie stosuje top-k = 50, więc wyłączono go jawnie; `generation_config` modelu nie dodaje własnych filtrów), te same ziarna 0, 1, 2. Początek dla papuGaPT2 bez końcowej spacji (BPE łączy spację ze słowem). Kontynuacje obcięto do 150 znaków; 60 wygenerowanych tokenów to 220–288 znaków (ok. 4 znaki na token).

| Początek / ziarno | Char-RNN (T = 1,0, top-p = 0,9) | papuGaPT2 (T = 1,0, top-p = 0,9) |
|---|---|---|
| Wokulski…, 0 | `i duży się w tamtariowi… Żebym za to siedziać?… — spytał się w siebie…` | `Wiktora Sumińskiego. Pomimo prośby matki, matka zignorowała nakaz c...⏎Los prawny w Królestwie Hannover…` |
| Wokulski…, 1 | `wrażenie.⏎⏎Spostrzegł, że mi się od naszego obchodzi…` | `Bartek i zaczaił się na Marleny. Zatkało go… Szybko lecisz, do sklepu idź razem z Bartkiem…` |
| Wokulski…, 2 | `i wrażenia.⏎⏎— I takie ten przynieli tu wieczór… mieszczańskie miłosiałem mu z starego surduta…` | `, a panie sprzedające od drzwi robiły swoje. Wtedy młodzież opowiadałam im o Sabinie i Sadokatach…` |
| Procesor…, 0 | `Ale za to ciebie na dwu gosporował mu się podoba. Myślił się w siebie…` | `Odszyfruje mi dane z dysku serwera GG:Ponowne zaufanie do eXE: „Jesteśmy godnym rywalem” - Proton Pharma S.A.…` |
| Procesor…, 1 | `Przyjemnością i obojego biorąc mu dorobilu kobiety i stanowisko za czym portet…` | `Składnia.⏎Z 4KBNa Chang’s engine polega na sformatowaniu pliku źródłowego znajdującego się w katalogu…` |
| Procesor…, 2 | `Doma wstępiał kontując od człowieka, tylko czuł: „Przemieście kilku miłosiałem mu z starego surduta…` | `Został zapytany czy można zmienić prędkość działania czujnika grawitacyjnego, z jazdy na kontakt…` |

Wszystkie powyższe fragmenty są **wygenerowane przez modele**; treści papuGaPT2 (osoby, firmy, zdarzenia) nie były weryfikowane i należy je traktować jako niewiarygodne.

## 4. Analiza i interpretacja

**Temperatura.** Im wyższa T, tym gorsza pisownia, a rozkład staje się płaski: odsetek słów z korpusu spada z 98% (T = 0,3) przez 82% (0,8) i 76% (1,0) do 44% (1,5). Niska temperatura daje poprawne słowa, ale zdania bez sensu i powtórzenia: greedy zapętla się na „się z nim siedział” (21% unikalnych słów), a T = 0,3 daje powtórzenia typu „pan Ignacy … pan Ignacy” i szereg „i … i”. Środek (T = 0,8–1,0) zachowuje formę powieści (dialogi z myślnikami, akapity, imiona: Wokulski, Izabela, pan Ignacy), ale tworzy wymyślone słowa („sięgłema”, „zgucny”, „nigrobił”).

**T = 2,0 względem T = 1,5.** Dodatkowe podniesienie temperatury nie zmienia szkieletu tekstu (to samo ziarno daje ten sam początek: `i duży żongownę…` → `i duży żongieję…`), ale dokłada błędów: pisownia spada z 43,5% do 33,3%, a w tekście pojawiają się wielkie litery w środku słów (`aDiewu`), symbole i znaki rozdzielone bez sensu (`ec**N`, `!!)lucny`, `Tu”s:`). Odsetek unikalnych słów nie rośnie, bo przy T = 1,5 jest już 100%.

**Ziarna.** (1) Ziarno wyznacza „szkielet” próbki: ziarna 0 i 2 zaczynają od `i`, a ziarno 1 od `wrażenie.` lub `męczennie;`, i ten wzorzec utrzymuje się w T = 0,8; 1,0; 1,5 i top-p. (2) Przy niskich T różne ziarna dają podobne, ogólne frazy (np. „do sklepu”, „pan Ignacy”). (3) Przy T ≥ 1,5 wszystkie ziarna degradują się podobnie (33–46% słów z korpusu).

**Filtry.** Top-p = 0,9 poprawia pisownię względem T = 1,0 bez filtra (83,4% wobec 76,1% słów z korpusu), a unikalność spada tylko do 93%. Top-k = 5 daje mniejszą poprawę (78,9%) i silniej powtarza (90,4% unikalnych; w próbce ziarna 1 dwa razy „Panna Izabela”). Top-p odcina ogon rozkładu elastycznie, a top-k = 5 jest sztywne i przy płaskim rozkładzie nadal dopuszcza błędne znaki.

**Wpływ początku i kontekstu.** Model nie wykorzystał dłuższego kontekstu: 19 z 22 par jest identycznych, a w trzech różnice pojawiają się dopiero po pewnym czasie lub od razu przy brzegu losowania. Najprawdopodobniej stan GRU po `Wokulski wszedł do sklepu ` prawie nie zależy od wcześniejszego `Już zmierzch. `, więc rozkład następnego znaku jest niemal ten sam, a przy tym samym ziarnie losowanie wybiera te same znaki (rozjazd następuje tylko wtedy, gdy losowa liczba trafi w różnicę rozkładów). Dodatkowy kontekst **nie pomógł** utrzymać tematu ani spójności. Temat „Lalki” wynika z danych treningowych, nie z początku: początek `Procesor wykonał program. ` został zignorowany, a model wrócił do stylu powieści (`Ale za to ciebie na dwu…`, `Doma wstwa, Wokulski…`), bez żadnego słowa o komputerach.

**Char-RNN a papuGaPT2.**
- *Pisownia i składnia:* papuGaPT2 pisze poprawnymi polskimi słowami i zdaniami; Char-RNN przy T = 1,0 i top-p = 0,9 ma ok. 17–24% słów spoza korpusu i wymyślone formy.
- *Związek z początkiem:* dla `Wokulski…` papuGaPT2 szybko odchodzi od tematu (wiadomości, osoby, „Królestwo Hannover”), tylko ziarna 1 i 2 nawiązują do sklepu („do sklepu idź”, „panie sprzedające”); Char-RNN zachowuje styl i bohaterów powieści, ale bez sensu. Dla `Procesor…` papuGaPT2 trzyma temat techniczny (dysk, plik źródłowy, czujnik), a Char-RNN go ignoruje.
- *Wiarygodność:* papuGaPT2 pisze płynnie, ale z zmyślonymi szczegółami (np. „Proton Pharma S.A.”, „wyrok śmierci” w „Królestwie Hannover”, „czujnik grawitacyjny” z „kątem orientacji boczny”): płynność nie oznacza prawdziwości. Zmyślenia Char-RNN są widoczne od razu (nieistniejące słowa).
- *Tokenizacja, skala i dane:* Char-RNN przewiduje pojedyncze znaki (1 pozycja = 1 znak) i ma 178 tys. parametrów oraz uczył się na jednej książce (ok. 0,6 mln znaków), więc zna styl *Lalki*, ale nie zna świata. papuGaPT2 pracuje na tokenach BPE (ok. 4 znaki na token), ma ok. 124 mln parametrów i uczył się na dużym zbiorze polskich tekstów internetowych (wg karty modelu), stąd poprawna pisownia i szeroka tematyka, ale styl inny niż powieść z XIX w.
- *Ograniczenia porównania:* tylko dwa początki i trzy ziarna, ocena ręczna na krótkich fragmentach (150 znaków), a wskaźnik „słowa z korpusu” mierzy zgodność ze słownikiem *Lalki*, a nie sens.

**Ustawienie dla własnego modelu.** Użyłbym **top-p = 0,9 przy T = 1,0**. Z przetestowanych ustawień daje najlepszy kompromis: najwyższą pisownię spośród prób z T ≥ 0,8 (83,4%), małe powtórzenia (93% unikalnych słów) i zachowaną różnorodność. Greedy i T = 0,3 odpadają z powodu pętli, T ≥ 1,5 niszczy pisownię, a top-k = 5 jest mniej skuteczny. Alternatywą jest T = 0,8 (81,8% / 90,8%); kombinacji T = 0,8 z top-p nie testowano.

## 5. Wnioski

1. Temperatura steruje kompromisem poprawność–różnorodność: T ≤ 0,3 daje poprawne słowa, ale pętle i powtórzenia; T ≥ 1,5 niszczy pisownię; T = 2,0 dokłada symbole i wielkie litery w środku słów.
2. Top-p = 0,9 przy T = 1,0 poprawia pisownię lepiej niż top-k = 5; wybrałbym je do generowania własnym modelem.
3. Dłuższy początek (SEKW znaków) nie poprawił spójności: 19 z 22 par jest identycznych, a temat wynika z korpusu treningowego, nie z początku.
4. papuGaPT2 jest nieporównanie poprawniejszy językowo i lepiej trzyma temat, ale generuje wiarygodnie brzmiące zmyślenia; Char-RNN jest mały, szybki i w pełni kontrolowalny, ale pisze bez sensu i nie wychodzi poza styl korpusu.

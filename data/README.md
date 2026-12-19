# Data catalogue

The main operating cases are classroom simulations. Additional collection sources are documented below. The digit images come from UCI. The ML guides load the supplied CSV files. Blank mileage in bikes means unknown. Passenger ages, cabin numbers and embarkation points can be missing in the historical Titanic exercise.

[Checksums and missing counts](manifest.json) · [Course reader](https://businessanalyticslab.github.io/mlpa/)

| CSV | One row | Rows | Chapters |
|---|---|---:|---|
| [bids](bids.csv) | One auction bid | 4 | P02 |
| [bikes](bikes.csv) | One used bicycle listing | 240 | M03 |
| [bookings](bookings.csv) | One booking known at reservation time | 1,000 | S01, M04, M05, M06, M07, M08, M15 |
| [cafe](cafe.csv) | One café order line | 10 | P05 |
| [couriers](couriers.csv) | One delivery | 40 | P07 |
| [delivery](delivery.csv) | One completed order in sequence | 600 | V02, V03, M01, M02, M14 |
| [demand](demand.csv) | One trading day | 140 | M11 |
| [digits](digits.csv) | One handwritten digit | 1,797 | P04, M13 |
| [ledger](ledger.csv) | One order line | 6 | P06 |
| [queues](queues.csv) | One lunch period | 100 | P09 |
| [retail](retail.csv) | One invoice | 1,858 | M09 |
| [reviews](reviews.csv) | One hand-written review | 26 | M12 |
| [service](service.csv) | One branch and service channel | 4 | P08 |
| [tracks](tracks.csv) | One fictional audio track | 90 | M10 |
| [titanic](titanic.csv) | One recorded passenger | 891 | P05 |
| [cinema](cinema.csv) | One screening | 630 | Part II |
| [cuisines](cuisines.csv) | One recipe profile | 3,193 | S02 |
| [mall](mall.csv) | One mall customer | 200 | M09 |
| [passengers](passengers.csv) | One month | 144 | M11 |

## bids

One auction bid. name = original spelling including spaces, bid = positive rupees in arrival order. Clean the key before grouping.

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bids.csv) · [P02](https://businessanalyticslab.github.io/mlpa/#P02)

## bikes

One used bicycle listing. age = years, km = distance ridden or missing, type = frame category, price = listing in INR

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bikes.csv) · [M03](https://businessanalyticslab.github.io/mlpa/#M03)

## bookings

One booking known at reservation time. lead = days to arrival, prepaid = deposit indicator, nights = stay length, cancelled = later cancellation flag

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv) · [M04](https://businessanalyticslab.github.io/mlpa/#M04) · [M05](https://businessanalyticslab.github.io/mlpa/#M05) · [M06](https://businessanalyticslab.github.io/mlpa/#M06) · [M07](https://businessanalyticslab.github.io/mlpa/#M07) · [M08](https://businessanalyticslab.github.io/mlpa/#M08) · [M15](https://businessanalyticslab.github.io/mlpa/#M15)

## cafe

One café order line. order = receipt, item = product, qty = units, price and cost = rupees per unit, minutes = preparation per unit. Revenue, expense and contribution are line totals. The helper returns the six source columns.

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/cafe.csv) · [P05](https://businessanalyticslab.github.io/mlpa/#P05)

## couriers

One delivery. period = dispatch policy period, minutes = time from order to delivery

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/couriers.csv) · [P07](https://businessanalyticslab.github.io/mlpa/#P07)

## delivery

One completed order in sequence. km = route length, rain = rain flag, zone = delivery area, minutes = observed duration, support = complaint filed after delivery, batch = operating period

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/delivery.csv) · [M01](https://businessanalyticslab.github.io/mlpa/#M01) · [M02](https://businessanalyticslab.github.io/mlpa/#M02) · [M14](https://businessanalyticslab.github.io/mlpa/#M14)

## demand

One trading day. date = local date, meals = unconstrained lunch demand in portions

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/demand.csv) · [M11](https://businessanalyticslab.github.io/mlpa/#M11)

## digits

One handwritten digit. p0 to p63 are the row-major pixels on an 8 × 8 grid, intensity 0 to 16. Label = recorded digit. [UCI Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), E. Alpaydin and C. Kaynak, CC BY 4.0, via scikit-learn. Column names added.

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/digits.csv) · [P04](https://businessanalyticslab.github.io/mlpa/#P04) · [M13](https://businessanalyticslab.github.io/mlpa/#M13)

## ledger

One order line. day = date in January 2026, sku = item code, units = signed quantity with refunds negative, ticket = receipt ID

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/ledger.csv) · [P06](https://businessanalyticslab.github.io/mlpa/#P06)

## queues

One lunch period. day = sequence index, arrivals = visitors, counters = staffed counters, lost = visitors leaving before purchase

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/queues.csv) · [P09](https://businessanalyticslab.github.io/mlpa/#P09)

## retail

One invoice. id = fictional customer, invoice = unique transaction, day = days since 1 January 2025, inr = basket value, returned = full refund.

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/retail.csv) · [M09](https://businessanalyticslab.github.io/mlpa/#M09)

## reviews

One hand-written review. text = fictional guest comment, complaint = human label where 1 requires follow-up. Last six are diagnostic examples

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/reviews.csv) · [M12](https://businessanalyticslab.github.io/mlpa/#M12)

## service

One branch and service channel. branch = counter, channel = order type, total = number served, fast = number within five minutes

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/service.csv) · [P08](https://businessanalyticslab.github.io/mlpa/#P08)

## tracks

One fictional audio track. bpm = beats per minute, energy = intensity, dance = danceability, acoustic = acoustic fraction, vocal = vocal fraction. Last four scaled 0 to 1

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/tracks.csv) · [M10](https://businessanalyticslab.github.io/mlpa/#M10)

## titanic

The [original MLPA dataset](https://github.com/mlclassroom/MLPA/blob/32d13f6ac5b7295d423170ead00b9727028dda97/2-Intro%20to%20Python%20for%20Data%20Science/Datasets/titanic.csv) contains a subset of passenger records. PassengerId identifies the row, Survived records the outcome (1 for survived), Pclass is ticket class and Age is recorded in years where known. See the [P05 transfer lab](https://businessanalyticslab.github.io/mlpa/guides/P05.html#s19).

```python
ship = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/titanic.csv")
```

## cinema

Original simulation of 210 days with three screenings per day. Price is INR, advance counts reservations, rating is known before opening, weekend is a flag, seats is attendance capped at 160 and busy indicates at least 110. A rival affects thriller demand after day 168. The text guide uses separate hand-written cinema messages.

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/cinema.csv)

## cuisines

From the [original MLPA cuisine exercise](https://github.com/mlclassroom/MLPA/blob/32d13f6ac5b7295d423170ead00b9727028dda97/4-Classification/data/cleaned_cuisines.csv). The index and duplicate labelled profiles are omitted. The source was already balanced. Each indicator records ingredient presence and cuisine is the source label.

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/cuisines.csv)

## mall

[Original MLPA customer case](https://github.com/mlclassroom/MLPA/blob/32d13f6ac5b7295d423170ead00b9727028dda97/5-Clustering/Mall%20Customers%20Segmentation/Customers.csv) with shorter headings. Income is annual in thousands of dollars, score ranges from 1 to 100. Only income and score enter clustering.

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/mall.csv)

## passengers

[Airline passenger series used by the earlier course](https://github.com/jbrownlee/Datasets/blob/master/airline-passengers.csv). Monthly passenger volume in thousands, January 1949 to December 1960. The final twelve months are held back.

[CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/passengers.csv)

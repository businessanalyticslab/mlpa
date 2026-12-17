# Case walkthroughs

Each film uses synthetic speech and includes the spoken text on screen. Pause at the final question and use the linked lesson to test your answer.

## M01

[Freeze time at checkout](M01.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#M01)

Start with the promise on the delivery screen. The customer wants to know whether this order will take more than forty minutes.

The support flag predicts every outcome here. Ask when that flag first appears. A complaint after delivery cannot help at checkout.

Remove the future information. The checkout model misses twelve late orders. A less impressive score gives us a decision we can actually test.

Draw a timeline for each new feature. Would you know its value before making the promise?

## M02

[What does the line miss?](M02.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#M02)

Dispatch starts with ten minutes for preparation and adds three minutes per kilometre. At five kilometres, that gives twenty five minutes.

The fitted line starts at ten point three five and adds two point nine four per kilometre. Almost the same forecast.

Both lines miss by about three minutes on average in absolute terms. But check the signed error on rainy trips. Actual times exceed the fitted prediction by over five minutes on average.

Sketch the residuals by weather. Which customers keep receiving optimistic promises?

## M03

[A price outside the evidence](M03.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#M03)

Imagine pricing a road bike. Age, mileage and type can all matter. Compare two bikes that differ only in age to interpret the age coefficient.

Our examples include bikes up to eight years old. The first request, a three year old road bike, is within that age range.

Now enter fourteen years and nine thousand kilometres. The equation still returns a price. Both inputs exceed what the model saw.

Write a rule that routes unusual listings to an appraiser. Why might checking each column separately still miss some strange combinations?

## M04

[What does a probability promise?](M04.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#M04)

A hotel cannot see the future of one booking. Instead, ask how often similar bookings eventually cancel.

Logistic regression converts a weighted score to a probability. At a score of zero, the probability is one half. A positive score pushes it higher.

Look at the nineteen bookings between sixty and eighty percent. Their average forecast was about sixty eight percent. Thirteen cancelled.

Now compare the highest band. Two cancellations out of two give very little evidence. Always read the count beside the rate.

## M05

[Spend fifty calls carefully](M05.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#M05)

Rank two hundred guests by cancellation risk. Draw the line after fifty names. Everyone above the line receives a reminder.

Twenty eight of those fifty would cancel in our historical sample. That makes precision fifty six percent.

Another thirty one cancellations sit outside the list. Recall divides twenty eight by all fifty nine cancellations. That gives about forty seven percent.

How many calls would you make if each successful intervention were worth less? A correct prediction alone cannot prove that the call changed anything.

## M06

[Who counts as a neighbour?](M06.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#M06)

Picture a booking as a point. Waiting time in days runs along one axis and the length of stay along another.

Changing days to hours multiplies one coordinate by twenty four. Suddenly that feature dominates the distance even though the guest has not changed.

Centre and scale using training bookings. Now one unit represents a typical spread on each axis. Find the closest points again.

Compare the vote from one neighbour with seventeen. Which estimate reacts more to a single unusual guest?

## M07

[Read one path through a tree](M07.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#M07)

Start at the top with every training booking. A candidate question divides these guests into two smaller groups.

A useful split makes the groups purer. Weight their impurity by group size. A perfect group of two should have little influence on hundreds of guests.

Follow one booking through each question until a leaf. The cancellation share of the training guests there becomes its estimated risk.

Try a deeper tree. If training accuracy rises while validation accuracy slips, explain why memorising smaller groups might hurt the next guest.

## M08

[When do extra trees pay?](M08.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#M08)

A tree can change its first split when you change a few bookings. A forest fits many trees on varied samples and combines their predictions.

Boosting works in sequence. Each new tree tries to improve the current prediction where the loss still points to an error.

On this comparison the forest saves only eighty rupees over one tree. Boosting saves a further thousand. Check the cost assumptions behind that ranking.

Repeat the comparison on the same bookings with a different missed cancellation cost. Would the extra computation earn its place?

## M09

[How many campaigns can we justify?](M09.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#M09)

Each dot represents a choice of group count. With one centre, add the squared distances from all two hundred and thirty six shoppers. The total is seven hundred and eight.

A second centre cuts that total by about three hundred and forty five. A third saves another ninety seven. Look at the bend in the curve.

A fourth saves only about fifty two. This slowing improvement is the elbow idea. It gives us candidates to investigate.

Compare the groups across samples. If a new segment keeps changing members, or needs the same offer, would you pay to run another campaign?

## M10

[What gets lost on a music map?](M10.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#M10)

A song has several measurements. To put it on a page we need just two coordinates. Start by scaling tempo so beats per minute cannot dominate by accident.

Imagine rotating an axis until the projected songs spread out as much as possible. That direction is the first principal component.

The second captures the most remaining variation at right angles to the first. Read the feature weights to see what each direction mixes.

Pick two neighbours on the map. Check the original columns. Which differences did the projection hide?

## M11

[Why prepare extra lunches?](M11.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#M11)

One leftover portion costs twenty five rupees. Missing a sale costs sixty. An error of one lunch has two very different prices.

Start with a forecast from previous weeks. Measure actual demand minus forecast on days that occurred before the final evaluation.

For this cost ratio, aim near the seventy first percentile of those errors. That adds about four lunches to the forecast.

On the evaluation days the total cost falls from six thousand four hundred and ninety rupees to five thousand one hundred and fifty five. Would the buffer survive a rise in waste cost?

## M12

[Can the model hear a complaint?](M12.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#M12)

Great lobby, but dirty room. A compliment and a complaint share one sentence. Our task is to route the problem to a manager.

Give each term a column. A word that turns up everywhere offers little distinction, so inverse document frequency reduces its influence.

Now rearrange the same words. With single word features, the numbers stay exactly the same. The model cannot recover the order.

Try pairs of consecutive words. Can you preserve a phrase like not clean? Check whether the training reviews actually contain that pair.

## M13

[Follow one weight backwards](M13.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#M13)

Take two pixel intensities, point eight and point two. Multiply by one point five and negative one. Add a bias of negative point four. The score is point six.

The rectified linear unit keeps this positive value. The output multiplies by one half and subtracts point one. The sigmoid turns that into about fifty five percent.

The true label is one. Subtract one from the probability. Send that signal back through the output weight, then multiply by the first pixel. The gradient is about negative point eighteen.

Subtract a tenth of that gradient. The first weight rises to one point five one eight. Run the numerical check. Does the loss fall?

## M14

[Averages can hide a broken route](M14.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#M14)

Roadworks have changed one delivery route. Compare the same model across two periods, then split each period by zone.

In the outer zone the old average absolute error was just under two minutes. In the new period it exceeds eleven.

The signed error is also about eleven minutes. The mistakes mostly point the same way. Customers are waiting longer than promised.

Consider a manual range for the affected route. Which measurements would convince you to restore automatic estimates?

## M15

[Audit the decision before launch](M15.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#M15)

You have fifty calls per two hundred guests. Give a second team the booking order, scoring rule and tie breaker. Can they reproduce the same list?

The worked policy finds thirty six cancellations. At a value of one hundred and twenty rupees per hit, the gross value is four thousand three hundred and twenty.

Subtract two thousand rupees for the calls. That leaves two thousand three hundred and twenty under our assumptions.

A hit is a prediction. To measure actual value, randomly withhold some reminders and compare outcomes. What would make you stop the trial?

## X01

[Which film deserves the screen?](X01.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#X01)

Start with films a member liked. Average their attributes to build a taste profile. Remove films already seen.

Compare directions using cosine similarity. Two profiles pointing the same way can match even when their lengths differ.

Mix the personal score with popularity. In our example, the later choice moves to fourth place with the mixed score. A three film shortlist misses it.

The personal ranking puts it first. Before declaring victory, try another viewer. What can you offer someone with no history?

## X02

[An unusual return needs context](X02.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#X02)

A retailer can review twelve invoices. First summarise each account. A frequent shopper has more opportunities to return an item.

Imagine repeatedly choosing a feature and making a random cut. A customer far from the crowd can often be isolated in very few cuts.

Average that isolation behaviour across trees. Use the scores to prioritise a review, then find one relevant invoice per account.

Reserve three places for random checks. What kinds of issues might you miss by inspecting only unusual shoppers?

## X03

[Follow a filter across a shirt](X03.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#X03)

A scanner sees sixteen rows and sixteen columns of light values. Slide a three by three filter over a sleeve. The same nine weights inspect every patch.

Without padding, fourteen starting positions fit along each axis. Keep positive responses and average them in four regions per filter.

Four filters give sixteen pooled values. A final weighted sum and sigmoid estimate the probability of trousers. Count the biases too and the model has fifty seven parameters.

Shift the garment two pixels. A strong result on these two templates still leaves an open question. What happens when a real sleeve is folded?

## X04

[When should the café explore?](X04.mp4) · [Open lab](https://businessanalyticslab.github.io/mlpa/#X04)

Suppose the first visitor accepts a special. If you always pick the offer with the best average so far, early luck can control the entire day.

Set epsilon to one tenth. About one decision in ten uses a random offer. That random draw can also select the current favourite.

The simulator knows the expected contribution of each offer. Regret adds up the expected value lost by choosing weaker options.

Repeat the day with different random seeds. Compare the middle result and the worst quarter. How much early exploration would you fund?

# The confident idiot

I trained a small neural network on the digits 0 to 9 and then showed it letters, clothes, scribbles and noise. It has ten possible answers, so it always picks a digit, also when the image has none. For handwritten letters it is 87% sure on average.

![How sure a digit network is about things that are not digits](figures/headline.png)

Then I tried to teach it to say "I don't know". The best fix looked perfect: it refused 99.97% of the letters. It also refused 99.7% of real digits from another collection, and most of its own digits after a tiny blur. It had learned the look of the images.

## Try it

Open `docs/index.html` in a browser. Draw anything and compare three networks side by side. The networks run in the page.

## What it says about letters

![The most common answer for every letter](figures/letters.png)

Some answers make sense. An O is a 0 (99% sure), an I is a 1, a Z is a 2 and an S is a 5. Others do not: the most common answer for an E is 8. 39% of all letter images get an answer with more than 99% confidence. When the network is wrong about a real digit, it is still 74% sure on average.

## Ways to say "I don't know"

Every method gives a score, and the network refuses to answer when the score is low. I set the limit so that about 95% of real digits still get an answer. The strange images were never used to set it.

![Share refused by five methods that need no extra images](figures/methods.png)

The first five methods need no extra images. The best one for letters is the distance to the training digits inside the network, with 69%, but it refuses only 3% of the Gaussian noise. Temperature scaling, which is made for overconfident networks, changes almost nothing here (48% to 49%).

The other fix is to add an eleventh answer, "none of these", and train it with junk images. What the network learns depends on the junk:

![Share refused for each kind of junk used in training](figures/junk_matrix.png)

- Clothes are good junk. A network that has only seen clothes as junk also refuses all the noise and 80% of the letters.
- Scribbles are bad junk. That network refuses scribbles, but it answers every single image of uniform noise. A plain network refuses 81% of them.

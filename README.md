# The confident idiot

I trained a small neural network on the digits 0 to 9 and then showed it letters, clothes, scribbles and noise. It has ten possible answers, so it always picks a digit, also when the image has none. For handwritten letters it is 87% sure on average.

![How sure a digit network is about things that are not digits](figures/headline.png)

Then I tried to teach it to say "I don't know". The best fix looked perfect: it refused 99.97% of the letters. It also refused 99.7% of real digits from another collection, and most of its own digits after a tiny blur. It had learned the look of the images.

## Try it

Open `docs/index.html` in a browser. Draw anything and compare three networks side by side. The networks run in the page.

## What it says about letters

![The most common answer for every letter](figures/letters.png)

Some answers make sense. An O is a 0 (99% sure), an I is a 1, a Z is a 2 and an S is a 5. Others do not: the most common answer for an E is 8. 39% of all letter images get an answer with more than 99% confidence. When the network is wrong about a real digit, it is still 74% sure on average.

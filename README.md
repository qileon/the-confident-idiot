# The confident idiot

I trained a small neural network on the digits 0 to 9 and then showed it letters, clothes, scribbles and noise. It has ten possible answers, so it always picks a digit, also when the image has none. For handwritten letters it is 87% sure on average.

![How sure a digit network is about things that are not digits](figures/headline.png)

Then I tried to teach it to say "I don't know". The best fix looked perfect: it refused 99.97% of the letters. It also refused 99.7% of real digits from another collection, and most of its own digits after a tiny blur. It had learned the look of the images.

## Try it

[Open the live demo](https://qileon.github.io/the-confident-idiot/), or open `docs/index.html` in a browser. Draw anything and compare three networks side by side. The networks run in the page.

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

## The fix that learned the wrong thing

With letters as junk, the network refused almost every letter, and every single O. A handwritten O looks just like a 0, so that was suspicious. My digits come from MNIST and my letters from EMNIST, and the two were scanned and resized in different ways. So I showed it digits from EMNIST.

![Letters refused and real digits wrongly refused](figures/shortcut.png)

| Network | Letters refused | Letter O refused | EMNIST digits wrongly refused | Accepted EMNIST digits read correctly |
| --- | --- | --- | --- | --- |
| Digits only | 48% | 3% | 18% | 96.9% |
| Digits + letters as junk | 99.97% | 100% | 99.7% | (only 0.3% accepted) |
| Same, but half of the digits come from EMNIST | 95% | 68% | 24% | 99.7% |

All numbers are means of ten networks. Each one saw the same 5,000 letters and 10,000 EMNIST digits. For the 99.97%, the single networks refused between 4,997 and 5,000 letters.

The limit for refusing is strict, so I also checked without it. "None of these" is the most likely answer for 94% of the EMNIST digits in the second network, and for 2% in the third.

One difference between the collections is that EMNIST images are softer. To test if that matters, I took the MNIST test digits, which the network knows well, and blurred them a little:

![Known digits refused after a small blur](figures/blur.png)

With a blur of 0.6 pixels, which is hard to see, the second network refuses 82% of the digits it could read before. The network that never saw junk refuses 6%. So this network depends a lot on how sharp the image is. Softness is probably not the only difference it can use: in the second network type I tried (a plain MLP) the blur effect is weaker, 21%, but it refuses the EMNIST digits just as often (99.2%). I did not test the other differences between the collections.

All of the junk came from EMNIST and all of the digits from MNIST, so telling the collections apart was enough for a nearly perfect score. With digits from both collections in training, that trick does not work any more. The third network refuses fewer letters, and most of the real digits get an answer again. If I had only tested with MNIST digits, the second row would have been my best result.

The second and third network in the demo were trained with all four kinds of junk. Over ten seeds, that version with both collections refuses 86% of the letters and 10% of the EMNIST digits. The demo shows one of the ten.

## What is new here and what is not

| Finding | Source |
| --- | --- |
| Digit networks are confident about noise and letters | Known. [Hendrycks and Gimpel 2017](https://arxiv.org/abs/1610.02136) report 91% on Gaussian noise. My noise has other settings and gives 60% |
| Training with junk images helps | Known as outlier exposure, [Hendrycks et al. 2019](https://arxiv.org/abs/1812.04606). They train the network to be unsure about junk, I added an eleventh answer |
| A detector should accept known things in a new style | Known problem, see [Yang et al. 2022](https://arxiv.org/abs/2204.05306) |
| The table of which junk helps against what, the EMNIST digit test, the letter O, the blur test | My tests. I did not find them in the papers I read, but I did not do a full literature review |

## Limits

- Small networks and 28x28 images. The numbers will be different for large models.
- The third network still refuses 1 in 4 EMNIST digits. The limit was set on MNIST digits only, and that is probably a part of the reason.
- MNIST and EMNIST both come from the NIST handwriting collections, so some digits may be in both.
- Half of the digits of the third network are EMNIST images, so it saw this style in training. I did not test a third collection.
- The scribbles are drawn by my own code. Other scribbles may give other numbers.

## Run it

```bash
pip install -r requirements.txt
python prepare_data.py            # downloads about 140 MB into ../data
python -m unittest discover tests # checks on the parts that could fake the result
python run_all.py                 # main experiment, skips results that exist
python style_check.py             # the test with digits from the other collection
python figures.py                 # figures and docs/results.md
python export_demo.py             # networks for the browser demo
node tests/net.test.js            # checks the browser network against PyTorch
```

The results are already in `results/`. Delete that folder first if you want to train everything again.

Everything uses 10 random seeds, and the group of five networks was tested twice. `style_check.py` trains its networks again, so its numbers can differ a little from the main experiment. All numbers, also for a second network type, are in [docs/results.md](docs/results.md).

## Files

```text
idiot/data.py         digits, strange images and junk
idiot/scribbles.py    draws the scribbles
idiot/nets.py         the two network types
idiot/scores.py       the ways to say "I don't know"
idiot/experiment.py   one network from start to finish
style_check.py        the test with digits from another collection
docs/                 browser demo and results table
```

## Data and license

The code is under the MIT license. MNIST is by Y. LeCun, C. Cortes and C. J. C. Burges, Fashion-MNIST by Zalando Research, and EMNIST by G. Cohen, S. Afshar, J. Tapson and A. van Schaik.

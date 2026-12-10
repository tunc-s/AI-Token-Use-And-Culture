## Try the Token Explorer to better understand tokenisation in different models
You can type or paste a sentence to compare how four tokenisers count it. Click a model to see the breakdown.
You can also pick an example in English, Dutch, Turkish, Spanish or Arabic.

### Run it on Windows
1. Download [Token_Explorer_V1.py](Token_Explorer_V1.py) 
2. Install the relevant libraries if not already installed:

     py -3.12 -m pip install tiktoken==0.12.0 sentencepiece==0.2.1
   
4. The app can then be run using

     py -3.12 Token_Explorer_V1.py


# Does prompting in English use fewer tokens?
I compared eight everyday requests in English, Dutch, Turkish, Spanish and Modern Standard Arabic. 
English used the fewest tokens in total on all four tokenisers. 
For one email request, though, switching from Dutch to English **added one token on GPT-4o and saved two on the Gemini 2.5 Flash local reference**.


## What the email example shows

| Instruction | Whitespace words | GPT-4o tokens | Gemini 2.5 Flash tokens (local reference) |
| --- | ---: | ---: | ---: |
| Vat deze e-mail samen in drie punten. | 7 | 9 | 11 |
| Summarise this email in three bullet points. | 7 | 10 | 9 |
| Bu e-postayı üç maddeyle özetle. | 5 | 12 | 12 |

The English and Dutch instructions have the same word count, yet the direction of the difference changes with the tokeniser. The Turkish instruction uses fewer words than either and takes more tokens on both. The requests are close translations. The English one specifies bullet points, while the Dutch one asks for three points.

Across all eight English–Dutch pairs on GPT-4o, English used fewer tokens on five tasks, the same number on two, and more on one. For a team choosing the language of a reusable instruction, I would test the wording on the tasks and model they actually use, then check whether the answer meets the reader’s needs.

## How the text becomes tokens

Look at the first word of the English prompt, `Summarise`. GPT-4o splits it into `Summ`, `ar` and `ise`, with IDs `64614`, `277` and `1096`. The first Dutch word, `Vat`, gets one ID, `141207`. Both count as one word when I split on spaces. GPT-4o uses byte-pair encoding, which learns frequently occurring pairs of pieces during training. When I enter a prompt, the tokeniser applies the learned rules and returns one ID per piece. I can explain the difference in counts by inspecting those pieces.

The notebook shows the token boundaries for the full email requests. 

## How I measured it

- The language comparison covers 40 prompts: eight tasks with one wording in each of five languages. I counted each request separately, split words on whitespace, and summed the counts by language.
- I used GPT-4o, Google’s local reference for Gemini 2.5 Flash, Mistral 7B Instruct v0.2, and Anthropic’s historical vocabulary from before Claude 3.
- Ten extra examples explore formatting and mixed text, including spaces, accents, emoji and code. They are kept outside the language totals.
- The measurements cover the instruction alone. The study generated no replies and measured neither summary quality nor billed cost.

## How social theory changes the experiment
Why might I choose English even for the email prompt where Dutch saves a token on GPT-4o? Lacan’s account of the response we expect leads me to ask writers which language they think the assistant will understand better. Bourdieu’s account of which ways of speaking carry authority leads me to change the team brief that writers receive.

## Reproduce the results

Open tokenisation-notebook.ipynb in Jupyter with a Python 3.12 kernel and select **Run All**. The default run rebuilds the tables offline from the exact prompts and their saved counts.

To remeasure the text, set `install_tokenisers = True` in the first code cell, set `recount = True` in section 8 and choose **Run All**. The setup cell installs the pinned versions of `tiktoken` and `sentencepiece` into the active Python kernel. The first recount needs internet access for the packages and vocabularies and checks all 200 recorded counts. No API key is required. You can also change the selected task, compare a different language pair, or enter a sentence of your own.

If you have Python 3.12 on Windows and need Jupyter, open PowerShell in the folder containing the three files and run the following two commands. JupyterLab opens in your browser.

```powershell
py -3.12 -m pip install jupyterlab
py -3.12 -m jupyterlab
```

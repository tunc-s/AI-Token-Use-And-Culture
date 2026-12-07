# Could the way AI counts language change the way we write?

Sezgin Tunc (BA, BSc, MA)

## Contents

- [Executive Summary](#executive-summary)
- [Introduction](#introduction)
- [What earlier technologies changed](#what-earlier-technologies-changed)
- [Methodology](#methodology)
  - [How one request becomes tokens](#how-one-request-becomes-tokens)
  - [What a transformer does with those tokens](#what-a-transformer-does-with-those-tokens)
  - [What I counted](#what-i-counted)
- [What changes in everyday use?](#what-changes-in-everyday-use)
  - [What would count as a good summary?](#what-would-count-as-a-good-summary)
- [What carries over when the assistant is gone?](#what-carries-over-when-the-assistant-is-gone)
  - [How I would test the effect on a colleague](#how-i-would-test-the-effect-on-a-colleague)
- [Conclusion](#conclusion)
- [References](#references)

## Executive Summary

I compared eight everyday requests in English, Dutch, Turkish, Spanish and Modern Standard Arabic to see whether using fewer words saves space in an AI model. I counted tokens, the pieces of text a model processes. English used the fewest tokens overall on all four tokenisers. For one email request, though, switching from Dutch to English added one token on GPT-4o and saved two on Google’s local tokeniser for Gemini 2.5 Flash. A second example shows the limit of that result. Two sentences use the same eight token IDs in a different order, yet one moves a review to Friday and the other moves it to Thursday. To choose an instruction for a team, I would test whether the model preserves the new date as well as count what the request costs.

Lacan (2006) gives me a reason to ask why I might switch to English anyway. The response I expect can shape how I ask. A Gulf Arabic texting convention found its way into handwritten notes between friends (Palfreyman and al Khalil, 2003). Children turned a command learnt from a voice assistant into a joke with a parent (Hiniker et al., 2021). Both examples suggest that a habit can travel when people find a use for it with someone else. Clark and Brennan’s account of shared understanding adds a practical test. If writing to an assistant teaches me to leave out reasons and qualifications, does my colleague need another exchange to find out what I meant? I propose measuring that alongside my choice of language.

## Introduction

Imagine I need a Dutch email summarised. I would probably ask a Dutch-speaking colleague in Dutch. When I open an AI assistant, I might type the same request in English. The email is still in Dutch. I still want the same summary. What has changed is my sense of who I am talking to and how I expect to be understood.

Jacques Lacan argued that when we speak, we are already looking for a response from someone. His idea of the symbolic order helps explain why my choice can feel obvious before I have thought it through. We grow up with languages and conventions that other people have already established. If my colleagues share all their examples of good AI prompts in English, I can learn what a “good prompt” sounds like before I ever write one.

Does switching to English actually save space? I can test that by counting tokens, the pieces of text a model processes. The harder question is what happens if I just assume English works better. I might change how I write to an assistant on that basis alone. Would I still write differently when the next person reading my words is a colleague?

## What earlier technologies changed

A nineteenth-century wool merchant had a financial reason to write differently. Telegraph companies charged by the word, so businesses shared codebooks that packed whole phrases into one billable word. In a dispute that reached the US Supreme Court in 1894, BAY meant “I have bought”. It arrived as BUY. The recipient read a report of a purchase as an instruction to buy more wool (Bellovin, 2026, p. 384). The error occurred in transmission. What made it consequential was how much meaning the correspondents had entrusted to one word.

A century later, a drawing on a university cafeteria wall tells a different story. Palfreyman and al Khalil (2003) studied women in the United Arab Emirates who wrote Gulf Arabic in instant messages using Latin letters and numerals. On a graduation wall, a student drew her classmates. Under one she wrote sheikha. Under another she wrote shwee5, a familiar form of the same name, using 5 for the sound often written kh in English. There was no keyboard on that wall. A quarter of the survey respondents also mentioned using this way of writing in notes or cards to friends. One described her younger sister writing notes that her friends could read and her teachers would struggle to. A keyboard can help explain why a spelling is convenient. Knowing who is in on it helps explain why someone would use it.

How far did text speak travel into other kinds of writing? Grace et al. (2015) looked for texting shortcuts in the exam papers of 153 Australian undergraduates. They found hardly any. Even a full stop could mean something different once it left the phone. Gunraj et al. (2016) found that readers judged a short affirmative reply such as “Sure.” to be less sincere in a text than the same reply without the full stop. In a handwritten note, the researchers found no such difference. A student can learn how a friend will read that tiny mark and still use ordinary punctuation in an exam.

Some habits also loosen when a constraint lifts. After Twitter doubled its limit from 140 to 280 characters, Boot et al. (2019) found fewer space-saving forms in Dutch tweets and relatively more articles and prepositions. The shorter ff, used for even (“just a moment”), became less frequent.

These cases give me three questions about AI use. Does a limit change my wording while it applies? Does my reader hear a different tone in it? And is there any reason for me to keep using it once the limit is gone?

## Methodology

An AI model processes text in pieces called tokens. A tokeniser splits the text and assigns each piece a number. A familiar word can fit into one token or several, depending on the model’s vocabulary. Each extra piece uses some of the room available for a conversation. For a service priced per token, it also counts towards the bill.

### How one request becomes tokens

Take the first word of my English email request, *Summarise*. When I run the GPT-4o tokeniser on the full sentence, it splits that word into `Summ`, `ar` and `ise`, with the IDs 64614, 277 and 1096. My Dutch request begins with *Vat*. That takes one token, 141207. Later in the English sentence, the space before *email* and the word itself share one token. Each full stop gets a token of its own. You can inspect the whole sequence in the notebook.

Why those boundaries? GPT-4o’s encoding uses byte-pair encoding (BPE). During training, a byte-level BPE tokeniser starts with individual bytes and repeatedly merges a frequent adjacent pair to learn longer pieces. When I enter a new sentence, the tokeniser uses its existing pattern rules and merge ranks. Writing *Summarise* a hundred times in this notebook would never teach this encoding a new token. Sennrich, Haddow and Birch (2016) explain how learning subword units helps a system represent unfamiliar words using familiar pieces. OpenAI’s tiktoken implements the byte-level version used here.

This gives me a prediction I can check. If I count only spaces, the seven-word English request and its seven-word Dutch counterpart look equally long. If I count the learned pieces, their lengths can differ even though both ask for three points. The split tells me how the vocabulary treats these particular strings. Working backwards from three pieces to how often *Summarise* appeared in the training data would require evidence I do not have.

### What a transformer does with those tokens

Imagine that the email contains one of these two sentences. I counted each sentence on its own with GPT-4o’s `o200k_base` encoding, separately from the eight-task comparison below.

| Sentence | Tokens | When is the review now? |
| --- | ---: | --- |
| The review moved from Thursday to Friday. | 8 | Friday |
| The review moved from Friday to Thursday. | 8 | Thursday |

Even the token IDs are the same apart from their order. Someone who kept a tally of how often each word appeared would see identical inputs. Someone booking the room would need to know which day comes after *to*.

A **transformer** gives a language model a way to use that order. Take GPT-2, whose architecture is public (Radford et al., 2019). Each token ID selects a learned vector, a list of numbers called an *embedding*. GPT-2 adds a second vector that marks the token’s position. In a self-attention layer, each position produces a query that is compared with keys at the positions it can look back on. The resulting weights determine how much information it takes from each position. In a decoder like GPT-2, a position can draw on itself and earlier tokens. By the time it starts a reply, both dates and the words *from* and *to* are available together (Vaswani et al., 2017). Across layers, the two sentences can therefore produce different probabilities for the next token.

During pretraining, the model’s parameters are adjusted to assign higher probability to the tokens that actually follow in the training text. When generating, it uses its learned probabilities to produce a continuation one token at a time. An accurate summary of the first email should identify Friday as the new date. Whether a particular assistant does so is a separate, testable question. The dates in the table are my reading of the sentences. You can repeat the count by entering either sentence in the notebook’s custom-text cell.

There are now two kinds of expectation in the exchange. The model estimates what text could come next. I might expect a colleague to read “Friday” as a commitment and an assistant to treat it as a detail to extract. That expectation can change my wording before the model receives a single token. It is where Lacan’s account of addressing someone enters the example.

### What I counted

I tested eight everyday requests in English, Dutch, Turkish, Spanish and Modern Standard Arabic. I kept the task the same across translations and counted each of the 40 prompts using four published tokenisers. I also counted words by splitting each prompt at whitespace.

**Table 1. Total words and tokens across the same eight requests**

| Language | Words | GPT-4o | Gemini 2.5 Flash | Mistral 7B Instruct v0.2 | Anthropic pre-Claude 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 65 | 78 | 83 | 90 | 81 |
| Dutch | 70 | 94 | 106 | 148 | 154 |
| Turkish | 54 | 111 | 112 | 180 | 169 |
| Spanish | 66 | 93 | 95 | 126 | 116 |
| Arabic | 59 | 101 | 109 | 296 | 304 |

I counted each prompt separately and summed the eight results per language. The Gemini column uses a local reference tokeniser. The Anthropic column uses a historical vocabulary from before Claude 3.

I also compared word count and token count **within each task**, keeping ties. On seven of the eight tasks, all four tokenisers gave their lowest count to a version with more words than the shortest available wording. The exception was the request to compare spending. English, Turkish and Arabic tied at seven words, yet GPT-4o counted 8, 16 and 11 tokens respectively. Counting each wording four ways tells me about the choice of tokeniser. I still have just eight tasks from which to generalise.

In Turkish I wrote “Bu e-postayı üç maddeyle özetle.” Five words. My English version was “Summarise this email in three bullet points.” That took seven words. Yet GPT-4o used twelve tokens for Turkish and ten for English. Spanish took seven tokens on both GPT-4o and the Gemini reference. Dutch took nine on GPT-4o and eleven on Gemini. So if I switched that Dutch request to English, I would add one token on GPT-4o and save two on Gemini.

The model choice mattered most for the Arabic examples. The same eight requests used 101 tokens with GPT-4o and 304 with Anthropic’s historical vocabulary. Those numbers describe the wording I tested. I used one version of each request per language, and even close translations vary. The English email prompt specifies bullet points, while the Dutch asks for three points. I counted the instructions alone and generated no answers.

Larger studies give this small comparison some context. Petrov et al. (2023) found substantial differences in the space translations occupied across tokenisers. Ahia et al. (2023) tested commercial models across 22 languages and found cases where users paid more and received poorer answers on the tasks studied. In my own table, English has the lowest total in all four model columns. That tells me something about these four vocabularies. It gives me little reason to call English inherently more efficient. Crystal (2003, pp. 9–10) makes a related point about English in international business. Its reach owes much to the political and economic power of its speakers. Grammatical simplicity would be a poor explanation for either result.

## What changes in everyday use?

If I need a summary for a Dutch-speaking colleague, I can ask in Dutch and say who will read it. On a fixed-price chat subscription, saving a translation step is likely to matter more to me than saving two tokens on a short email. Shan (2025, p. 22) found similar reasoning in interviews with students using AI at an English-medium university in China. One wrote prompts in English to get an English answer. Another kept difficult terms in their original language. Both choices make sense once I know what the writer wants the reader to get out of the exchange.

For a team sending the same instruction thousands of times, the calculation changes. Across 10,000 repetitions of my email instruction, choosing English over Dutch would add 10,000 plain-text tokens on GPT-4o or save 20,000 on the Gemini reference. An actual bill also depends on the full message, the rate charged, caching and the answer. I would compare the cost per usable summary and check whether either version drops a deadline. Buying a second summary to recover it can undo the saving on the first.

Sometimes the software supplies the words. In a randomised messaging experiment, Hohenstein et al. (2023) found that pairs offered positive suggested replies exchanged more positive language than pairs offered negative ones. Once the researchers removed the suggested messages from their analysis, most of the difference disappeared. Imagine a colleague asks me to check some figures. Tapping “Looks good” is quick, but it tells them I have checked. “I’ll look this afternoon” makes a different commitment. My colleague can act on the first reply whether I chose the wording myself or accepted it from a screen.

### What would count as a good summary?

When I split a sentence into GPT-4o tokens, I can decode them and recover the original text exactly. When I shorten the sentence myself, I have to decide what I can afford to lose. Shannon’s rate–distortion theory makes that decision explicit. In his account, how far a signal can be compressed depends partly on which reconstruction errors count as costly and how much error is acceptable (Shannon, 1959). I borrow that question for the email. Dropping the greeting would suit a three-point summary. Dropping *moved from* and retaining both dates could leave the reader booking two rooms. This is an analogy to choosing an error measure. The token counts in Table 1 do not estimate a rate–distortion curve.

Jacobs and Wallach (2021) call the link between the thing we care about and the measure we use a question of *construct validity*. If I claim one prompt is “more efficient”, my team could reasonably ask what work it helps them complete. I would set aside Dutch emails that I had never used to refine the prompts. Each email would get both a Dutch and an English instruction with equivalent requirements. I would keep the model version, settings and requested answer language the same, so both replies would be in Dutch. Before seeing either reply, I would list the details a colleague needs to act, including which date supersedes which. Two fluent readers, unaware of the instruction used, would score the summaries against that list.

I would report how often each instruction produced a usable reply, which emails passed under only one instruction, and the total input and output cost divided by the number of usable replies. That paired comparison allows a difficult email to be its own control. If the cheaper instruction regularly sends the reader back to the email to check the date, a low price per request will overstate the saving. My token counts supply the instruction-length part of that comparison.

## What carries over when the assistant is gone?

Hiniker et al. (2021) taught children to say bungo to make a voice assistant speak faster. Later, a parent deliberately slowed down while talking. Thirteen of the 19 children who did this part of the study tried the word on their parent, often playfully. When an unfamiliar researcher spoke slowly, only four of 22 used it. With the device, bungo got a job done. With a parent, it could become an inside joke. In this instance I see a similar pattern to the use of the handwritten shwee5. A habit can travel from a device to a person because people find a new use for it.

There is also evidence for a quieter kind of influence. In a preprint, Yakura et al. (2026) had 496 participants play a picture game with a chatbot. The researchers varied which word the chatbot used for the same thing, such as mug or cup. After three minutes on unrelated tasks, participants described new pictures aloud for a future human player, with the chatbot gone. Across the words tested, they used the chatbot’s term 58% of the time and the alternative 23% of the time. That gives a chatbot two ways into a conversation. I can send the reply it suggests, or I can find myself using its vocabulary when I put together a reply of my own. Neither requires me to see a token count. The experiment shows that effect over minutes. Whether I would still reach for the same word at breakfast the next week is an open question.

At work, I might get used to typing “Three points by noon” because that reliably gets me the output I want. A colleague receiving those four words might reasonably hear an instruction from someone who has already set their priorities. “Could you pull out three points for the noon meeting? Let me know if that’s too tight” tells them why I’m asking and gives them room to answer. Equally, if we have already agreed the deadline and they just want the format, the shorter message may be the more considerate one. Brevity alone tells me very little about tone. I need to know what the two of us have already agreed.

Clark and Brennan (1991) describe *grounding* as the work people do together to establish that they have understood one another well enough for the purpose at hand. Suppose my colleague and I have just agreed that the three points are for a noon review. “Three points by noon” may be all either of us needs. Send those same words to someone joining the project today and they may have to ask whether noon is the meeting time or the deadline for their draft. I have saved myself a sentence and given them another exchange to manage. Lacan helps me ask whose response I imagined while writing. Grounding gives my actual reader a say in whether the message worked.

### How I would test the effect on a colleague

Seeing a token counter, expecting an assistant to understand English better and wanting to sound competent at work could all lead me to edit the same Dutch sentence. Each explanation calls for a different comparison. My reading of Lacan (2006) makes the imagined reader part of the study. Before anybody sees a count or a team instruction, I would ask which language they expect the assistant to handle better, which they expect a bilingual colleague to prefer, and why. A writer who chooses English for the assistant and Dutch for the colleague, despite the same deadline, gives me something that a token total alone cannot explain. Their stated expectation is a clue to their choice. Proficiency or prior experience could account for that association too.

Bourdieu (1991, pp. 76–77) argued that people anticipate which ways of speaking will carry weight in a particular setting. To study that expectation I would vary one sentence in the brief. One group would read, “On this team, people usually write to the assistant in English.” The other would read, “On this team, people use either Dutch or English to write to the assistant.” Everyone would be free to write in either language or mix them. If the first group chooses English more often even with the counter hidden, that would support an effect of the stated team convention. The group difference would tell me about the cue used in this experiment. Establishing what colleagues actually reward in a workplace would take a different study.

I would start with Dutch–English bilingual writers. Each would first write an unaided request to a bilingual colleague, giving me a baseline for their language choice and how they explain a deadline. I would then randomly assign writers within proficiency bands to one of four groups, varying the team instruction and the visibility of the token counter independently. Within each task, I would hold the scenario, model and token allowance constant across the four groups. I would use GPT-4o’s tokeniser throughout, and select tasks where switching the reference prompt from Dutch to English adds tokens, saves tokens or leaves the count unchanged. For each writer I would save the first draft and the submitted prompt, then count the tokens in their actual wording. Bilingual readers who did not know the group assignment would check how many requirements survived the edit, such as the requested format, the deadline and the reason for it. A shorter request that drops the reason has saved space at a cost I can identify.

A week later I would give everyone a fresh, comparable task for a bilingual colleague, with the assistant, counter and team cue removed. I would rotate the two colleague scenarios across writers so that the difficulty of one scenario did not get mistaken for change over time. My main measure, chosen in advance, would be whether the follow-up request explains **why** the deadline matters. I would compare the groups with their baseline responses taken into account. I would also record the language chosen and ask intended readers how comfortable they would feel requesting more time. To see whether a shorter request shifts work to the reader, I would give recipients the same background information and a scheduling conflict. Could they take the appropriate next step from the message alone, or would they first need to ask what the deadline was for? Their answer would measure an immediate need for clarification. A shorter message that readers can act on just as readily would count as a success. If the visible counter produces shorter prompts today, yet the estimated difference in explanations a week later is close to zero with a narrow confidence interval, the evidence would favour an immediate editing effect. A week-later difference would give me reason to investigate carry-over. The experiment is a proposal. The token counts in Table 1 contain no observations of writers or readers.

## Conclusion

Word count is a poor guide to how much space a language takes up in an AI model. Across my eight requests, Turkish used the fewest words, while English used the fewest tokens on all four tokenisers. Model choice also made a substantial difference. The same eight Arabic requests took 101 tokens on GPT-4o and 304 on Anthropic’s historical tokeniser. Token efficiency is therefore a property of a particular wording and model. Treating it as a fixed quality of English, Turkish or Arabic leads to poor decisions.

For businesses, I predict that the first lasting change will be in the instructions teams reuse. A company sending my email-summary request 10,000 times would add 10,000 input tokens by switching from Dutch to English on GPT-4o. The same switch would save 20,000 on the Gemini reference. A blanket English-first policy would give the wrong answer for one of those models. Teams should test their most frequent tasks in the languages they actually use, check the quality with the intended readers, and standardise the version with the lowest cost per usable answer. They should repeat that check when they change models.

For everyday users, I predict that habits learnt from AI will carry over selectively. Texting shortcuts were rare in the university exam papers studied by Grace et al. (2015), yet Gulf Arabic spellings used online appeared in handwritten notes between friends (Palfreyman and al Khalil, 2003). I expect the same pattern with AI. Someone who gets useful answers by stating the task, deadline and desired format is likely to carry that habit into a handover where a colleague benefits from the same clarity. I expect less carry-over into an apology or a difficult conversation, where a few words acknowledging the other person can determine how the whole message lands.

The two eight-token emails would cost the same under the same input-token rate. Only the first gives me a reason to book the room for Friday. I expect AI to change what people consider normal writing in particular settings before it changes a language as a whole. If every example a team shares is an English prompt written as a short command, people will learn that convention even on tasks where Dutch takes fewer tokens. That is the practical force of Lacan’s opening idea. The model shapes the cost of what I type. The response I have learnt to expect can shape what I choose to say in the first place.

## References

Ahia, O., Kumar, S., Gonen, H., Kasai, J., Mortensen, D., Smith, N. and Tsvetkov, Y. (2023) ‘Do all languages cost the same? Tokenization in the era of commercial language models’, Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pp. 9904–9923.

Bellovin, S.M. (2026) ‘Compression, correction, confidentiality, and comprehension: a modern look at telegraph codebooks’, Cryptologia, 50(4), pp. 374–410.

Boot, A.B., Tjong Kim Sang, E., Dijkstra, K. and Zwaan, R.A. (2019) ‘How character limit affects language usage in tweets’, Palgrave Communications, 5, article 76.

Bourdieu, P. (1991) Language and symbolic power. Edited by J.B. Thompson. Translated by G. Raymond and M. Adamson. Cambridge: Polity Press.

Clark, H.H. and Brennan, S.E. (1991) ‘Grounding in communication’, in Resnick, L.B., Levine, J.M. and Teasley, S.D. (eds) *Perspectives on socially shared cognition*. Washington, DC: American Psychological Association, pp. 127–149. [Chapter](https://doi.org/10.1037/10096-006).

Crystal, D. (2003) English as a global language. 2nd edn. Cambridge: Cambridge University Press.

Grace, A., Kemp, N., Martin, F.H. and Parrila, R. (2015) ‘Undergraduates’ attitudes to text messaging language use and intrusions of textisms into formal writing’, New Media & Society, 17(5), pp. 792–809.

Gunraj, D.N., Drumm-Hewitt, A.M., Dashow, E.M., Upadhyay, S.S.N. and Klin, C.M. (2016) ‘Texting insincerely: The role of the period in text messaging’, Computers in Human Behavior, 55, pp. 1067–1075.

Hiniker, A., Wang, A., Tran, J., Zhang, M.R., Radesky, J., Sobel, K. and Hong, S.R. (2021) ‘Can conversational agents change the way children talk to people?’, Interaction Design and Children, pp. 338–349.

Hohenstein, J., Kizilcec, R.F., DiFranzo, D., Aghajari, Z., Mieczkowski, H., Levy, K., Naaman, M., Hancock, J. and Jung, M.F. (2023) ‘Artificial intelligence in communication impacts language and social relationships’, Scientific Reports, 13, article 5487.

Jacobs, A.Z. and Wallach, H. (2021) ‘Measurement and fairness’, *Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency*, pp. 375–385. [Paper](https://arxiv.org/abs/1912.05511).

Lacan, J. (2006) ‘The function and field of speech and language in psychoanalysis’, in Écrits: The first complete edition in English. Translated by B. Fink. New York: W.W. Norton, pp. 197–268.

Palfreyman, D. and al Khalil, M. (2003) ‘“A funky language for teenzz to use”: Representing Gulf Arabic in instant messaging’, Journal of Computer-Mediated Communication, 9(1), article JCMC917.

Petrov, A., La Malfa, E., Torr, P.H.S. and Bibi, A. (2023) ‘Language model tokenizers introduce unfairness between languages’, Advances in Neural Information Processing Systems, 36, pp. 36963–36990.

Radford, A., Wu, J., Child, R., Luan, D., Amodei, D. and Sutskever, I. (2019) *Language models are unsupervised multitask learners*. OpenAI. [Technical report](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).

Sennrich, R., Haddow, B. and Birch, A. (2016) ‘Neural machine translation of rare words with subword units’, Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 1715–1725. [DOI](https://doi.org/10.18653/v1/P16-1162).

Shan, R. (2025) ‘Generative AI in Chinese ESL students’ writing processes: Stages, methods, and language use’, Journal of Response to Writing, 11(2), pp. 1–45.

Shannon, C.E. (1959) ‘Coding theorems for a discrete source with a fidelity criterion’, *IRE International Convention Record*, 7(4), pp. 142–163. [Paper](https://gwern.net/doc/cs/algorithm/information/1959-shannon.pdf).

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, Ł. and Polosukhin, I. (2017) ‘Attention is all you need’, *Advances in Neural Information Processing Systems*, 30. [Paper](https://arxiv.org/html/1706.03762v7).

Yakura, H., Lopez-Lopez, E., Brinkmann, L., de la Serna, I., Kirfel, L., Gupta, P., Soraperra, I., Eisenmann, T.F., Wulff, D.U. and Rahwan, I. (2026) ‘Empirical evidence of large language model’s influence on human spoken communication’, arXiv, 2409.01754, version 4, preprint.

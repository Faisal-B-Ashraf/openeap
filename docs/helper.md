# The helper

Ask it in your own words, in the box on page **2. HEC models** of the app or in the terminal:

```text
openeap ask "How far apart may my cross sections be?"
openeap ask -p mydam/project.yaml "Why does the water at Mill Road stand so high?"
openeap ask -p mydam/project.yaml "Set the time step to 5 seconds"
openeap ask -p mydam/project.yaml                 # one question after the other
```

It knows dam failure studies with HEC-HMS and HEC-RAS and nothing else. A question about another subject gets that as its answer.

## Where an answer comes from

| | What | Who made it |
|---|---|---|
| Sums | 19 of them: Courant number, computation interval, distance between cross sections, weirs, openings, normal and critical depth, breach size and peak, lag, runoff, travel time and others | A formula in OpenEAP, never an AI |
| Answers | over 260 short answers to what comes up in every study, and over 260 notes on known troubles | Written with OpenEAP. Each answer about modeling names words that have to stand on a page of HEC's or FEMA's manuals, and a program checks that |
| Your model | The variables on your two lists, the results, and what the [troubleshooter](troubleshooter.md) found | Your own project |
| Manuals | 16 HEC manuals and guides and FEMA P-946, in 12,168 pieces, each with its link | US government works, in the public domain |
| Online, with `--online` | HEC's site, USGS and Wikipedia, at the moment you ask | Your question goes there without the names in your project |

Every answer lists its sources. It finds them by words and by meaning: "my model blew up" finds the pages on instability. The search by meaning runs inside OpenEAP on an ordinary
processor, with a small language encoder that is part of the program (23 MB) and was trained on this subject. Where it is not sure which of its answers you mean, it shows the closest one
and the questions of five others, and a number or a click picks one.

A request such as "set the time step to 5 seconds" becomes a change that you confirm. It stands in the same log as every other change.

Three kinds of questions go straight to your project, with or without an AI model:

- "Is my model right?" or "Does it agree with FEMA?" gets the result of the last [comparison with FEMA's levels](hec_models.md#hold-the-river-against-femas-levels). Where there is none, the helper says that nobody has compared the model yet and offers to do it.
- "Which input matters most?" gets the ranking of the last [input tests](hec_models.md#which-input-matters-most), or the offer to run them.
- "What does the EAP say about Mill Road?" gets the passages of your draft.

It says beforehand what a run does and how long it takes, and starts nothing before you press the button. In the terminal it names the command.

## With a free AI model, or without

Without any AI model the helper answers with its own text, a sum or the closest passages of the manuals. With one, it can put several sources together and speak about
your model in whole sentences. The model runs on your computer through [Ollama](https://ollama.com) (free, open source). Nothing is sent anywhere.

```text
openeap ai           # which model fits this computer, and is it there
openeap ai --get     # download it
```

| Memory of your computer | Model | Download |
|---|---|---|
| 16 GB or more | `qwen3.5:9b` | 6.6 GB |
| 8 GB | `qwen3.5:4b` | 3.3 GB |

OpenEAP reads what the model writes before you see it. Every number has to stand in a source or in your question, every source has to be one that it was given, and it may not say that it
changed or ran anything. An answer that fails gets one more try, and if that fails too, you see the sources themselves. The model never changes a value and never decides
anything. Claude can take its place (`--ai claude`), but nothing needs it.

How the models and the search were tested, and how often they are right, is in the [training record](training_record.md).

## What it cannot do

- It can be wrong. The check on numbers keeps invented ones out, but a right number can stand in a wrong sentence. Follow the link before you rest a decision on it.
- It does not read HEC's user forum. The forum does not want programs to search it. The page links to it for your own search.
- It does not know your state's rules beyond what is in OpenEAP. Ask your dam safety office.

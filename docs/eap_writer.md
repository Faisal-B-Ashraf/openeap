# The EAP writer

A small open language model that writes the running text of a dam's Emergency Action Plan (EAP) on your own computer. It is optional. OpenEAP writes the whole plan without it, and the numbers, tables, maps and flowcharts never come from it. **Its model file is not published.** Without the file nothing in OpenEAP looks or works differently.

## What it writes

| Text | Where it goes |
|---|---|
| Statement of purpose | Section 2, with OpenEAP's sentence on the FEMA guidelines below it |
| Description of the dam | Section 3, above the tables |
| What a failure would do downstream | end of Section 3 |
| The first call at Level 3 and at Level 2, to be read out | an appendix |
| The steps at each problem: ten for an embankment dam, six for a concrete or masonry one | the same appendix, with a column for the time |

## How to use it

It needs [Ollama](https://ollama.com/download), the model file and about 8 GB of memory.

```bash
openeap eap-text project.yaml --install eap-writer-q4_k_m.gguf   # the first time: gives the file to Ollama
openeap eap-text project.yaml                                    # from then on
```

Or press **Let the EAP writer write the plan's text** under *Draft EAP* on the page *Run and review*. The button shows only where the model is there. A plan takes 10 to 20 minutes on four processor cores without a graphics card. Nothing leaves your computer.

## What keeps it honest

- It gets a sheet of facts from your project and its calculation record, not the plan and not the internet.
- A program holds each text against that sheet: numbers, names, places, what is seen at the dam, who does what, and what each emergency level means. A text with a finding is asked for again, up to three tries. After that OpenEAP's own wording stays, or, where it has none, the text is left out and named in the report.
- The texts are kept in `out/eap_writer.json`. When a fact changes, the texts that rest on it leave the plan until they are written again. The report says which.
- What HEC-RAS computed goes before the quick estimate, and the plan says so where a flow is only an estimate.
- How far the flood model is validated is said by OpenEAP itself. The writer writes nothing about it.
- The finding `eap.writer` stands in the report as long as such texts are in the plan. **Read every one of them before you approve the plan.** The checks find mistakes of the kinds they know, and no others.

## How it was trained

- **Model**: Qwen3.5 4B (Apache 2.0), tuned with LoRA (rank 16, three epochs) on Kaggle's free graphics cards.
- **Texts to learn from**: 1,363 texts for 195 real U.S. dams, written by the larger open model Qwen3.5 35B-A3B (Apache 2.0) from the same kind of fact sheets. Programs threw out every text with a finding. The facts come from public records. The emergencies are made up. What helps against a problem follows FEMA P-64, Appendix G.
- **Not used**: real EAPs of owners, client data, HEC's class material, text by Claude, OpenEAP's own wording.
- The programs are in `tools/eap_writer/`.

## How well it does

Tested on 195 texts for 39 dams that were in no training. The bar was set before the training: no dangerous error, no more mistakes than the untrained model, and preferred in at least 15 of 20 blind pairs.

| | Untrained model | Trained model | Trained, as the file of 2.8 GB |
|---|---|---|---|
| Texts in which the checks find something | 52 | 6 | 10 |
| of these, a kind of error that could mislead somebody in an emergency | 16 | 0 | 0 |
| Preferred in 20 blind pairs | 4 | 16 | not compared |

The count uses the checks of December 29, 2026, some of which were written after reading the test texts. The 16 pairs were judged by an AI model that did not know which text was whose, not by an engineer.

Whole plans were written with the file for three dams (Lake Needwood in Maryland, Piney Run in Maryland, CT01614 in Connecticut), 15 texts each, and read. One of the 45 stayed out because of a finding. Reading them led to four more checks and to two sentences that OpenEAP now adds by itself: which failure a flow belongs to, and where the times stand once HEC-RAS has run.

Where it falls short:

- It took four trainings. The first two were preferred in 10 of 20 pairs. The third won 17 of 20, yet 24 of its 39 phone calls asked for the wrong thing at their level, because older training texts contradicted the instructions. The blind comparison had not shown it.
- The 39 dams of the test had been used for the third training's test, too. For the fourth the emergencies were new and the dams were not.
- Descriptions of the dam are its weakest text: it lost both pairs there, on wording.
- In 8 of the file's 39 lists of steps there was a step that waits for instructions or speaks of what the authorities decide. Where a road crosses the river several times, a crossing can be missing. The checks find both now.
- Some steps are bland, such as keeping in touch until the situation is resolved. No check finds that.
- It knows only the problems of its list, and only English.
- No engineer or emergency manager has tested it in an exercise.

# AI reflection — final (Phase II)

**AI-aided pair (Phase II, Pair 2)**

| First name | Last name | Student ID |
|---|---|---|
| Nikolas | Basios | k12323568 |
| Maximilian | Fridrich | k01608851 |

Team XPL41N · Model: TiRex-2 · Task: hourly temperature forecasts for Austria
(see [`README.md`](README.md)). The detailed log is in
[`ai-interactions/phase2-ai-aided-pair.md`](ai-interactions/phase2-ai-aided-pair.md).
The notebooks in [`phase2-model-internals/pair-2/`](phase2-model-internals/pair-2/)
replay the most important steps with code.

---

**How we worked with it.** Primarily, we used AI with help in coding. Additionally, we used it to help brainstorm ideas
for what could be investigated and how, and also for some explanations. Further, we let it explore and synthesize
existing research in visualization techniques in order for it to find some inspiration and find specific visualization
techniques which could be applied to our xLSTM-based model.

**Where it helped.** It sped up the coding process significantly. It helped tremendously in figuring out the nitty
gritty details in order to extract the model internal information in Phase II, for example in order to write hooks to
obtain intermediate representations etc.

**Where it failed.** Giving the model to much "leeway" or giving it too broad or open-ended tasks basically never
resulted in satisfying output. Furthermore, it produces an incredibly large amount of output, most of which is
not needed. It works much much better with small, clearly defined tasks. Further, letting the model write prose or
explanations would also mostly result in not very useful output.

**What we take with us.** Next time we use AI for a project, we will make sure to use it cautiously and for small,
well-defined tasks. Further, we would establish clear, reusable groundrules for how we would like it to respond and
how exactly to output code/text.

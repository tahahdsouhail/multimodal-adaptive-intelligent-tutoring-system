# Multimodal Adaptive Intelligent Tutoring System

**Master’s thesis · USTO-MB · Automation and Industrial Computing**

I built a tutor that can change **how it explains a concept** as well as **which task it gives next**. The design connects facial movement, the learner’s answers, a history of concept mastery and the structure of the course. The engineering question was how to let a fleeting cue influence a lesson without treating it as proof of understanding.

![Fourier analysis curriculum showing concepts and their connections](figures/map.png)

*My Fourier analysis curriculum view. Follow the Fourier transform node toward convolution, sampling and inverse transforms.* [Open the curriculum panel](figures/conceptmap.png)

## Follow one decision through the code

Suppose a learner pauses over a Fourier transform problem. A pause alone cannot tell the tutor what went wrong. The following paths show the behaviour encoded in the prototype.

1. **Measure change relative to the learner.** The [vision module](src/lyssa_6_1.py#L115) uses OpenCV and MediaPipe Face Mesh. It derives 30 movement channels, including brow motion, eye opening and a blink proxy. An [adaptive baseline](src/lyssa_6_1.py#L368) gives changes a personal reference.
2. **Check whether a signal persists.** The module scores ten weighted expression profiles and [checks stability over time](src/lyssa_6_1.py#L611-L712). Three profiles have explicit mappings to teaching signals. The other scores do not each trigger a teaching action.
3. **Change an upcoming turn.** The [session bridge](src/kindergarden_6_1.py#L1742-L1766) receives events from the camera process. The [turn handler](src/kindergarden_6_1.py#L3438-L3451) applies the pending requests before calling the tutor.
4. **Update the learner model.** The [assessment module](src/assessment_6_1.py) grades answers. [Bayesian knowledge tracing](src/knowledge_tracing_6_1.py#L52) maintains concept-level estimates. The [task policy](src/bloom_policy_6_1.py#L118-L145) considers readiness and difficulty, while the [sequence planner](src/bloom_sequence_planner_6_1.py) organises subsequent tasks.

| Sustained cue in the code | Effect on the lesson |
| --- | --- |
| Possible confusion | Request a clearer, easier explanation for the next two turns. |
| Possible difficulty progressing | Request three turns of clarification and set a difficulty flag on the active concept. The policy can then choose a simpler task. |
| Positive expression | Set a positive feedback signal. The answer still goes through assessment. |

These are heuristic interpretations of facial movement. A learner’s expression is ambiguous, and the prototype does not establish their emotional state or educational outcomes.

## From source material to a lesson

I built two companion pipelines. [Knowledge graph extraction](https://github.com/tahahdsouhail/knowledge-graph-extraction) connects concepts and preserves relation labels. [Worked-example extraction](https://github.com/tahahdsouhail/worked-example-extraction) links problems, solutions and practice items to concepts and sources. The [knowledge provider](src/kg_provider_6_1.py#L177) reads these materials. [Spaced repetition](src/spaced_repetition_6_1.py) and the [curriculum scheduler](src/curriculum_scheduler_6_1.py) address what to revisit across sessions.

## System architecture

[![Original decision flow from assessment to next activity](figures/Runtime%20Organigram%20%28Decision%20Authority%29.png)](figures/Runtime%20Organigram%20%28Decision%20Authority%29.png)

[Follow the main tutoring turn](src/thronglet_6_1.py#L6770) · [Inspect teaching strategies](src/tutor_strategy_core_6_1.py) · [See the session and memory diagram](figures/persistance%20model.png)

## How should the tutor choose between two kinds of help?

I built a [separate learning-cycle prototype](learning-cycle/) to make the choice inspectable. The tutor can offer a prerequisite refresher, work through an example, leave a step for the learner to finish or ask the learner to explain the idea back.

1. **Locate the gap.** Define the learning objective and compare a baseline answer with its target. Use concept dependencies to identify a prerequisite that may need attention.
2. **Choose a teaching strategy.** Rank the recommended interventions using the learner’s preferences, gap severity and the strength of prior evidence about each strategy. Store the candidate scores and reasons alongside the selection.
3. **Check understanding.** Use a matched follow-up question on the same concept. Keep the response, update the learner model and schedule review.

The [source tree](learning-cycle/src/) separates assessment, intervention selection, knowledge representation and observation. The [tests](learning-cycle/tests/test_core.py) cover mastery updates, spaced review, event storage, intervention scoring and a complete lesson cycle. From the learning-cycle directory, run the tests with Python 3.10 or later. They use temporary storage and require no camera.

    python -B -m unittest discover -s tests

## Reading the implementation

This is a source collection from the thesis prototype. Start with the linked modules and diagrams. Two read-only inspection commands print the channel definitions and profile weights without opening a camera.

    python src/lyssa_6_1.py --print-channels
    python src/lyssa_6_1.py --print-weights

The complete desktop application depends on additional local modules, model services and course packs. The vision path requires a MediaPipe installation that exposes the Face Mesh solutions API. The session launcher can activate a camera. Review its configuration before use and obtain consent from anyone in view.

The release excludes personal learner profiles, camera recordings, conversations and course PDFs. The source files and original diagrams retain their internal identifiers.

---

[Taha Souhail Haddaoui](https://github.com/tahahdsouhail) · [Research portfolio](https://tahahdsouhail.github.io/research/#tutoring) · [Academic CV](https://tahahdsouhail.github.io/research/Haddaoui_Research_CV.pdf)

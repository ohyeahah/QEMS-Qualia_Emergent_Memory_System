# QEMS: Qualia-Emergent Memory System

QEMS is a small Python framework that explores how an artificial agent could have *functional* emotions. It combines appraisal-based emotion, episodic memory, and a survival drive that reacts to threats such as a low battery.

🏆 **Bronze Prize (동상)**, 6th Nationwide University Ignite Storytelling Competition, 2026 ([details](#award))

## The idea

Most affective computing systems recognize emotion in people. QEMS asks a different question: what would an agent need in order to have emotional states of its own?

It builds on the Recall Principle of Li & Zhang (2025). When the agent recalls a past experience, the reactivated signal comes from inside the system rather than from the outside world. QEMS marks such signals with `is_recalled=True` and treats that internal origin as a candidate explanation for why subjective experience is hard to put into words (*ineffability*).

This is a working hypothesis. QEMS models the functional structure of emotion and does not claim to be conscious.

## How it works

```mermaid
flowchart LR
    S[External stimulus] -->|perceive| M[(Episodic memory)]
    R[Battery, CPU load, threat] --> V[Survival monitor]
    V -->|threat level above 0.6| E[Event]
    U[User-defined event] --> E
    E --> A[Appraisal engine]
    M -->|recall, is_recalled = True| A
    A --> F[Emotional state]
    F -->|stored as a new memory| M
```

| Component | Role |
| --- | --- |
| `SignalGroup` | A bundle of signals, tagged as external or recalled |
| `EpisodicMemory` | Stores signal groups and reactivates them by object name |
| `AppraisalEngine` | Weighs an event against the agent's goals: survive (1.0), connection (0.8), achievement (0.6), curiosity (0.4) |
| `EmotionalState` | Tracks valence and arousal with decay, then assigns a label |
| `SurvivalMonitor` | Turns resource levels into a threat score |
| `QEMS` | Connects all of the above |

The labels are `excitement`, `contentment`, `fear_anger`, `sadness`, `surprise`, and `neutral`.

**Qualia condition.** `qualia_condition_met` is `True` when a related memory was recalled and |valence| is above 0.2. It is a rule defined by this framework, not a measurement of experience.

**Threat score.** An event is triggered when *T* is above 0.6:

```
T = 0.4 × (1 − battery) + 0.3 × cpu_load + 0.3 × threat_detected
```

| Battery | CPU load | Threat detected | T | Triggered |
| ---: | ---: | :---: | ---: | :---: |
| 0.90 | 0.20 | No | 0.100 | No |
| 0.20 | 0.75 | No | 0.545 | No |
| 0.20 | 0.75 | Yes | 0.845 | Yes |
| 0.10 | 0.90 | Yes | 0.930 | Yes |

## Getting started

Requires Python 3.9 or later. The results below were produced with Python 3.13.

```bash
git clone https://github.com/ohyeahah/QEMS-Qualia_Emergent_Memory_System.git
cd QEMS-Qualia_Emergent_Memory_System
pip install -r requirements.txt
python examples/demo.py
```

### Experience and recall

```python
from qems import QEMS

agent = QEMS()

# First encounter: there is nothing to recall yet
r1 = agent.experience({
    "type": "failure", "goal": "achievement",
    "object": "exam", "intensity": 0.8, "controllable": False,
})
print(r1["emotion"], r1["valence"])   # sadness -0.48
print(r1["had_recall"])               # False
print(r1["qualia_condition_met"])     # False

# Second failure: the first one is recalled and amplifies the reaction
r2 = agent.experience({
    "type": "failure", "goal": "achievement",
    "object": "exam", "intensity": 0.5, "controllable": False,
})
print(r2["emotion"], r2["valence"])   # sadness -0.828
print(r2["had_recall"])               # True
print(r2["qualia_condition_met"])     # True

# Look back on the exam
print(agent.introspect("exam")["qualia_property"])   # ineffable
```

Events can be `success`, `failure`, `threat`, or `novelty`.

### Survival drive

```python
from qems import QEMS

agent = QEMS()

r = agent.update_resources(battery=0.9, cpu=0.2, threat=False)
print(r["threat_level"], r["survival_triggered"])   # 0.1 False

r = agent.update_resources(battery=0.1, cpu=0.9, threat=True)
print(r["threat_level"], r["survival_triggered"])   # 0.93 True
print(r["emotion"], r["valence"])                   # sadness -1.0
```

These values are passed in by hand. To use real readings, get them from a library such as `psutil` and pass them to `update_resources()`.

## Experiments

```bash
python experiments/exp1_qualia_condition.py
python experiments/exp2_historicity.py
python experiments/exp3_comparison.py
```

Each script runs a fixed scenario, so the results are the same every time. Two of the four hypotheses held.

| Hypothesis | Result | Held? |
| --- | --- | :---: |
| **H1.** The qualia condition is met only when a prior memory exists | No memory: `False`; with memory: `True` | Yes |
| **H2.** A negative past makes the reaction to a threat stronger | \|valence\| 0.91 → 1.00 | Yes, but not because of recall |
| **H3.** Success feels better after repeated failure | Valence 0.42 without failures, −0.43 after them | No |
| **H4.** QEMS shows more varied emotions than a version reset at every step | Label entropy 0.72 vs. 1.49 bits | No |

**What the results show**

- **H2:** The stronger reaction comes from the earlier negative mood carrying over. Turning off recall-based modulation gives the same values.
- **H3:** Recall only adjusts negative reactions, so it cannot make a success feel better. The negative mood left by the failures dominates instead.
- **H4:** Carried-over negative mood keeps QEMS in `sadness` for 8 of 10 events. The hypothesis also mentions autocorrelation, which the script does not measure yet.

## Limitations

- **Perceived stimuli can hide emotional memories.** Recall picks the signal with the highest `prediction_strength`. A stimulus stored by `perceive()` with high salience can therefore be recalled instead of an emotional memory, and it carries no valence. This is why `demo.py` prints `past_valence: None`.
- **Perceiving counts as remembering.** After `perceive()`, even the first experience of an object can meet the qualia condition. The Step 1 and Step 2 comments in `demo.py` predict the opposite of what it prints.
- **Attention is recorded but unused.** Attention weights do not influence appraisal yet.
- **Inputs are simulated.** Nothing has been tested with real sensors.
- **The hard problem remains.** No test here can show whether a system has genuine subjective experience.

**Next steps:** separate perceived stimuli from emotional memories during recall, let recall affect positive reactions, and then rerun H2–H4.

## Repository structure

```
├── qems.py                         # The whole framework
├── examples/
│   └── demo.py                     # Short walkthrough
├── experiments/
│   ├── exp1_qualia_condition.py    # H1, H2
│   ├── exp2_historicity.py         # H3
│   └── exp3_comparison.py          # H4
├── docs/                           # Award certificate
└── requirements.txt
```

Code comments and script output are in Korean.

## Award

**Bronze Prize (동상)**, 2026 제6회 전국 대학교 이그나이트 스토리텔링 경진대회, March 27, 2026

- **Team:** Yujung Seo (서유정) and 박수민, Department of AI Systems, Daelim University (대림대학교 AI시스템과)
- **Advisor:** Prof. 한범주
- **Organizers:** 대한전자공학회 산업전자소사이어티 and ITC로봇문화협회

<img src="docs/ignite-2026-bronze-award.png" alt="Bronze Prize certificate from the 2026 Ignite Storytelling Competition" width="360">

## References

- Lazarus, R. S. (1991). *Emotion and Adaptation*. Oxford University Press.
- Li, F., & Zhang, X. (2025). [The Principles of Human-like Conscious Machine](https://arxiv.org/abs/2509.16859). arXiv:2509.16859.
- Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology, 39*(6), 1161–1178.
- Teyler, T. J., & DiScenna, P. (1986). The hippocampal memory indexing theory. *Behavioral Neuroscience, 100*(2), 147–154.

**Further reading**

- Gratch, J. [Emotion Recognition ≠ Emotion Understanding](https://emotionresearcher.com/emotion-recognition-emotion-understanding-challenges-confronting-the-field-of-affective-computing/). *Emotion Researcher*.
- Picard, R. W. (1997). *Affective Computing*. MIT Press.
- Scherer, K. R. (2001). Appraisal considered as a process of multilevel sequential checking. In *Appraisal Processes in Emotion*. Oxford University Press.
- Schuller, B., et al. (2026). [Affective computing has changed: the foundation model disruption](https://doi.org/10.1038/s44387-025-00061-3). *npj Artificial Intelligence, 2*, 16.
